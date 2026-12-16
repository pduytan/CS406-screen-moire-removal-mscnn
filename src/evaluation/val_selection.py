"""Lựa chọn tham số lọc (D04) và checkpoint mô hình (T05) trên Val40 theo EVAL_PROTOCOL_V1."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .baselines import run_baseline_method
from .blind_eval import (
    DEFAULT_BLIND_SEED,
    DEFAULT_CONTEXT_BOX_WH,
    DEFAULT_DRAW_ROI_GUIDE,
    DEFAULT_ROI_GUIDE_PAD_PX,
    DEFAULT_ZOOM_SCALE,
    make_target_context_crop,
    shuffle_with_min_separation,
)
from .dataset_adapter import audit_dataset_integrity, load_manifest, load_sample_tensors
from .evaluator import _collect_environment_info, _make_synthetic_dataset_for_self_test
from .io_contract import (
    ADJUDICATION_LOG_COLUMNS,
    BASELINE_METHODS,
    BLIND_READING_SHEET_COLUMNS,
    LOCKED_CROP_SIZE,
    PREDICTION_MANIFEST_FILENAME,
    PROTOCOL_VERSION,
    UNREADABLE_LABEL,
    VALID_METHODS,
    build_prediction_record,
    checked_relative_path,
    classify_transition,
    is_answer_correct,
    load_prediction_png_float,
    make_sample_id,
    normalize_answer,
    quantize_rgb_float_to_uint8,
    save_prediction_png,
    validate_blind_reading_sheet,
    validate_predictions_dir,
)
from .metrics import (
    aggregate_method_metrics,
    build_per_pair_rows,
    compute_common_support,
    compute_pixel_metrics,
    compute_subgroup_summary,
    rank_methods_val40,
)
from .visualize import render_pair_comparison_figure

CANDIDATE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

SWEEP_SUMMARY_COLUMNS = (
    "candidate_id",
    "method",
    "run_id",
    "params_json",
    "n_pixel",
    "psnr_mean",
    "psnr_inf_count",
    "ssim_mean",
    "delta_psnr_vs_u",
    "delta_ssim_vs_u",
    "median_filter_ms",
    "median_total_ms",
    "pred_dir",
    "pred_eval_id",
)

VAL_SELECTION_TABLE_COLUMNS = (
    "rank",
    "method_rank",
    "candidate_id",
    "method",
    "run_id",
    "params_json",
    "checkpoint_path",
    "checkpoint_sha256",
    "n_pixel",
    "n_read",
    "n_pair",
    "n_harm",
    "psnr_mean",
    "psnr_inf_count",
    "ssim_mean",
    "acc_target_pct",
    "pair_acc_pct",
    "harm_rate_pct",
    "harm_num",
    "harm_den",
)

CANDIDATE_ADJUDICATION_COLUMNS = (
    "blind_id",
    "sample_id",
    "candidate_id",
    "method",
    "reader_1_text",
    "reader_2_text",
    "final_text",
    "adjudicator",
    "reason",
)

CANDIDATE_BLIND_KEY_FIELDS = (
    "eval_id",
    "split",
    "candidate_id",
    "method",
    "run_id",
    "checkpoint_path",
    "checkpoint_sha256",
    "sample_id",
    "pair_id",
    "source_family_id",
    "variant",
    "gt_target",
)


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Ghi CSV chuẩn UTF-8 BOM để mở Excel trên Windows không lỗi dấu tiếng Việt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv_with_header(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Đọc CSV UTF-8/UTF-8 BOM, trả về (fieldnames, rows)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"File CSV rỗng hoặc thiếu dòng tiêu đề: {path}")
        return list(reader.fieldnames), list(reader)


def _write_json(path: Path, payload: Any) -> None:
    """Ghi JSON UTF-8 định dạng chuẩn, không cho phép NaN/Inf trần."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_json_config(config_path: Path | str) -> dict[str, Any]:
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Cấu hình {cfg_path} phải là JSON object")
    return cfg


def _validate_candidates_spec(
    raw_candidates: Any,
    require_pred_dir: bool = False,
    allowed_methods: tuple[str, ...] = VALID_METHODS,
) -> list[dict[str, Any]]:
    """Kiểm tra và chuẩn hóa danh sách ứng viên (candidate_id, method, pred_dir, ...)."""
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("Danh sách candidates phải là mảng khác rỗng")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_candidates):
        if not isinstance(item, dict):
            raise ValueError(f"Phần tử candidates[{idx}] phải là object")

        cid = item.get("candidate_id")
        if not isinstance(cid, str) or not cid.strip() or not CANDIDATE_ID_RE.match(cid):
            raise ValueError(f"candidate_id không hợp lệ ở vị trí {idx}: {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"Trùng candidate_id: {cid!r}")
        seen_ids.add(cid)

        method = item.get("method")
        if method not in allowed_methods:
            raise ValueError(f"method của {cid!r} không hợp lệ: {method!r}; cho phép {allowed_methods}")

        params = item.get("params")
        if params is not None and not isinstance(params, dict):
            raise ValueError(f"params của {cid!r} phải là dict hoặc null")

        run_id = item.get("run_id")
        if run_id is None:
            run_id = cid
        elif not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"run_id của {cid!r} phải là chuỗi khác rỗng")

        pred_dir_raw = item.get("pred_dir")
        if require_pred_dir and (not isinstance(pred_dir_raw, str) or not pred_dir_raw.strip()):
            raise ValueError(f"Ứng viên {cid!r} thiếu trường bắt buộc pred_dir")

        validated.append(
            {
                "candidate_id": cid,
                "method": method,
                "run_id": run_id,
                "params": dict(params) if params is not None else None,
                "pred_dir": str(pred_dir_raw) if pred_dir_raw is not None else None,
                "pred_eval_id": item.get("pred_eval_id"),
                "checkpoint_path": item.get("checkpoint_path"),
                "checkpoint_sha256": item.get("checkpoint_sha256"),
            }
        )
    return validated


def _require_val_split(ds_index: dict[str, Any], action_name: str) -> None:
    """Chặn tuyệt đối việc quét lọc/xếp hạng trên tập test để chống rò rỉ dữ liệu."""
    if ds_index.get("split") != "val":
        raise ValueError(
            f"{action_name} chỉ được phép chạy trên tập 'val' (Val40); "
            f"nhận được split={ds_index.get('split')!r}. Tuyệt đối không mở Test100 để chọn tham số/checkpoint!"
        )


def _resolve_val_subset(
    ds_index: dict[str, Any],
    subset_pair_ids: Iterable[str] | None = None,
    subset_sample_ids: Iterable[str] | None = None,
) -> tuple[list[str], list[str], bool]:
    """Chốt danh sách pair_id và sample_id theo cặp v0/v1 đầy đủ."""
    if subset_pair_ids is not None and subset_sample_ids is not None:
        raise ValueError("Chỉ chọn một trong hai: subset_pair_ids hoặc subset_sample_ids")

    pairs_by_id = ds_index["pairs_by_id"]
    samples_by_id = ds_index["samples_by_id"]

    if subset_pair_ids is not None:
        pair_ids = list(dict.fromkeys(str(pid) for pid in subset_pair_ids))
        if not pair_ids:
            raise ValueError("subset_pair_ids không được rỗng")
        sample_ids: list[str] = []
        for pid in pair_ids:
            if pid not in pairs_by_id:
                raise ValueError(f"Không tìm thấy pair_id trong dataset: {pid!r}")
            variants = pairs_by_id[pid]["variants"]
            sample_ids.append(variants["v0"]["sample_id"])
            sample_ids.append(variants["v1"]["sample_id"])
        return pair_ids, sample_ids, True

    if subset_sample_ids is not None:
        sample_ids = list(dict.fromkeys(str(sid) for sid in subset_sample_ids))
        if not sample_ids:
            raise ValueError("subset_sample_ids không được rỗng")
        sample_set = set(sample_ids)
        pair_ids = []
        seen_pairs: set[str] = set()
        for sid in sample_ids:
            if sid not in samples_by_id:
                raise ValueError(f"Không tìm thấy sample_id trong dataset: {sid!r}")
            pid = samples_by_id[sid]["pair_id"]
            if pid not in seen_pairs:
                seen_pairs.add(pid)
                pair_ids.append(pid)
        for pid in pair_ids:
            variants = pairs_by_id[pid]["variants"]
            v0_id = variants["v0"]["sample_id"]
            v1_id = variants["v1"]["sample_id"]
            if v0_id not in sample_set or v1_id not in sample_set:
                raise ValueError(f"subset_sample_ids thiếu biến thể để ghép cặp {pid}: cần cả {v0_id} và {v1_id}")
        return pair_ids, sample_ids, True

    pair_ids = sorted(pairs_by_id.keys())
    sample_ids = []
    for pid in pair_ids:
        variants = pairs_by_id[pid]["variants"]
        sample_ids.append(variants["v0"]["sample_id"])
        sample_ids.append(variants["v1"]["sample_id"])
    return pair_ids, sample_ids, False


def _validate_candidate_prediction_dir(
    cand: dict[str, Any],
    dataset_root: Path,
    selected_sample_ids: list[str],
    total_dataset_samples: int,
) -> dict[str, Any]:
    """Kiểm tra thư mục predictions/<method>/ của một ứng viên qua io_contract và đọc metadata manifest."""
    if not cand.get("pred_dir"):
        raise ValueError(f"Ứng viên {cand['candidate_id']!r} không có pred_dir")
    pred_dir = Path(cand["pred_dir"]).resolve()
    manifest_path = pred_dir / PREDICTION_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Thiếu {PREDICTION_MANIFEST_FILENAME} cho ứng viên {cand['candidate_id']} tại {pred_dir}")

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    subset_arg = None if len(rows) == total_dataset_samples else selected_sample_ids

    val_res = validate_predictions_dir(
        pred_dir=pred_dir,
        dataset_root=dataset_root,
        expected_method=cand["method"],
        expected_eval_id=cand.get("pred_eval_id"),
        subset_sample_ids=subset_arg,
        check_image_content=True,
    )

    pred_path_by_sid = {str(r["sample_id"]): str(r["pred_path"]) for r in rows}
    pred_sha256_by_sid = {str(r["sample_id"]): str(r["pred_sha256"]) for r in rows}
    run_ids = sorted({str(r["run_id"]) for r in rows if r.get("run_id")})
    ckpt_paths = sorted({str(r["checkpoint_path"]) for r in rows if r.get("checkpoint_path")})
    ckpt_shas = sorted({str(r["checkpoint_sha256"]) for r in rows if r.get("checkpoint_sha256")})

    return {
        "pred_dir": pred_dir,
        "validation": val_res,
        "pred_path_by_sid": pred_path_by_sid,
        "pred_sha256_by_sid": pred_sha256_by_sid,
        "manifest_eval_id": val_res["eval_id"],
        "run_id": cand.get("run_id") or (run_ids[0] if len(run_ids) == 1 else "|".join(run_ids) or None),
        "checkpoint_path": cand.get("checkpoint_path") or (ckpt_paths[0] if len(ckpt_paths) == 1 else None),
        "checkpoint_sha256": cand.get("checkpoint_sha256") or (ckpt_shas[0] if len(ckpt_shas) == 1 else None),
    }


def _format_csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return value


def _resolve_u_reference_candidate(candidates: list[dict[str, Any]], u_candidate_id: str | None) -> str | None:
    u_cands = [c["candidate_id"] for c in candidates if c["method"] == "U"]
    if u_candidate_id is not None:
        if u_candidate_id not in {c["candidate_id"] for c in candidates}:
            raise ValueError(f"u_candidate_id={u_candidate_id!r} không có trong danh sách candidates")
        return u_candidate_id
    if len(u_cands) == 1:
        return u_cands[0]
    if len(u_cands) > 1:
        raise ValueError(f"Có nhiều ứng viên method='U' ({u_cands}); hãy chỉ định rõ u_candidate_id")
    return None


def _explain_tie_breaker(winner: dict[str, Any], runner_up: dict[str, Any] | None) -> str:
    """Xác định tiêu chí đã phân thắng bại giữa Rank 1 và Rank 2 theo thứ tự ưu tiên Val40."""
    if runner_up is None:
        return "single_candidate"

    def _psnr_val(row: dict[str, Any]) -> float:
        if row.get("psnr_mean") is not None:
            return float(row["psnr_mean"])
        return math.inf if int(row.get("psnr_inf_count", 0)) > 0 else -1e9

    def _harm_val(row: dict[str, Any]) -> float:
        hv = row.get("harm_rate_pct")
        return float(hv) if isinstance(hv, (int, float)) and not isinstance(hv, bool) else math.inf

    w_acc = -1.0 if winner.get("acc_target_pct") is None else float(winner["acc_target_pct"])
    r_acc = -1.0 if runner_up.get("acc_target_pct") is None else float(runner_up["acc_target_pct"])
    if abs(w_acc - r_acc) > 1e-9:
        return "acc_target_pct"

    if abs(_psnr_val(winner) - _psnr_val(runner_up)) > 1e-9:
        return "psnr_mean (tie-breaker 1)"

    if int(winner.get("psnr_inf_count", 0)) != int(runner_up.get("psnr_inf_count", 0)):
        return "psnr_inf_count (tie-breaker 1b)"

    w_pair = -1.0 if winner.get("pair_acc_pct") is None else float(winner["pair_acc_pct"])
    r_pair = -1.0 if runner_up.get("pair_acc_pct") is None else float(runner_up["pair_acc_pct"])
    if abs(w_pair - r_pair) > 1e-9:
        return "pair_acc_pct (tie-breaker 2a)"

    if abs(_harm_val(winner) - _harm_val(runner_up)) > 1e-9:
        return "harm_rate_pct (tie-breaker 2b)"

    w_ssim = -1.0 if winner.get("ssim_mean") is None else float(winner["ssim_mean"])
    r_ssim = -1.0 if runner_up.get("ssim_mean") is None else float(runner_up["ssim_mean"])
    if abs(w_ssim - r_ssim) > 1e-9:
        return "ssim_mean (tie-breaker 3)"

    return "candidate_id (deterministic)"


def run_baseline_sweep(config_path: Path | str) -> dict[str, Any]:
    """Chạy quét lưới ứng viên U/G/Med trên Val40, tính pixel metrics và xuất ảnh đối chứng 3x."""
    cfg_path = Path(config_path)
    cfg = _load_json_config(cfg_path)
    for req_key in ("eval_id", "dataset_root", "output_root", "candidates"):
        if req_key not in cfg:
            raise ValueError(f"Thiếu khóa bắt buộc {req_key!r} trong {cfg_path}")

    eval_id = str(cfg["eval_id"]).strip()
    if not eval_id:
        raise ValueError(f"eval_id không hợp lệ: {cfg['eval_id']!r}")

    ds_root = Path(cfg["dataset_root"]).resolve()
    output_root = Path(cfg["output_root"]).resolve()
    warmup = int(cfg.get("warmup", 2))
    candidates = _validate_candidates_spec(cfg["candidates"], require_pred_dir=False, allowed_methods=BASELINE_METHODS)
    u_ref_cid = _resolve_u_reference_candidate(candidates, cfg.get("u_candidate_id"))

    ds_index = load_manifest(ds_root, check_exists=True, load_native_meta=True)
    _require_val_split(ds_index, "run_baseline_sweep")

    selected_pair_ids, selected_sample_ids, is_subset = _resolve_val_subset(
        ds_index,
        subset_pair_ids=cfg.get("subset_pairs"),
        subset_sample_ids=cfg.get("subset_samples"),
    )

    audit_report = audit_dataset_integrity(ds_index, subset_pair_ids=selected_pair_ids, check_qc_csv=True)
    if not audit_report["passed"]:
        raise ValueError(f"Kiểm định Val40 thất bại ({len(audit_report['errors'])} lỗi): {audit_report['errors'][:5]}")

    samples_by_id = ds_index["samples_by_id"]
    tensors_cache = {
        sid: load_sample_tensors(samples_by_id[sid], load_clean=True, load_mask=True) for sid in selected_sample_ids
    }

    sweep_dir = output_root / eval_id
    sweep_dir.mkdir(parents=True, exist_ok=True)

    candidate_summaries: dict[str, dict[str, Any]] = {}
    candidate_records: list[dict[str, Any]] = []
    pred_dirs_by_cid: dict[str, Path] = {}
    pred_maps_by_cid: dict[str, dict[str, str]] = {}
    per_sample_by_cid_sid: dict[tuple[str, str], dict[str, Any]] = {}

    for cand in candidates:
        cid = cand["candidate_id"]
        method = cand["method"]
        cand_eval_id = f"{eval_id}__{cid}"
        cand_pred_dir = sweep_dir / "candidates" / cid / "predictions" / method

        run_summary = run_baseline_method(
            ds_index=ds_index,
            dataset_root=ds_root,
            eval_id=cand_eval_id,
            method=method,
            pred_dir=cand_pred_dir,
            params=cand["params"],
            run_id=cand["run_id"],
            subset_sample_ids=selected_sample_ids if is_subset else None,
            warmup=warmup,
        )
        val_info = _validate_candidate_prediction_dir(
            {**cand, "pred_dir": str(cand_pred_dir), "pred_eval_id": cand_eval_id},
            dataset_root=ds_root,
            selected_sample_ids=selected_sample_ids,
            total_dataset_samples=ds_index["sample_count"],
        )
        pred_dirs_by_cid[cid] = cand_pred_dir
        pred_maps_by_cid[cid] = val_info["pred_path_by_sid"]

        cand_rows: list[dict[str, Any]] = []
        for sid in selected_sample_ids:
            sample = samples_by_id[sid]
            tensors = tensors_cache[sid]
            pred_png = checked_relative_path(cand_pred_dir, val_info["pred_path_by_sid"][sid])
            pred_rgb = load_prediction_png_float(pred_png)
            px = compute_pixel_metrics(
                clean_rgb=tensors["clean"],
                pred_rgb=pred_rgb,
                valid_mask=tensors["V"],
                roi_xyxy_in_crop=sample["roi_xyxy_in_crop"],
                pixel_eligible=bool(sample["pixel_eligible"]),
            )
            mc = sample.get("marker_count")
            row = {
                "eval_id": eval_id,
                "split": sample["split"],
                "method": cid,
                "sample_id": sid,
                "pair_id": sample["pair_id"],
                "source_family_id": sample["source_family_id"],
                "variant": sample["variant"],
                "group": sample["group"],
                "subtype": "" if sample.get("subtype") is None else sample["subtype"],
                "capture_batch": sample["capture_batch"],
                "marker_count": "" if mc is None else int(mc),
                "pixel_eligible": bool(sample["pixel_eligible"]),
                "reading_eligible": bool(sample["reading_eligible"]),
                "valid_px_count": int(px["valid_px_count"]),
                "mse": _format_csv_cell(px["mse"]),
                "psnr": _format_csv_cell(px["psnr"]),
                "ssim": _format_csv_cell(px["ssim"]),
                "gt_target": sample["target"],
                "pred_target_raw": "",
                "pred_target_norm": "",
                "is_correct": "",
                "u_correct": "",
                "transition_from_u": "",
            }
            cand_rows.append(row)
            per_sample_by_cid_sid[(cid, sid)] = row

        cand_pair_rows = build_per_pair_rows(cand_rows)
        agg = aggregate_method_metrics(cand_rows, per_pair_rows=cand_pair_rows, methods=[cid])[cid]
        subgroups = compute_subgroup_summary(
            cand_rows,
            per_pair_rows=cand_pair_rows,
            subgroup_fields=("group", "subtype", "capture_batch"),
        )
        candidate_summaries[cid] = agg
        candidate_records.append(
            {
                "candidate_id": cid,
                "method": method,
                "run_id": cand["run_id"],
                "params": cand["params"] or {},
                "pred_dir": str(cand_pred_dir),
                "pred_eval_id": cand_eval_id,
                "n_pixel": agg["n_pixel"],
                "psnr_mean": agg["psnr_mean"],
                "psnr_inf_count": agg["psnr_inf_count"],
                "ssim_mean": agg["ssim_mean"],
                "median_filter_ms": float(run_summary["median_inference_ms"]),
                "median_total_ms": float(run_summary["median_total_ms"]),
                "subgroups": subgroups,
            }
        )

    u_psnr = None
    u_ssim = None
    if u_ref_cid is not None:
        u_psnr = candidate_summaries[u_ref_cid]["psnr_mean"]
        u_ssim = candidate_summaries[u_ref_cid]["ssim_mean"]

    csv_rows: list[dict[str, Any]] = []
    for rec in candidate_records:
        d_psnr = (rec["psnr_mean"] - u_psnr) if (u_psnr is not None and rec["psnr_mean"] is not None) else None
        d_ssim = (rec["ssim_mean"] - u_ssim) if (u_ssim is not None and rec["ssim_mean"] is not None) else None
        rec["delta_psnr_vs_u"] = d_psnr
        rec["delta_ssim_vs_u"] = d_ssim
        csv_rows.append(
            {
                "candidate_id": rec["candidate_id"],
                "method": rec["method"],
                "run_id": rec["run_id"],
                "params_json": json.dumps(rec["params"], ensure_ascii=False, sort_keys=True),
                "n_pixel": rec["n_pixel"],
                "psnr_mean": _format_csv_cell(rec["psnr_mean"]),
                "psnr_inf_count": rec["psnr_inf_count"],
                "ssim_mean": _format_csv_cell(rec["ssim_mean"]),
                "delta_psnr_vs_u": _format_csv_cell(d_psnr),
                "delta_ssim_vs_u": _format_csv_cell(d_ssim),
                "median_filter_ms": round(rec["median_filter_ms"], 4),
                "median_total_ms": round(rec["median_total_ms"], 4),
                "pred_dir": rec["pred_dir"],
                "pred_eval_id": rec["pred_eval_id"],
            }
        )

    pixel_ranking_by_method: dict[str, list[dict[str, Any]]] = {}
    for m in BASELINE_METHODS:
        m_summaries = {
            rec["candidate_id"]: candidate_summaries[rec["candidate_id"]]
            for rec in candidate_records
            if rec["method"] == m
        }
        if m_summaries:
            pixel_ranking_by_method[m] = rank_methods_val40(m_summaries)

    _write_csv(sweep_dir / "sweep_pixel_summary.csv", SWEEP_SUMMARY_COLUMNS, csv_rows)
    _write_json(
        sweep_dir / "sweep_pixel_summary.json",
        {
            "eval_id": eval_id,
            "split": ds_index["split"],
            "protocol_version": PROTOCOL_VERSION,
            "ranking_mode": "pixel_only_screening_not_final",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_root": str(ds_root),
            "is_subset": is_subset,
            "selected_pair_count": len(selected_pair_ids),
            "selected_sample_count": len(selected_sample_ids),
            "u_reference_candidate": u_ref_cid,
            "environment": _collect_environment_info(),
            "dataset_audit": {
                "passed": audit_report["passed"],
                "checked_pairs": audit_report["checked_pairs"],
                "checked_samples": audit_report["checked_samples"],
                "v_full_valid_count": audit_report["v_full_valid_count"],
                "min_valid_ratio": audit_report["min_valid_ratio"],
                "pixel_eligible_count": audit_report["pixel_eligible_count"],
                "reading_eligible_count": audit_report["reading_eligible_count"],
                "qc_csv_mismatches": audit_report["qc_csv_mismatches"],
            },
            "candidates": candidate_records,
            "pixel_ranking_by_method": pixel_ranking_by_method,
        },
    )

    rendered_figures: list[str] = []
    fig_pairs = cfg.get("tradeoff_figure_pairs") or []
    if fig_pairs:
        fig_cands = cfg.get("tradeoff_figure_candidates") or [c["candidate_id"] for c in candidates]
        missing_fc = [cid for cid in fig_cands if cid not in pred_dirs_by_cid]
        if missing_fc:
            raise ValueError(f"tradeoff_figure_candidates chứa ID không tồn tại: {missing_fc}")

        blind_cfg = cfg.get("blind_eval") or {}
        box_wh = tuple(int(v) for v in blind_cfg.get("box_wh", DEFAULT_CONTEXT_BOX_WH))
        zoom_scale = int(blind_cfg.get("zoom_scale", DEFAULT_ZOOM_SCALE))
        pairs_by_id = ds_index["pairs_by_id"]

        for pid in fig_pairs:
            if pid not in pairs_by_id:
                raise ValueError(f"tradeoff_figure_pairs chứa pair_id không tồn tại: {pid!r}")
            pair_entry = pairs_by_id[pid]
            payloads: dict[str, dict[str, Any]] = {}
            for var_name in ("v0", "v1"):
                sid = pair_entry["variants"][var_name]["sample_id"]
                sample = samples_by_id[sid]
                method_imgs: dict[str, np.ndarray] = {}
                method_metrics: dict[str, dict[str, Any]] = {}
                for cid in fig_cands:
                    pred_png = checked_relative_path(pred_dirs_by_cid[cid], pred_maps_by_cid[cid][sid])
                    method_imgs[cid] = load_prediction_png_float(pred_png)
                    method_metrics[cid] = per_sample_by_cid_sid[(cid, sid)]
                payloads[var_name] = {
                    "sample_record": sample,
                    "tensors": tensors_cache[sid],
                    "method_images": method_imgs,
                    "metrics_by_method": method_metrics,
                }
            fig_out = sweep_dir / "figures" / f"{pid}_filter_tradeoff.png"
            render_pair_comparison_figure(
                pair_id=pid,
                v0_payload=payloads["v0"],
                v1_payload=payloads["v1"],
                out_path=fig_out,
                method_order=fig_cands,
                box_wh=(box_wh[0], box_wh[1]),
                scale=zoom_scale,
            )
            rendered_figures.append(str(fig_out))

    return {
        "eval_id": eval_id,
        "split": ds_index["split"],
        "sweep_dir": str(sweep_dir),
        "summary_csv": str(sweep_dir / "sweep_pixel_summary.csv"),
        "summary_json": str(sweep_dir / "sweep_pixel_summary.json"),
        "candidate_records": candidate_records,
        "pixel_ranking_by_method": pixel_ranking_by_method,
        "rendered_figures": rendered_figures,
    }


def _load_key_map(blind_dir: Path) -> dict[str, dict[str, Any]]:
    """Đọc candidate_blind_key.json (hoặc fallback blind_reading_key.json từ evaluator)."""
    cand_key = blind_dir / "candidate_blind_key.json"
    std_key = blind_dir / "blind_reading_key.json"
    if cand_key.is_file():
        data = json.loads(cand_key.read_text(encoding="utf-8"))
        for bid, entry in data.items():
            for req in CANDIDATE_BLIND_KEY_FIELDS:
                if req not in entry:
                    raise ValueError(f"Thiếu trường {req!r} trong {cand_key} cho {bid}")
        return data
    if std_key.is_file():
        data = json.loads(std_key.read_text(encoding="utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for bid, entry in data.items():
            copied = dict(entry)
            copied.setdefault("candidate_id", entry["method"])
            copied.setdefault("run_id", None)
            copied.setdefault("checkpoint_path", None)
            copied.setdefault("checkpoint_sha256", None)
            out[bid] = copied
        return out
    raise FileNotFoundError(f"Không tìm thấy candidate_blind_key.json hoặc blind_reading_key.json tại {blind_dir}")


def export_candidate_blind_pack(
    ds_index: dict[str, Any],
    candidates: list[dict[str, Any]],
    output_dir: Path | str,
    eval_id: str,
    dataset_root: Path | str,
    subset_pair_ids: Iterable[str] | None = None,
    subset_sample_ids: Iterable[str] | None = None,
    seed: int = DEFAULT_BLIND_SEED,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    zoom_scale: int = DEFAULT_ZOOM_SCALE,
    reading_protocol: str = "two_readers_with_adjudication",
    reuse_u_blind_dir: Path | str | None = None,
    draw_roi_guide: bool = DEFAULT_DRAW_ROI_GUIDE,
    guide_pad_px: int = DEFAULT_ROI_GUIDE_PAD_PX,
) -> dict[str, Any]:
    """Xuất gói chấm mù ẩn danh chung cho nhiều ứng viên (kể cả trùng tên method như G_* hoặc C_step*)."""
    _require_val_split(ds_index, "export_candidate_blind_pack")
    if not isinstance(eval_id, str) or not eval_id.strip():
        raise ValueError(f"eval_id không hợp lệ: {eval_id!r}")

    ds_root = Path(dataset_root).resolve()
    validated_cands = _validate_candidates_spec(candidates, require_pred_dir=True, allowed_methods=VALID_METHODS)
    _, selected_sample_ids, _ = _resolve_val_subset(
        ds_index,
        subset_pair_ids=subset_pair_ids,
        subset_sample_ids=subset_sample_ids,
    )

    samples_by_id = ds_index["samples_by_id"]
    eligible_sids = sorted(sid for sid in selected_sample_ids if bool(samples_by_id[sid].get("reading_eligible")))
    if not eligible_sids:
        raise ValueError("Không có mẫu nào đạt reading_eligible=True để xuất phiếu chấm mù")

    # Kiểm tra trước mọi thư mục predictions/<method>/ của các ứng viên
    cand_infos: dict[str, dict[str, Any]] = {}
    for cand in validated_cands:
        cand_infos[cand["candidate_id"]] = _validate_candidate_prediction_dir(
            cand,
            dataset_root=ds_root,
            selected_sample_ids=selected_sample_ids,
            total_dataset_samples=ds_index["sample_count"],
        )

    export_cands = list(validated_cands)
    reused_u_info: dict[str, Any] | None = None
    if reuse_u_blind_dir is not None:
        u_dir = Path(reuse_u_blind_dir).resolve()
        u_cands = [c for c in validated_cands if c["method"] == "U"]
        expected_u_shas: dict[tuple[str, str], str] | None = None
        if len(u_cands) == 1:
            u_cid = u_cands[0]["candidate_id"]
            expected_u_shas = {
                (u_cid, sid): sha
                for sid, sha in cand_infos[u_cid]["pred_sha256_by_sid"].items()
                if sid in set(eligible_sids)
            }
        u_res = load_and_resolve_candidate_blind_reading(
            blind_dir=u_dir,
            ds_index=ds_index,
            single_reader=True,
            require_complete=True,
            export_pending_adjudication=False,
            expected_pred_sha256_by_cid_sid=expected_u_shas,
        )
        u_sids_found = {
            sid for (cid, sid), item in u_res["resolved_by_candidate_sample"].items() if item["method"] == "U"
        }
        missing_u = sorted(set(eligible_sids) - u_sids_found)
        if missing_u:
            raise ValueError(
                f"reuse_u_blind_dir={u_dir} thiếu kết quả chấm đọc cho U ở các mẫu: {missing_u[:5]}"
            )
        export_cands = [c for c in validated_cands if c["method"] != "U"]
        reused_u_info = {
            "reuse_u_blind_dir": str(u_dir),
            "skipped_u_candidates": [c["candidate_id"] for c in u_cands],
            "u_samples_covered": len(eligible_sids),
            "u_reuse_reading_protocol": u_res["stats"]["reading_protocol"],
        }

    if not export_cands:
        raise ValueError("Không còn ứng viên nào cần xuất crop chấm mù sau khi loại U tái sử dụng")

    # Sắp xếp tất định và xáo trộn tách liền kề cùng pair_id theo seed
    export_cid_sorted = sorted(c["candidate_id"] for c in export_cands)
    cand_by_id = {c["candidate_id"]: c for c in export_cands}
    raw_items: list[tuple[str, str]] = [(sid, cid) for sid in eligible_sids for cid in export_cid_sorted]
    pair_id_of = {sid: str(samples_by_id[sid]["pair_id"]) for sid in eligible_sids}
    items = shuffle_with_min_separation(raw_items, pair_id_of=pair_id_of, seed=seed)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for stale in crops_dir.glob("BL-*.png"):
        if stale.is_file():
            stale.unlink()

    sheet_rows: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}

    for idx, (sid, cid) in enumerate(items, start=1):
        sample = samples_by_id[sid]
        roi_xyxy = sample.get("roi_xyxy_in_crop")
        if roi_xyxy is None:
            raise ValueError(f"Mẫu {sid} thiếu roi_xyxy_in_crop")

        info = cand_infos[cid]
        cand = cand_by_id[cid]
        pred_png = checked_relative_path(info["pred_dir"], info["pred_path_by_sid"][sid])
        img_u8 = quantize_rgb_float_to_uint8(load_prediction_png_float(pred_png))
        zoomed = make_target_context_crop(
            img_u8,
            roi_xyxy,
            box_wh=box_wh,
            scale=zoom_scale,
            draw_roi_guide=draw_roi_guide,
            guide_pad_px=guide_pad_px,
        )

        bid = f"BL-{idx:04d}"
        rel_crop_path = f"crops/{bid}.png"
        Image.fromarray(zoomed, mode="RGB").save(out_dir / rel_crop_path, format="PNG")

        sheet_rows.append(
            {
                "blind_id": bid,
                "crop_image_path": rel_crop_path,
                "reader_1_text": "",
                "reader_2_text": "",
                "notes": "",
            }
        )
        key_entry = {
            "eval_id": eval_id,
            "split": sample["split"],
            "candidate_id": cid,
            "method": cand["method"],
            "run_id": info["run_id"],
            "checkpoint_path": info["checkpoint_path"],
            "checkpoint_sha256": info["checkpoint_sha256"],
            "sample_id": sid,
            "pair_id": sample["pair_id"],
            "source_family_id": sample["source_family_id"],
            "variant": sample["variant"],
            "gt_target": sample["target"],
        }
        key_rec = {k: key_entry[k] for k in CANDIDATE_BLIND_KEY_FIELDS}
        key_rec["pred_sha256"] = info["pred_sha256_by_sid"][sid]
        key_map[bid] = key_rec

    sheet_path = out_dir / "blind_reading_sheet.csv"
    key_path = out_dir / "candidate_blind_key.json"
    _write_csv(sheet_path, BLIND_READING_SHEET_COLUMNS, sheet_rows)
    _write_json(key_path, key_map)

    # Hậu kiểm chống rò rỉ nghiêm ngặt
    validate_blind_reading_sheet(sheet_path, require_filled=False)
    for row in sheet_rows:
        for cid in export_cid_sorted:
            if cid in row["crop_image_path"]:
                raise ValueError(f"Rò rỉ candidate_id {cid!r} trong crop_image_path: {row['crop_image_path']!r}")

    manifest_meta = {
        "eval_id": eval_id,
        "split": ds_index["split"],
        "protocol_version": PROTOCOL_VERSION,
        "reading_protocol": reading_protocol,
        "seed": seed,
        "box_wh": list(box_wh),
        "zoom_scale": zoom_scale,
        "draw_roi_guide": bool(draw_roi_guide),
        "guide_pad_px": int(guide_pad_px),
        "eligible_samples": len(eligible_sids),
        "exported_candidates": export_cid_sorted,
        "total_items": len(sheet_rows),
        "sheet_path": str(sheet_path),
        "key_path": str(key_path),
        "reused_u_info": reused_u_info,
    }
    _write_json(out_dir / "blind_export_manifest.json", manifest_meta)
    return manifest_meta


def load_and_resolve_candidate_blind_reading(
    blind_dir: Path | str,
    ds_index: dict[str, Any],
    adjudication_path: Path | str | None = None,
    single_reader: bool = False,
    require_complete: bool = True,
    export_pending_adjudication: bool = True,
    expected_pred_sha256_by_cid_sid: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Nạp phiếu chấm mù ứng viên; hỗ trợ --single-reader riêng cho Val40 hoặc 2 người đọc + phân xử."""
    if single_reader and ds_index.get("split") != "val":
        raise ValueError(
            "Chế độ --single-reader chỉ được phép dùng trên tập val (Val40); "
            "tập test bắt buộc 2 người đọc độc lập và người thứ 3 phân xử."
        )

    b_dir = Path(blind_dir).resolve()
    sheet_path = b_dir / "blind_reading_sheet.csv"
    adj_path = Path(adjudication_path).resolve() if adjudication_path is not None else (b_dir / "adjudication_log.csv")

    validate_blind_reading_sheet(
        sheet_path,
        require_filled=(require_complete and not single_reader),
        single_reader_val=single_reader,
    )
    _, sheet_rows = _read_csv_with_header(sheet_path)
    key_map = _load_key_map(b_dir)

    sheet_ids = {r["blind_id"] for r in sheet_rows}
    key_ids = set(key_map.keys())
    if sheet_ids != key_ids:
        raise ValueError(
            f"Lệch blind_id giữa {sheet_path.name} và key "
            f"(thiếu trong key={sorted(sheet_ids - key_ids)[:5]}, thiếu trong sheet={sorted(key_ids - sheet_ids)[:5]})"
        )

    adj_map: dict[str, dict[str, str]] = {}
    if adj_path.is_file():
        adj_cols, adj_rows = _read_csv_with_header(adj_path)
        if tuple(adj_cols) not in (CANDIDATE_ADJUDICATION_COLUMNS, ADJUDICATION_LOG_COLUMNS):
            raise ValueError(f"Schema adjudication_log không hợp lệ tại {adj_path}: {adj_cols}")
        for idx_a, adj_row in enumerate(adj_rows, start=1):
            bid = adj_row["blind_id"].strip()
            if not bid or bid in adj_map or bid not in key_map:
                raise ValueError(f"blind_id không hợp lệ/trùng tại {adj_path} dòng {idx_a}: {bid!r}")
            if not adj_row["final_text"].strip():
                raise ValueError(f"Thiếu final_text tại {adj_path} dòng {idx_a} ({bid})")
            if not adj_row["adjudicator"].strip():
                raise ValueError(f"Thiếu adjudicator tại {adj_path} dòng {idx_a} ({bid})")
            if not adj_row["reason"].strip():
                raise ValueError(f"Thiếu reason tại {adj_path} dòng {idx_a} ({bid})")
            meta = key_map[bid]
            if adj_row["sample_id"].strip() != meta["sample_id"] or adj_row["method"].strip() != meta["method"]:
                raise ValueError(f"Lệch sample_id/method tại {adj_path} cho {bid}")
            if "candidate_id" in adj_row and adj_row["candidate_id"].strip() != meta["candidate_id"]:
                raise ValueError(f"Lệch candidate_id tại {adj_path} cho {bid}")
            adj_map[bid] = adj_row

    samples_by_id = ds_index["samples_by_id"]
    resolved: dict[tuple[str, str], dict[str, Any]] = {}
    unresolved_rows: list[dict[str, str]] = []

    skipped_unfilled = 0
    disagreement_count = 0
    adjudicated_count = 0
    unreadable_count = 0
    dual_checked_count = 0
    pred_sha256_verified_count = 0
    pred_sha256_missing_legacy_count = 0

    for row in sheet_rows:
        bid = row["blind_id"]
        meta = key_map[bid]
        cid = str(meta["candidate_id"])
        method = str(meta["method"])
        sid = str(meta["sample_id"])

        if meta.get("split") != ds_index["split"]:
            raise ValueError(f"Lệch split cho {bid}: {meta.get('split')!r} != {ds_index['split']!r}")
        if sid not in samples_by_id:
            raise ValueError(f"Không tìm thấy sample_id {sid!r} ({bid}) trong ds_index")
        sample = samples_by_id[sid]
        if meta["gt_target"] != sample["target"]:
            raise ValueError(f"Lệch gt_target cho {sid} ({bid}): {meta['gt_target']!r} != {sample['target']!r}")

        if expected_pred_sha256_by_cid_sid is not None:
            lookup_sha = expected_pred_sha256_by_cid_sid.get((cid, sid))
            if lookup_sha is None and method == "U":
                # Hỗ trợ reuse U từ val40_d04_locked (candidate_id trong key là "U", trong T05 là "U_identity")
                lookup_sha = next(
                    (
                        sha
                        for (c_k, s_k), sha in expected_pred_sha256_by_cid_sid.items()
                        if s_k == sid and (c_k == "U" or c_k.startswith("U_"))
                    ),
                    None,
                )
            if lookup_sha is not None:
                key_sha = meta.get("pred_sha256")
                if isinstance(key_sha, str) and key_sha.strip():
                    if key_sha != lookup_sha:
                        raise ValueError(
                            f"Lệch pred_sha256 cho ({cid}, {sid}) tại {bid}: "
                            f"blind_key={key_sha} != predictions={lookup_sha}"
                        )
                    pred_sha256_verified_count += 1
                else:
                    pred_sha256_missing_legacy_count += 1

        r1_raw = row["reader_1_text"].strip()
        r2_raw = row["reader_2_text"].strip()

        if single_reader:
            if not r1_raw:
                if require_complete:
                    raise ValueError(f"Thiếu reader_1_text ở dòng {bid} (chế độ single-reader)")
                skipped_unfilled += 1
                continue
        else:
            if not r1_raw or not r2_raw:
                if require_complete:
                    raise ValueError(f"Thiếu câu trả lời người đọc ở dòng {bid}")
                skipped_unfilled += 1
                continue

        group = sample["group"]
        if single_reader and not r2_raw:
            final_raw = r1_raw
            final_norm = normalize_answer(final_raw, group)
            disagreed = False
            adjudicated = False
        else:
            dual_checked_count += 1
            r1_norm = normalize_answer(r1_raw, group)
            r2_norm = normalize_answer(r2_raw, group)
            if r1_norm == r2_norm:
                final_raw = r1_raw
                final_norm = r1_norm
                disagreed = False
                adjudicated = False
            else:
                disagreed = True
                disagreement_count += 1
                adj_entry = adj_map.get(bid)
                if adj_entry is None:
                    unresolved_rows.append(
                        {
                            "blind_id": bid,
                            "sample_id": sid,
                            "candidate_id": cid,
                            "method": method,
                            "reader_1_text": r1_raw,
                            "reader_2_text": r2_raw,
                            "final_text": "",
                            "adjudicator": "",
                            "reason": "",
                        }
                    )
                    continue
                adj_r1_norm = normalize_answer(adj_entry["reader_1_text"].strip(), group)
                adj_r2_norm = normalize_answer(adj_entry["reader_2_text"].strip(), group)
                if adj_r1_norm != r1_norm or adj_r2_norm != r2_norm:
                    raise ValueError(
                        f"Dòng phân xử {bid} trong {adj_path} không khớp câu trả lời hiện tại trong phiếu chấm"
                    )
                final_raw = adj_entry["final_text"].strip()
                final_norm = normalize_answer(final_raw, group)
                adjudicated = True
                adjudicated_count += 1

        correct = int(is_answer_correct(final_raw, meta["gt_target"], group))
        is_unreadable = final_norm == UNREADABLE_LABEL
        if is_unreadable:
            unreadable_count += 1

        pair_key = (cid, sid)
        if pair_key in resolved:
            raise ValueError(f"Trùng kết quả chấm mù cho (candidate_id={cid}, sample_id={sid})")

        resolved[pair_key] = {
            "blind_id": bid,
            "candidate_id": cid,
            "method": method,
            "sample_id": sid,
            "gt_target": meta["gt_target"],
            "pred_target_raw": final_raw,
            "pred_target_norm": final_norm,
            "is_correct": correct,
            "is_unreadable": is_unreadable,
            "disagreed": disagreed,
            "adjudicated": adjudicated,
        }

    if unresolved_rows:
        pending_path = b_dir / "adjudication_pending.csv"
        if export_pending_adjudication:
            _write_csv(pending_path, CANDIDATE_ADJUDICATION_COLUMNS, unresolved_rows)
        raise ValueError(
            f"Phát hiện {len(unresolved_rows)} ca bất đồng chưa phân xử "
            f"(vd: {[r['blind_id'] for r in unresolved_rows[:5]]})."
            + (f" Đã xuất tại: {pending_path}" if export_pending_adjudication else "")
        )

    total_scored = len(resolved)
    disagree_rate = float(100.0 * disagreement_count / dual_checked_count) if dual_checked_count > 0 else 0.0
    reading_protocol = "single_reader_val_self_check" if (single_reader and dual_checked_count == 0) else "two_readers_with_adjudication"
    return {
        "resolved_by_candidate_sample": resolved,
        "stats": {
            "reading_protocol": reading_protocol,
            "total_items": total_scored,
            "dual_checked_items": dual_checked_count,
            "skipped_unfilled": skipped_unfilled,
            "disagreement_count": disagreement_count,
            "disagreement_rate_pct": disagree_rate,
            "adjudicated_count": adjudicated_count,
            "unreadable_count": unreadable_count,
            "pred_sha256_verified_count": pred_sha256_verified_count,
            "pred_sha256_missing_legacy_count": pred_sha256_missing_legacy_count,
        },
    }


def _check_all_support_equal(
    per_sample_rows: list[dict[str, Any]],
    per_pair_rows: list[dict[str, Any]],
    candidate_ids: list[str],
    has_blind: bool,
) -> dict[str, Any]:
    """Kiểm tra bắt buộc Common Support trên pixel, reading, pair và harm trước khi xếp hạng."""
    pixel_cs = compute_common_support(per_sample_rows, methods=candidate_ids, criterion="pixel")
    if not pixel_cs["all_equal"] or pixel_cs["common_count"] == 0:
        raise ValueError(
            f"Vi phạm Common Support ở mức pixel giữa các ứng viên: "
            f"counts={pixel_cs['per_method_counts']}, common={pixel_cs['common_count']}"
        )

    reading_cs = compute_common_support(per_sample_rows, methods=candidate_ids, criterion="reading")
    harm_cs = compute_common_support(per_sample_rows, methods=candidate_ids, criterion="harm")

    pair_sets: dict[str, set[str]] = {cid: set() for cid in candidate_ids}
    for pr in per_pair_rows:
        cid = str(pr["method"])
        if cid in pair_sets and bool(pr["pair_reading_eligible"]) and pr["pair_correct"] in (0, 1):
            pair_sets[cid].add(str(pr["pair_id"]))
    pair_common = sorted(set.intersection(*pair_sets.values())) if pair_sets else []
    pair_counts = {cid: len(pair_sets[cid]) for cid in candidate_ids}
    pair_all_equal = all(pair_sets[cid] == pair_sets[candidate_ids[0]] for cid in candidate_ids)
    pair_cs = {
        "criterion": "pair",
        "methods": candidate_ids,
        "common_pair_ids": pair_common,
        "common_count": len(pair_common),
        "per_method_counts": pair_counts,
        "all_equal": pair_all_equal,
    }

    if has_blind:
        for label, cs in (("reading", reading_cs), ("pair", pair_cs), ("harm", harm_cs)):
            if not cs["all_equal"]:
                raise ValueError(
                    f"Vi phạm Common Support ở tiêu chí {label!r} khi xếp hạng: "
                    f"counts={cs['per_method_counts']}, common={cs['common_count']}"
                )
        if reading_cs["common_count"] == 0:
            raise ValueError("Chưa có mẫu chấm đọc chung (N_read=0) dù đã truyền --blind-dir")

    return {"pixel": pixel_cs, "reading": reading_cs, "pair": pair_cs, "harm": harm_cs}


def rank_val40_candidates(
    dataset_root: Path | str,
    candidates: list[dict[str, Any]],
    output_dir: Path | str,
    eval_id: str,
    blind_dir: Path | str | None = None,
    adjudication_log: Path | str | None = None,
    single_reader: bool = False,
    reuse_u_blind_dir: Path | str | None = None,
    u_candidate_id: str | None = None,
    subset_pair_ids: Iterable[str] | None = None,
    subset_sample_ids: Iterable[str] | None = None,
    group_by_method: bool = False,
    require_complete_blind: bool = True,
) -> dict[str, Any]:
    """Chấm, kiểm tra Common Support và xếp hạng ứng viên trên Val40 theo thứ tự ưu tiên EVAL_PROTOCOL_V1."""
    ds_root = Path(dataset_root).resolve()
    ds_index = load_manifest(ds_root, check_exists=True, load_native_meta=True)
    _require_val_split(ds_index, "rank_val40_candidates")

    validated_cands = _validate_candidates_spec(candidates, require_pred_dir=True, allowed_methods=VALID_METHODS)
    cand_ids = [c["candidate_id"] for c in validated_cands]
    cand_meta_by_id = {c["candidate_id"]: c for c in validated_cands}

    selected_pair_ids, selected_sample_ids, is_subset = _resolve_val_subset(
        ds_index,
        subset_pair_ids=subset_pair_ids,
        subset_sample_ids=subset_sample_ids,
    )

    audit_report = audit_dataset_integrity(ds_index, subset_pair_ids=selected_pair_ids, check_qc_csv=True)
    if not audit_report["passed"]:
        raise ValueError(f"Kiểm định Val40 thất bại ({len(audit_report['errors'])} lỗi): {audit_report['errors'][:5]}")

    cand_infos: dict[str, dict[str, Any]] = {}
    for cand in validated_cands:
        cand_infos[cand["candidate_id"]] = _validate_candidate_prediction_dir(
            cand,
            dataset_root=ds_root,
            selected_sample_ids=selected_sample_ids,
            total_dataset_samples=ds_index["sample_count"],
        )

    expected_sha_by_cid_sid: dict[tuple[str, str], str] = {}
    selected_sid_set = set(selected_sample_ids)
    for cid, info in cand_infos.items():
        for sid, sha in info["pred_sha256_by_sid"].items():
            if sid in selected_sid_set:
                expected_sha_by_cid_sid[(cid, sid)] = sha

    blind_resolved: dict[tuple[str, str], dict[str, Any]] = {}
    blind_stats: dict[str, Any] | None = None
    if blind_dir is not None:
        blind_pack = load_and_resolve_candidate_blind_reading(
            blind_dir=blind_dir,
            ds_index=ds_index,
            adjudication_path=adjudication_log,
            single_reader=single_reader,
            require_complete=require_complete_blind,
            expected_pred_sha256_by_cid_sid=expected_sha_by_cid_sid,
        )
        blind_resolved.update(blind_pack["resolved_by_candidate_sample"])
        blind_stats = blind_pack["stats"]

    u_ref_cid = _resolve_u_reference_candidate(validated_cands, u_candidate_id)
    u_correct_by_sid: dict[str, int] = {}
    u_reuse_reading_protocol: str | None = None

    if reuse_u_blind_dir is not None:
        u_expected_sha = (
            {
                (u_ref_cid, sid): expected_sha_by_cid_sid[(u_ref_cid, sid)]
                for sid in selected_sample_ids
                if (u_ref_cid, sid) in expected_sha_by_cid_sid
            }
            if u_ref_cid is not None
            else None
        )
        u_pack = load_and_resolve_candidate_blind_reading(
            blind_dir=reuse_u_blind_dir,
            ds_index=ds_index,
            single_reader=True,
            require_complete=True,
            export_pending_adjudication=False,
            expected_pred_sha256_by_cid_sid=u_expected_sha,
        )
        u_reuse_reading_protocol = u_pack["stats"]["reading_protocol"]
        for (_, sid), item in u_pack["resolved_by_candidate_sample"].items():
            if item["method"] == "U":
                u_correct_by_sid[sid] = int(item["is_correct"])
                if u_ref_cid is not None and (u_ref_cid, sid) not in blind_resolved:
                    blind_resolved[(u_ref_cid, sid)] = {**item, "candidate_id": u_ref_cid}

    if u_ref_cid is not None:
        for sid in selected_sample_ids:
            if (u_ref_cid, sid) in blind_resolved:
                u_correct_by_sid[sid] = int(blind_resolved[(u_ref_cid, sid)]["is_correct"])

    samples_by_id = ds_index["samples_by_id"]
    tensors_cache = {
        sid: load_sample_tensors(samples_by_id[sid], load_clean=True, load_mask=True) for sid in selected_sample_ids
    }

    per_sample_rows: list[dict[str, Any]] = []
    for cand in validated_cands:
        cid = cand["candidate_id"]
        info = cand_infos[cid]
        for sid in selected_sample_ids:
            sample = samples_by_id[sid]
            tensors = tensors_cache[sid]
            pred_png = checked_relative_path(info["pred_dir"], info["pred_path_by_sid"][sid])
            pred_rgb = load_prediction_png_float(pred_png)
            px = compute_pixel_metrics(
                clean_rgb=tensors["clean"],
                pred_rgb=pred_rgb,
                valid_mask=tensors["V"],
                roi_xyxy_in_crop=sample["roi_xyxy_in_crop"],
                pixel_eligible=bool(sample["pixel_eligible"]),
            )

            read_ok = bool(sample["reading_eligible"])
            read_info = blind_resolved.get((cid, sid)) if read_ok else None
            is_ok = int(read_info["is_correct"]) if read_info is not None else None
            u_ok = u_correct_by_sid.get(sid) if (read_ok and is_ok is not None) else None
            trans = classify_transition(u_ok, is_ok) if (u_ok is not None and is_ok is not None) else ""
            mc = sample.get("marker_count")

            per_sample_rows.append(
                {
                    "eval_id": eval_id,
                    "split": sample["split"],
                    "method": cid,
                    "sample_id": sid,
                    "pair_id": sample["pair_id"],
                    "source_family_id": sample["source_family_id"],
                    "variant": sample["variant"],
                    "group": sample["group"],
                    "subtype": "" if sample.get("subtype") is None else sample["subtype"],
                    "capture_batch": sample["capture_batch"],
                    "marker_count": "" if mc is None else int(mc),
                    "pixel_eligible": bool(sample["pixel_eligible"]),
                    "reading_eligible": read_ok,
                    "valid_px_count": int(px["valid_px_count"]),
                    "mse": _format_csv_cell(px["mse"]),
                    "psnr": _format_csv_cell(px["psnr"]),
                    "ssim": _format_csv_cell(px["ssim"]),
                    "gt_target": sample["target"],
                    "pred_target_raw": read_info["pred_target_raw"] if read_info else "",
                    "pred_target_norm": read_info["pred_target_norm"] if read_info else "",
                    "is_correct": is_ok if is_ok is not None else "",
                    "u_correct": u_ok if u_ok is not None else "",
                    "transition_from_u": trans,
                }
            )

    per_pair_rows = build_per_pair_rows(per_sample_rows)
    has_blind = blind_dir is not None or bool(blind_resolved)
    common_support = _check_all_support_equal(per_sample_rows, per_pair_rows, cand_ids, has_blind=has_blind)

    summaries = aggregate_method_metrics(per_sample_rows, per_pair_rows=per_pair_rows, methods=cand_ids)
    overall_ranked = rank_methods_val40(summaries)

    # Tính thứ hạng riêng trong từng method (dùng cho cả D04 lẫn T05)
    by_method_buckets: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for cid in cand_ids:
        by_method_buckets[cand_meta_by_id[cid]["method"]][cid] = summaries[cid]

    ranked_by_method: dict[str, list[dict[str, Any]]] = {}
    winners_by_method: dict[str, dict[str, Any]] = {}
    method_rank_lookup: dict[str, int] = {}

    for m, bucket in by_method_buckets.items():
        m_ranked = rank_methods_val40(bucket)
        enriched_list: list[dict[str, Any]] = []
        for idx_m, entry in enumerate(m_ranked):
            cid = entry["method"]
            info = cand_infos[cid]
            meta = cand_meta_by_id[cid]
            runner = m_ranked[idx_m + 1] if idx_m + 1 < len(m_ranked) else None
            enriched = {
                **entry,
                "candidate_id": cid,
                "method": m,
                "method_rank": entry["rank"],
                "run_id": info["run_id"],
                "params": meta["params"] or {},
                "checkpoint_path": info["checkpoint_path"],
                "checkpoint_sha256": info["checkpoint_sha256"],
                "harm_num": summaries[cid]["harm_num"],
                "harm_den": summaries[cid]["harm_den"],
                "transitions": summaries[cid]["transitions"],
                "tie_breaker_vs_next": _explain_tie_breaker(entry, runner),
            }
            enriched_list.append(enriched)
            method_rank_lookup[cid] = entry["rank"]
        ranked_by_method[m] = enriched_list
        winners_by_method[m] = enriched_list[0]

    overall_enriched: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    for idx_o, entry in enumerate(overall_ranked):
        cid = entry["method"]
        info = cand_infos[cid]
        meta = cand_meta_by_id[cid]
        runner = overall_ranked[idx_o + 1] if idx_o + 1 < len(overall_ranked) else None
        rec = {
            **entry,
            "candidate_id": cid,
            "method": meta["method"],
            "method_rank": method_rank_lookup[cid],
            "run_id": info["run_id"],
            "params": meta["params"] or {},
            "checkpoint_path": info["checkpoint_path"],
            "checkpoint_sha256": info["checkpoint_sha256"],
            "harm_num": summaries[cid]["harm_num"],
            "harm_den": summaries[cid]["harm_den"],
            "transitions": summaries[cid]["transitions"],
            "tie_breaker_vs_next": _explain_tie_breaker(entry, runner),
        }
        overall_enriched.append(rec)
        table_rows.append(
            {
                "rank": rec["rank"],
                "method_rank": rec["method_rank"],
                "candidate_id": cid,
                "method": rec["method"],
                "run_id": rec["run_id"] or "",
                "params_json": json.dumps(rec["params"], ensure_ascii=False, sort_keys=True),
                "checkpoint_path": rec["checkpoint_path"] or "",
                "checkpoint_sha256": rec["checkpoint_sha256"] or "",
                "n_pixel": rec["n_pixel"],
                "n_read": rec["n_read"],
                "n_pair": rec["n_pair"],
                "n_harm": rec["n_harm"],
                "psnr_mean": _format_csv_cell(rec["psnr_mean"]),
                "psnr_inf_count": rec["psnr_inf_count"],
                "ssim_mean": _format_csv_cell(rec["ssim_mean"]),
                "acc_target_pct": _format_csv_cell(rec["acc_target_pct"]),
                "pair_acc_pct": _format_csv_cell(rec["pair_acc_pct"]),
                "harm_rate_pct": _format_csv_cell(rec["harm_rate_pct"]),
                "harm_num": rec["harm_num"],
                "harm_den": rec["harm_den"],
            }
        )

    ranking_mode = "full_val40_protocol" if has_blind else "pixel_only_screening_not_final"
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "val_selection_table.csv", VAL_SELECTION_TABLE_COLUMNS, table_rows)
    _write_json(
        out_dir / "val_selection_report.json",
        {
            "eval_id": eval_id,
            "split": ds_index["split"],
            "protocol_version": PROTOCOL_VERSION,
            "ranking_mode": ranking_mode,
            "group_by_method": bool(group_by_method),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_root": str(ds_root),
            "is_subset": is_subset,
            "selected_pair_count": len(selected_pair_ids),
            "selected_sample_count": len(selected_sample_ids),
            "selection_priority_rule": [
                "1. acc_target_pct (desc)",
                "2. psnr_mean on V (desc)",
                "3. pair_acc_pct (desc)",
                "4. harm_rate_pct (asc)",
                "5. ssim_mean (desc)",
                "6. candidate_id (asc)",
            ],
            "common_support": common_support,
            "blind_reading_stats": blind_stats,
            "u_reuse_reading_protocol": u_reuse_reading_protocol,
            "environment": _collect_environment_info(),
            "ranked_overall": overall_enriched,
            "ranked_by_method": ranked_by_method,
            "winners_by_method": winners_by_method,
        },
    )

    return {
        "eval_id": eval_id,
        "ranking_mode": ranking_mode,
        "table_csv": str(out_dir / "val_selection_table.csv"),
        "report_json": str(out_dir / "val_selection_report.json"),
        "common_support": common_support,
        "ranked_overall": overall_enriched,
        "ranked_by_method": ranked_by_method,
        "winners_by_method": winners_by_method,
    }


def _make_dummy_model_preds(
    ds_index: dict[str, Any],
    pair_ids: list[str],
    out_root: Path,
    specs: list[tuple[str, str, float]],
) -> list[dict[str, Any]]:
    """Tạo dữ liệu giả lập nhiều checkpoint (T05) đạt chuẩn io_contract phục vụ --self-test."""
    cands: list[dict[str, Any]] = []
    dummy_sha = "a" * 64
    for cid, method, blend_clean in specs:
        pdir = out_root / cid / "predictions" / method
        pdir.mkdir(parents=True, exist_ok=True)
        recs = []
        for pid in pair_ids:
            for var_name in ("v0", "v1"):
                sid = make_sample_id(pid, var_name)
                sample = ds_index["samples_by_id"][sid]
                tensors = load_sample_tensors(sample, load_clean=True, load_mask=False)
                out_img = np.clip((1.0 - blend_clean) * tensors["camera"] + blend_clean * tensors["clean"], 0.0, 1.0).astype(
                    np.float32
                )
                png_name = f"{sid}.png"
                sha = save_prediction_png(out_img, pdir / png_name)
                recs.append(
                    build_prediction_record(
                        eval_id=f"selftest_{cid}",
                        dataset_sample=sample,
                        method=method,
                        pred_path=png_name,
                        pred_sha256=sha,
                        inference_ms=12.5,
                        run_id=cid,
                        checkpoint_path=f"runs/train/{cid}/ckpt.pth",
                        checkpoint_sha256=dummy_sha,
                    )
                )
        (pdir / PREDICTION_MANIFEST_FILENAME).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
            encoding="utf-8",
        )
        cands.append(
            {
                "candidate_id": cid,
                "method": method,
                "run_id": cid,
                "params": {"blend_clean": blend_clean},
                "pred_dir": str(pdir),
                "pred_eval_id": f"selftest_{cid}",
                "checkpoint_path": f"runs/train/{cid}/ckpt.pth",
                "checkpoint_sha256": dummy_sha,
            }
        )
    return cands


def run_self_test() -> None:
    """Chạy kiểm thử tự động cho quét lưới D04, chấm mù nhiều ứng viên, Common Support và xếp checkpoint T05."""
    with tempfile.TemporaryDirectory(prefix="val_selection_test_") as tmp:
        tmp_path = Path(tmp)
        ds_root = tmp_path / "Val40_synth"
        meta = _make_synthetic_dataset_for_self_test(ds_root)
        pilot_pairs = meta["pilot_pairs"]  # VAL-001, VAL-002 (pixel_elig=False on v0), VAL-003 (reading_elig=False on v0)

        # 1. Kiểm tra run_baseline_sweep trên tập con + sinh hình đối chứng
        sweep_cfg = {
            "eval_id": "synth_sweep",
            "dataset_root": str(ds_root),
            "output_root": str(tmp_path / "runs_val"),
            "warmup": 1,
            "subset_pairs": pilot_pairs,
            "candidates": [
                {"candidate_id": "U_identity", "method": "U", "params": {}},
                {"candidate_id": "G_k3_s0.7", "method": "G", "params": {"ksize": 3, "sigma": 0.7}},
                {"candidate_id": "G_k5_s1.5", "method": "G", "params": {"ksize": 5, "sigma": 1.5}},
                {"candidate_id": "Med_k3", "method": "Med", "params": {"ksize": 3}},
                {"candidate_id": "Med_k5", "method": "Med", "params": {"ksize": 5}},
            ],
            "tradeoff_figure_pairs": ["VAL-001"],
            "tradeoff_figure_candidates": ["U_identity", "G_k3_s0.7", "Med_k3"],
        }
        sweep_cfg_path = tmp_path / "sweep_cfg.json"
        _write_json(sweep_cfg_path, sweep_cfg)
        sweep_res = run_baseline_sweep(sweep_cfg_path)
        assert Path(sweep_res["summary_csv"]).is_file()
        assert len(sweep_res["candidate_records"]) == 5
        assert len(sweep_res["rendered_figures"]) == 1 and Path(sweep_res["rendered_figures"][0]).is_file()
        print("PASS kiểm thử run_baseline_sweep (5 ứng viên, audit, PNG round-trip, hình 3x)")

        # 2. Kiểm tra xuất phiếu chấm mù chung cho nhiều ứng viên + kiểm chống rò rỉ + tái lập theo seed
        ds_index = load_manifest(ds_root, check_exists=True, load_native_meta=True)
        shortlist_cands = [
            {
                "candidate_id": r["candidate_id"],
                "method": r["method"],
                "run_id": r["run_id"],
                "params": r["params"],
                "pred_dir": r["pred_dir"],
                "pred_eval_id": r["pred_eval_id"],
            }
            for r in sweep_res["candidate_records"]
            if r["candidate_id"] in ("U_identity", "G_k3_s0.7", "G_k5_s1.5", "Med_k3")
        ]
        b1 = export_candidate_blind_pack(
            ds_index=ds_index,
            candidates=shortlist_cands,
            output_dir=tmp_path / "blind_1",
            eval_id="synth_blind",
            dataset_root=ds_root,
            subset_pair_ids=pilot_pairs,
            seed=42,
        )
        b2 = export_candidate_blind_pack(
            ds_index=ds_index,
            candidates=shortlist_cands,
            output_dir=tmp_path / "blind_2",
            eval_id="synth_blind",
            dataset_root=ds_root,
            subset_pair_ids=pilot_pairs,
            seed=42,
        )
        assert b1["total_items"] == 20  # 5 mẫu reading_eligible x 4 ứng viên
        assert Path(b1["key_path"]).read_text(encoding="utf-8") == Path(b2["key_path"]).read_text(encoding="utf-8")
        b1_key_check = json.loads(Path(b1["key_path"]).read_text(encoding="utf-8"))
        assert all("pred_sha256" in v and len(v["pred_sha256"]) == 64 for v in b1_key_check.values())
        _, b1_sheet_check = _read_csv_with_header(Path(b1["sheet_path"]))
        b1_pids = [b1_key_check[r["blind_id"]]["pair_id"] for r in b1_sheet_check]
        assert all(b1_pids[i] != b1_pids[i + 1] for i in range(len(b1_pids) - 1))
        print("PASS kiểm thử export_candidate_blind_pack (tái lập theo seed, tách liền kề, pred_sha256, chống rò rỉ)")

        # 3. Kiểm tra chế độ --single-reader trên Val40 & chặn single-reader trên Test
        b1_dir = Path(tmp_path / "blind_1")
        key_map = json.loads((b1_dir / "candidate_blind_key.json").read_text(encoding="utf-8"))
        _, sheet_rows = _read_csv_with_header(b1_dir / "blind_reading_sheet.csv")
        for row in sheet_rows:
            meta_row = key_map[row["blind_id"]]
            cid, sid = meta_row["candidate_id"], meta_row["sample_id"]
            gt = meta_row["gt_target"]
            if cid == "U_identity" and sid == "VAL-002_v1":
                row["reader_1_text"] = "<"  # U sai trên VAL-002_v1
            elif cid == "G_k5_s1.5" and sid == "VAL-001_v1":
                row["reader_1_text"] = "canh"  # mất dấu hỏi -> Harm!
            else:
                row["reader_1_text"] = gt
            row["reader_2_text"] = ""  # chế độ 1 người đọc tự kiểm
        _write_csv(b1_dir / "blind_reading_sheet.csv", BLIND_READING_SHEET_COLUMNS, sheet_rows)

        rank_single = rank_val40_candidates(
            dataset_root=ds_root,
            candidates=shortlist_cands,
            output_dir=tmp_path / "rank_single",
            eval_id="synth_rank_single",
            blind_dir=b1_dir,
            single_reader=True,
            subset_pair_ids=pilot_pairs,
            group_by_method=True,
        )
        assert rank_single["ranking_mode"] == "full_val40_protocol"
        assert rank_single["winners_by_method"]["G"]["candidate_id"] == "G_k3_s0.7"
        assert rank_single["winners_by_method"]["G"]["acc_target_pct"] == 100.0
        assert rank_single["winners_by_method"]["G"]["harm_rate_pct"] == 0.0

        # Xác nhận chặn --single-reader nếu split == 'test'
        ds_fake_test = dict(ds_index)
        ds_fake_test["split"] = "test"
        try:
            load_and_resolve_candidate_blind_reading(b1_dir, ds_fake_test, single_reader=True)
        except ValueError as exc:
            assert "Val40" in str(exc) or "test" in str(exc)
        else:
            raise AssertionError("single_reader không bị chặn trên split='test'")
        print("PASS kiểm thử --single-reader trên Val40 & chặn rò rỉ trên Test")

        # 4. Kiểm tra chặt 2 người đọc + phân xử + Common Support + xếp checkpoint T05 (--group-by-method + reuse U)
        t05_cands = _make_dummy_model_preds(
            ds_index,
            pilot_pairs,
            tmp_path / "t05_preds",
            specs=[
                ("B_step1600", "B", 0.4),
                ("B_step3200", "B", 0.8),  # Cùng Acc với B_step1600 nhưng PSNR cao hơn -> phải thắng!
                ("C_step1600", "C", 0.5),  # Acc cao hơn C_step3200 dù PSNR thấp hơn -> phải thắng!
                ("C_step3200", "C", 0.9),
            ],
        )
        t05_all_cands = [shortlist_cands[0]] + t05_cands  # U_identity + 4 checkpoint
        t05_blind_dir = tmp_path / "t05_blind"
        t05_exp = export_candidate_blind_pack(
            ds_index=ds_index,
            candidates=t05_all_cands,
            output_dir=t05_blind_dir,
            eval_id="t05_synth",
            dataset_root=ds_root,
            subset_pair_ids=pilot_pairs,
            seed=42,
            reuse_u_blind_dir=b1_dir,
        )
        assert t05_exp["total_items"] == 20  # 4 checkpoint x 5 mẫu (U được tái sử dụng từ b1_dir)

        t05_key = json.loads((t05_blind_dir / "candidate_blind_key.json").read_text(encoding="utf-8"))
        _, t05_rows = _read_csv_with_header(t05_blind_dir / "blind_reading_sheet.csv")
        disagree_bid = None
        disagree_meta = None
        for row in t05_rows:
            meta_row = t05_key[row["blind_id"]]
            cid, sid, gt = meta_row["candidate_id"], meta_row["sample_id"], meta_row["gt_target"]
            if cid == "C_step3200" and sid == "VAL-001_v1":
                row["reader_1_text"], row["reader_2_text"] = "canh", "cảnh"
                disagree_bid, disagree_meta = row["blind_id"], meta_row
            else:
                row["reader_1_text"], row["reader_2_text"] = gt, gt
        _write_csv(t05_blind_dir / "blind_reading_sheet.csv", BLIND_READING_SHEET_COLUMNS, t05_rows)

        # Chưa phân xử -> phải báo lỗi và sinh adjudication_pending.csv
        try:
            rank_val40_candidates(
                dataset_root=ds_root,
                candidates=t05_all_cands,
                output_dir=tmp_path / "t05_rank_fail",
                eval_id="t05_rank",
                blind_dir=t05_blind_dir,
                reuse_u_blind_dir=b1_dir,
                subset_pair_ids=pilot_pairs,
                group_by_method=True,
            )
        except ValueError as exc:
            assert "bất đồng" in str(exc) and (t05_blind_dir / "adjudication_pending.csv").is_file()
        else:
            raise AssertionError("Bất đồng chưa phân xử nhưng không dừng")

        # Ghi phân xử chọn "canh" -> C_step3200 chỉ đạt 80% Acc, thua C_step1600 (100% Acc)
        _write_csv(
            t05_blind_dir / "adjudication_log.csv",
            CANDIDATE_ADJUDICATION_COLUMNS,
            [
                {
                    "blind_id": disagree_bid,
                    "sample_id": disagree_meta["sample_id"],
                    "candidate_id": disagree_meta["candidate_id"],
                    "method": disagree_meta["method"],
                    "reader_1_text": "canh",
                    "reader_2_text": "cảnh",
                    "final_text": "canh",
                    "adjudicator": "Sơn",
                    "reason": "Mất dấu hỏi",
                }
            ],
        )
        t05_ranked = rank_val40_candidates(
            dataset_root=ds_root,
            candidates=t05_all_cands,
            output_dir=tmp_path / "t05_rank_ok",
            eval_id="t05_rank",
            blind_dir=t05_blind_dir,
            reuse_u_blind_dir=b1_dir,
            subset_pair_ids=pilot_pairs,
            group_by_method=True,
        )
        assert t05_ranked["winners_by_method"]["B"]["candidate_id"] == "B_step3200"
        assert "psnr_mean" in t05_ranked["winners_by_method"]["B"]["tie_breaker_vs_next"]
        assert t05_ranked["winners_by_method"]["C"]["candidate_id"] == "C_step1600"
        assert t05_ranked["winners_by_method"]["C"]["tie_breaker_vs_next"] == "acc_target_pct"
        t05_report = json.loads(Path(t05_ranked["report_json"]).read_text(encoding="utf-8"))
        assert t05_report["u_reuse_reading_protocol"] == "single_reader_val_self_check"
        assert t05_report["blind_reading_stats"]["pred_sha256_verified_count"] == 20

        # Kiểm tra chặn lệch pred_sha256 (cả trực tiếp và qua reuse_u_blind_dir)
        tampered_dir = tmp_path / "t05_tampered_sha"
        tampered_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(tampered_dir / "blind_reading_sheet.csv", BLIND_READING_SHEET_COLUMNS, t05_rows)
        tampered_key = {k: dict(v) for k, v in t05_key.items()}
        first_tk = next(iter(tampered_key))
        tampered_key[first_tk]["pred_sha256"] = "0" * 64
        _write_json(tampered_dir / "candidate_blind_key.json", tampered_key)
        try:
            rank_val40_candidates(
                dataset_root=ds_root,
                candidates=t05_all_cands,
                output_dir=tmp_path / "t05_rank_bad_sha",
                eval_id="t05_rank_bad_sha",
                blind_dir=tampered_dir,
                reuse_u_blind_dir=b1_dir,
                subset_pair_ids=pilot_pairs,
                group_by_method=True,
            )
        except ValueError as exc:
            assert "pred_sha256" in str(exc)
        else:
            raise AssertionError("Lệch pred_sha256 trong candidate_blind_key nhưng không bị chặn")

        tampered_u_dir = tmp_path / "u_tampered_sha"
        tampered_u_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(tampered_u_dir / "blind_reading_sheet.csv", BLIND_READING_SHEET_COLUMNS, sheet_rows)
        tampered_u_key = {k: dict(v) for k, v in key_map.items()}
        for k, v in tampered_u_key.items():
            if v["method"] == "U":
                v["pred_sha256"] = "0" * 64
                break
        _write_json(tampered_u_dir / "candidate_blind_key.json", tampered_u_key)
        try:
            rank_val40_candidates(
                dataset_root=ds_root,
                candidates=t05_all_cands,
                output_dir=tmp_path / "t05_rank_bad_u_sha",
                eval_id="t05_rank_bad_u_sha",
                blind_dir=t05_blind_dir,
                adjudication_log=t05_blind_dir / "adjudication_log.csv",
                reuse_u_blind_dir=tampered_u_dir,
                subset_pair_ids=pilot_pairs,
                group_by_method=True,
            )
        except ValueError as exc:
            assert "pred_sha256" in str(exc)
        else:
            raise AssertionError("Lệch pred_sha256 khi reuse U nhưng không bị chặn")

        # Kiểm tra chặn lệch Common Support nếu 1 ứng viên thiếu 1 mẫu trong phiếu chấm
        bad_rows = [r for r in t05_rows if r["blind_id"] != disagree_bid]
        bad_key = {k: v for k, v in t05_key.items() if k != disagree_bid}
        bad_dir = tmp_path / "t05_bad_cs"
        bad_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(bad_dir / "blind_reading_sheet.csv", BLIND_READING_SHEET_COLUMNS, bad_rows)
        _write_json(bad_dir / "candidate_blind_key.json", bad_key)
        try:
            rank_val40_candidates(
                dataset_root=ds_root,
                candidates=t05_all_cands,
                output_dir=tmp_path / "t05_rank_bad_cs",
                eval_id="t05_rank_bad",
                blind_dir=bad_dir,
                reuse_u_blind_dir=b1_dir,
                subset_pair_ids=pilot_pairs,
                group_by_method=True,
            )
        except ValueError as exc:
            assert "Common Support" in str(exc)
        else:
            raise AssertionError("Lệch Common Support nhưng không bị chặn")
        print("PASS kiểm thử xếp checkpoint T05 (reuse U, phân xử bất đồng, tie-breaker Acc->PSNR, chặn Common Support)")


def main() -> None:
    """CLI cho lựa chọn tham số lọc D04 và xếp hạng checkpoint T05 trên Val40."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm thử tự động đầu-cuối cho val_selection")
    subparsers = parser.add_subparsers(dest="command")

    p_sweep = subparsers.add_parser("sweep-baselines", help="Quét lưới tham số U/G/Med trên Val40")
    p_sweep.add_argument("--config", type=Path, required=True, help="File JSON cấu hình quét lưới")

    p_exp = subparsers.add_parser("export-candidate-blind", help="Xuất gói chấm mù chung cho nhiều ứng viên")
    p_exp.add_argument("--config", type=Path, required=True, help="File JSON danh sách ứng viên")
    p_exp.add_argument("--reuse-u-blind-dir", type=Path, default=None, help="Thư mục blind của U đã chấm trước (cho T05)")
    p_exp.add_argument("--no-roi-guide", action="store_true", help="Tắt khung định vị ngoài vùng R trên crop chấm đọc")
    p_exp.add_argument("--guide-pad-px", type=int, default=None, help="Khoảng đệm ngoài vùng R của khung định vị (mặc định: 6)")

    p_rank = subparsers.add_parser("rank-candidates", help="Chấm và xếp hạng ứng viên trên Val40 theo EVAL_PROTOCOL_V1")
    p_rank.add_argument("--config", type=Path, required=True, help="File JSON danh sách ứng viên")
    p_rank.add_argument("--blind-dir", type=Path, default=None, help="Thư mục chứa blind_reading_sheet.csv đã điền")
    p_rank.add_argument("--adjudication-log", type=Path, default=None, help="Đường dẫn adjudication_log.csv (nếu tách riêng)")
    p_rank.add_argument("--single-reader", action="store_true", help="Cho phép 1 người đọc tự kiểm (chỉ trên Val40)")
    p_rank.add_argument("--group-by-method", action="store_true", help="In thêm bảng xếp hạng & winner theo từng method")
    p_rank.add_argument("--reuse-u-blind-dir", type=Path, default=None, help="Thư mục blind của U đã chấm trước (cho T05)")
    p_rank.add_argument("--output-dir", type=Path, default=None, help="Ghi đè thư mục lưu bảng/báo cáo xếp hạng")

    subparsers.add_parser("self-test", help="Chạy kiểm thử tự động đầu-cuối cho val_selection")

    args = parser.parse_args()
    if args.self_test or args.command == "self-test":
        run_self_test()
        return

    if args.command == "sweep-baselines":
        res = run_baseline_sweep(args.config)
        print(f"PASS sweep-baselines: eval_id={res['eval_id']} | figures={len(res['rendered_figures'])} -> {res['summary_csv']}")
        for rec in res["candidate_records"]:
            psnr_s = f"{rec['psnr_mean']:.4f}" if rec["psnr_mean"] is not None else "N/A"
            ssim_s = f"{rec['ssim_mean']:.4f}" if rec["ssim_mean"] is not None else "N/A"
            dp = f"{rec['delta_psnr_vs_u']:+.4f}" if rec["delta_psnr_vs_u"] is not None else "N/A"
            print(
                f"  {rec['candidate_id']:12s} ({rec['method']:3s}) | n={rec['n_pixel']} | "
                f"PSNR={psnr_s} dB ({dp}) | SSIM={ssim_s} | filter={rec['median_filter_ms']:.2f} ms"
            )
        return

    if args.command == "export-candidate-blind":
        cfg = _load_json_config(args.config)
        ds_root = Path(cfg["dataset_root"]).resolve()
        ds_index = load_manifest(ds_root, check_exists=True, load_native_meta=True)
        blind_cfg = cfg.get("blind_eval") or {}
        box_wh = tuple(int(v) for v in blind_cfg.get("box_wh", DEFAULT_CONTEXT_BOX_WH))
        zoom_scale = int(blind_cfg.get("zoom_scale", DEFAULT_ZOOM_SCALE))
        seed = int(blind_cfg.get("seed", DEFAULT_BLIND_SEED))
        draw_roi_guide = False if args.no_roi_guide else bool(blind_cfg.get("draw_roi_guide", DEFAULT_DRAW_ROI_GUIDE))
        guide_pad_px = (
            args.guide_pad_px
            if args.guide_pad_px is not None
            else int(blind_cfg.get("guide_pad_px", DEFAULT_ROI_GUIDE_PAD_PX))
        )
        res = export_candidate_blind_pack(
            ds_index=ds_index,
            candidates=cfg["candidates"],
            output_dir=cfg["output_dir"],
            eval_id=cfg["eval_id"],
            dataset_root=ds_root,
            subset_pair_ids=cfg.get("subset_pairs"),
            subset_sample_ids=cfg.get("subset_samples"),
            seed=seed,
            box_wh=(box_wh[0], box_wh[1]),
            zoom_scale=zoom_scale,
            reading_protocol=cfg.get("reading_protocol", "two_readers_with_adjudication"),
            reuse_u_blind_dir=args.reuse_u_blind_dir or cfg.get("reuse_u_blind_dir"),
            draw_roi_guide=draw_roi_guide,
            guide_pad_px=guide_pad_px,
        )
        print(
            f"PASS export-candidate-blind: eval_id={res['eval_id']} | items={res['total_items']} | "
            f"candidates={res['exported_candidates']} -> {res['sheet_path']}"
        )
        return

    if args.command == "rank-candidates":
        cfg = _load_json_config(args.config)
        out_dir = args.output_dir or Path(cfg.get("rank_output_dir") or cfg["output_dir"])
        res = rank_val40_candidates(
            dataset_root=cfg["dataset_root"],
            candidates=cfg["candidates"],
            output_dir=out_dir,
            eval_id=cfg["eval_id"],
            blind_dir=args.blind_dir or cfg.get("blind_dir"),
            adjudication_log=args.adjudication_log or cfg.get("adjudication_log"),
            single_reader=args.single_reader,
            reuse_u_blind_dir=args.reuse_u_blind_dir or cfg.get("reuse_u_blind_dir"),
            u_candidate_id=cfg.get("u_candidate_id"),
            subset_pair_ids=cfg.get("subset_pairs"),
            subset_sample_ids=cfg.get("subset_samples"),
            group_by_method=args.group_by_method,
        )
        print(
            f"PASS rank-candidates: eval_id={res['eval_id']} | mode={res['ranking_mode']} -> {res['table_csv']}"
        )
        for r in res["ranked_overall"]:
            acc_s = f"{r['acc_target_pct']:.2f}%" if r["acc_target_pct"] is not None else "N/A"
            psnr_s = f"{r['psnr_mean']:.4f}" if r["psnr_mean"] is not None else "N/A"
            harm_s = f"{r['harm_rate_pct']:.2f}%" if isinstance(r["harm_rate_pct"], (int, float)) else str(r["harm_rate_pct"])
            print(
                f"  #{r['rank']} ({r['method']}#{r['method_rank']}) {r['candidate_id']:14s} | "
                f"Acc={acc_s} | PSNR={psnr_s} | Pair={r['pair_acc_pct']} | Harm={harm_s}"
            )
        if args.group_by_method:
            print("Winners by method:")
            for m, w in res["winners_by_method"].items():
                print(f"  {m:3s} -> {w['candidate_id']} (sep={w['tie_breaker_vs_next']})")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
