"""Bộ điều phối đánh giá chuẩn EVAL_PROTOCOL_V1: kiểm định dữ liệu, chấm pixel/mù, trực quan hóa và xuất log."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .blind_eval import (
    DEFAULT_BLIND_SEED,
    DEFAULT_CONTEXT_BOX_WH,
    DEFAULT_DRAW_ROI_GUIDE,
    DEFAULT_ROI_GUIDE_PAD_PX,
    DEFAULT_ZOOM_SCALE,
    export_blind_moire_pack,
    export_blind_reading_pack,
    load_and_resolve_blind_reading,
    run_self_test as blind_eval_self_test,
    summarize_blind_moire,
)
from .dataset_adapter import audit_dataset_integrity, load_manifest, load_sample_tensors
from .io_contract import (
    BOOTSTRAP_CONFIG,
    CANVAS_SIZE,
    LOCKED_CROP_SIZE,
    PER_PAIR_METRICS_COLUMNS,
    PER_SAMPLE_METRICS_COLUMNS,
    PREDICTION_MANIFEST_FILENAME,
    PROTOCOL_VERSION,
    SSIM_PARAMS,
    SUMMARY_TABLE_COLUMNS,
    UNREADABLE_LABEL,
    VALID_METHODS,
    build_prediction_record,
    checked_relative_path,
    load_prediction_png_float,
    make_sample_id,
    save_prediction_png,
    validate_metrics_dir,
    validate_predictions_dir,
)
from .metrics import (
    RQ3_EXTENDED_SUBGROUP_FIELDS,
    _parse_optional_binary,
    aggregate_common_support_metrics,
    aggregate_method_metrics,
    attach_u_transitions,
    build_per_pair_rows,
    build_summary_table_rows,
    classify_bg_theme,
    classify_footprint_min_bin,
    compute_common_support,
    compute_pair_common_support,
    compute_paired_bootstrap_ci,
    compute_pixel_metrics,
    compute_subgroup_summary,
    rank_methods_val40,
    run_self_test as metrics_self_test,
)
from .visualize import render_pair_comparison_figure, run_self_test as visualize_self_test


def _collect_environment_info() -> dict[str, Any]:
    """Ghi nhận phiên bản Python, thư viện xử lý ảnh và thông số giao thức cố định."""
    packages: dict[str, str | None] = {}
    for pkg in ("numpy", "PIL", "cv2", "skimage", "scipy", "pandas", "matplotlib", "torch"):
        try:
            mod = importlib.import_module(pkg)
            packages[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            packages[pkg] = None
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "protocol_version": PROTOCOL_VERSION,
        "ssim_params": dict(SSIM_PARAMS),
        "bootstrap_config": dict(BOOTSTRAP_CONFIG),
        "packages": packages,
    }


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Ghi bảng CSV chuẩn UTF-8 BOM theo đúng thứ tự cột hợp đồng."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _format_metric_cell(value: float | None) -> Any:
    """Định dạng số đo pixel cho CSV (giữ chuỗi 'inf' khi PSNR vô hạn, rỗng khi None)."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return value


def _resolve_target_subset(
    ds_index: dict[str, Any],
    subset_pair_ids: Iterable[str] | None = None,
    subset_sample_ids: Iterable[str] | None = None,
) -> tuple[list[str], list[str], bool]:
    """Chốt danh sách cặp pair_id và sample_id cần chấm, đảm bảo đủ liên kết v0/v1."""
    if subset_pair_ids is not None and subset_sample_ids is not None:
        raise ValueError("Chỉ được truyền một trong hai: subset_pair_ids hoặc subset_sample_ids")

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
                raise ValueError(
                    f"subset_sample_ids thiếu biến thể để ghép cặp {pid}: "
                    f"cần đủ cả {v0_id} và {v1_id}"
                )
        return pair_ids, sample_ids, True

    pair_ids = sorted(pairs_by_id.keys())
    sample_ids = []
    for pid in pair_ids:
        variants = pairs_by_id[pid]["variants"]
        sample_ids.append(variants["v0"]["sample_id"])
        sample_ids.append(variants["v1"]["sample_id"])
    return pair_ids, sample_ids, False


def _discover_method_dirs(
    predictions_root: Path | str,
    methods: Iterable[str] | None = None,
) -> dict[str, Path]:
    """Tìm và kiểm tra thư mục dự đoán theo từng phương pháp dưới predictions_root."""
    p_root = Path(predictions_root).resolve()
    if not p_root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục predictions_root: {p_root}")

    if methods is not None:
        selected = list(dict.fromkeys(str(m) for m in methods))
        if not selected:
            raise ValueError("Danh sách methods không được rỗng")
        out: dict[str, Path] = {}
        for m in selected:
            if m not in VALID_METHODS:
                raise ValueError(f"Phương pháp không hợp lệ {m!r}; chỉ hỗ trợ {VALID_METHODS}")
            mdir = p_root / m
            if not mdir.is_dir():
                raise FileNotFoundError(f"Không tìm thấy thư mục dự đoán của phương pháp {m}: {mdir}")
            out[m] = mdir
        return out

    discovered: dict[str, Path] = {}
    for m in VALID_METHODS:
        mdir = p_root / m
        if mdir.is_dir() and (mdir / PREDICTION_MANIFEST_FILENAME).is_file():
            discovered[m] = mdir
    if not discovered:
        raise FileNotFoundError(
            f"Không tìm thấy thư mục phương pháp hợp lệ nào chứa {PREDICTION_MANIFEST_FILENAME} trong {p_root}"
        )
    return discovered


def _validate_method_predictions(
    pred_dir: Path,
    dataset_root: Path,
    method: str,
    expected_eval_id: str | None,
    selected_sample_ids: list[str],
    total_dataset_samples: int,
) -> dict[str, Any]:
    """Hậu kiểm predictions/<method>/ bằng io_contract và trả về ánh xạ sample_id -> pred_path."""
    manifest_path = pred_dir / PREDICTION_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Thiếu {PREDICTION_MANIFEST_FILENAME} tại {pred_dir}")

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    subset_arg = None if len(rows) == total_dataset_samples else selected_sample_ids

    val_res = validate_predictions_dir(
        pred_dir=pred_dir,
        dataset_root=dataset_root,
        expected_method=method,
        expected_eval_id=expected_eval_id,
        subset_sample_ids=subset_arg,
        check_image_content=True,
    )

    pred_path_by_sid = {str(r["sample_id"]): str(r["pred_path"]) for r in rows}
    pred_sha256_by_sid = {str(r["sample_id"]): str(r["pred_sha256"]) for r in rows}
    run_ids = sorted({str(r["run_id"]) for r in rows if r.get("run_id")})
    ckpt_shas = sorted({str(r["checkpoint_sha256"]) for r in rows if r.get("checkpoint_sha256")})

    return {
        "validation": val_res,
        "pred_path_by_sid": pred_path_by_sid,
        "pred_sha256_by_sid": pred_sha256_by_sid,
        "manifest_eval_id": val_res["eval_id"],
        "manifest_sample_count": len(rows),
        "validated_full_split": subset_arg is None,
        "run_ids": run_ids,
        "checkpoint_sha256s": ckpt_shas,
    }


def _compute_rq1_c_minus_b(
    per_sample_rows: list[dict[str, Any]],
    per_pair_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tính chênh lệch C - B và Paired Bootstrap 95% CI theo source_family_id khi có đủ chấm đọc B & C."""
    present_methods = {str(r["method"]) for r in per_sample_rows}
    if "B" not in present_methods or "C" not in present_methods:
        return {"available": False, "reason": "Chưa có đủ cả hai phương pháp B và C"}

    cs_read = compute_common_support(per_sample_rows, methods=("B", "C"), criterion="reading")
    if cs_read["common_count"] == 0:
        return {"available": False, "reason": "Chưa có dữ liệu chấm đọc chung cho B và C"}

    common_sids = set(cs_read["common_sample_ids"])
    acc_fam: dict[str, dict[str, list[float]]] = {"B": {}, "C": {}}
    for row in per_sample_rows:
        m = str(row["method"])
        if m not in ("B", "C") or str(row["sample_id"]) not in common_sids:
            continue
        fid = str(row["source_family_id"])
        bucket = acc_fam[m].setdefault(fid, [0.0, 0.0])
        bucket[0] += float(row["is_correct"])
        bucket[1] += 1.0

    acc_b = {fid: (vals[0], vals[1]) for fid, vals in acc_fam["B"].items()}
    acc_c = {fid: (vals[0], vals[1]) for fid, vals in acc_fam["C"].items()}
    acc_ci = compute_paired_bootstrap_ci(
        acc_c,
        acc_b,
        resamples=BOOTSTRAP_CONFIG["resamples"],
        seed=BOOTSTRAP_CONFIG["seed"],
        ci=BOOTSTRAP_CONFIG["ci"],
        scale=100.0,
    )

    pair_by_method_pid: dict[tuple[str, str], dict[str, Any]] = {}
    for pr in per_pair_rows:
        m = str(pr["method"])
        if m in ("B", "C") and bool(pr["pair_reading_eligible"]) and _parse_optional_binary(pr.get("pair_correct")) in (0, 1):
            pair_by_method_pid[(m, str(pr["pair_id"]))] = pr

    common_pids = sorted(
        {pid for (m, pid) in pair_by_method_pid if m == "B"}
        & {pid for (m, pid) in pair_by_method_pid if m == "C"}
    )
    pair_ci: dict[str, Any] | None = None
    if common_pids:
        pair_fam: dict[str, dict[str, list[float]]] = {"B": {}, "C": {}}
        for pid in common_pids:
            for m in ("B", "C"):
                pr = pair_by_method_pid[(m, pid)]
                fid = str(pr["source_family_id"])
                bucket = pair_fam[m].setdefault(fid, [0.0, 0.0])
                bucket[0] += float(pr["pair_correct"])
                bucket[1] += 1.0
        pair_b = {fid: (vals[0], vals[1]) for fid, vals in pair_fam["B"].items()}
        pair_c = {fid: (vals[0], vals[1]) for fid, vals in pair_fam["C"].items()}
        pair_ci = compute_paired_bootstrap_ci(
            pair_c,
            pair_b,
            resamples=BOOTSTRAP_CONFIG["resamples"],
            seed=BOOTSTRAP_CONFIG["seed"],
            ci=BOOTSTRAP_CONFIG["ci"],
            scale=100.0,
        )

    return {
        "available": True,
        "common_sample_count": cs_read["common_count"],
        "common_pair_count": len(common_pids),
        "acc_target_pp": acc_ci,
        "pair_acc_pp": pair_ci,
    }


def _build_rq2_summary(
    method_summaries: dict[str, dict[str, Any]],
    blind_moire_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Tổng hợp chỉ số phục vụ RQ2 (HarmRate, chuyển trạng thái 2x2, PSNR/SSIM và chấm vân)."""
    per_method = {}
    for method, s in method_summaries.items():
        per_method[method] = {
            "n_pixel": s["n_pixel"],
            "psnr_mean": s["psnr_mean"],
            "psnr_inf_count": s["psnr_inf_count"],
            "ssim_mean": s["ssim_mean"],
            "n_harm": s["n_harm"],
            "harm_num": s["harm_num"],
            "harm_den": s["harm_den"],
            "harm_rate_pct": s["harm_rate_pct"],
            "transitions": s["transitions"],
        }
    return {
        "per_method": per_method,
        "blind_moire_summary": blind_moire_summary,
    }


def load_eval_config(config_path: Path | str) -> dict[str, Any]:
    """Đọc cấu hình JSON cho bộ điều phối đánh giá evaluator."""
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Cấu hình {cfg_path} phải là JSON object")
    return cfg


def run_export_blind(
    dataset_root: Path | str,
    eval_id: str,
    output_root: Path | str,
    predictions_root: Path | str | None = None,
    predictions_eval_id: str | None = None,
    methods: Iterable[str] | None = None,
    subset_pair_ids: Iterable[str] | None = None,
    subset_sample_ids: Iterable[str] | None = None,
    seed: int = DEFAULT_BLIND_SEED,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    zoom_scale: int = DEFAULT_ZOOM_SCALE,
    moire_pairs: Iterable[tuple[str, str]] | None = None,
    draw_roi_guide: bool = DEFAULT_DRAW_ROI_GUIDE,
    guide_pad_px: int = DEFAULT_ROI_GUIDE_PAD_PX,
) -> dict[str, Any]:
    """Kiểm chuẩn dự đoán đầu vào và xuất gói phiếu chấm mù vào runs/eval/{val|test}/<eval_id>/metrics/."""
    ds_root = Path(dataset_root).resolve()
    ds_index = load_manifest(ds_root, check_exists=True, load_native_meta=True)

    selected_pair_ids, selected_sample_ids, _ = _resolve_target_subset(
        ds_index,
        subset_pair_ids=subset_pair_ids,
        subset_sample_ids=subset_sample_ids,
    )

    eval_dir = Path(output_root).resolve() / eval_id
    pred_root = Path(predictions_root).resolve() if predictions_root is not None else (eval_dir / "predictions")
    metrics_dir = eval_dir / "metrics"

    pred_dirs = _discover_method_dirs(pred_root, methods=methods)
    for method, pdir in pred_dirs.items():
        _validate_method_predictions(
            pred_dir=pdir,
            dataset_root=ds_root,
            method=method,
            expected_eval_id=predictions_eval_id,
            selected_sample_ids=selected_sample_ids,
            total_dataset_samples=ds_index["sample_count"],
        )

    reading_info = export_blind_reading_pack(
        ds_index=ds_index,
        pred_dirs_by_method=pred_dirs,
        metrics_dir=metrics_dir,
        eval_id=eval_id,
        subset_sample_ids=selected_sample_ids,
        seed=seed,
        box_wh=box_wh,
        scale=zoom_scale,
        draw_roi_guide=draw_roi_guide,
        guide_pad_px=guide_pad_px,
    )

    moire_info: dict[str, Any] | None = None
    if moire_pairs is not None:
        pair_list = list(moire_pairs)
        if pair_list:
            moire_info = export_blind_moire_pack(
                ds_index=ds_index,
                pred_dirs_by_method=pred_dirs,
                method_pairs=pair_list,
                metrics_dir=metrics_dir,
                eval_id=eval_id,
                subset_sample_ids=selected_sample_ids,
                seed=seed,
                box_wh=box_wh,
                scale=zoom_scale,
            )

    return {
        "eval_id": eval_id,
        "split": ds_index["split"],
        "selected_pair_ids": selected_pair_ids,
        "selected_sample_count": len(selected_sample_ids),
        "metrics_dir": str(metrics_dir),
        "blind_reading": reading_info,
        "blind_moire": moire_info,
    }


def run_evaluation(
    dataset_root: Path | str,
    eval_id: str,
    output_root: Path | str,
    predictions_root: Path | str | None = None,
    predictions_eval_id: str | None = None,
    methods: Iterable[str] | None = None,
    subset_pair_ids: Iterable[str] | None = None,
    subset_sample_ids: Iterable[str] | None = None,
    blind_dir: Path | str | None = None,
    adjudication_log: Path | str | None = None,
    single_reader: bool = False,
    strict_common_support: bool = False,
    require_complete_blind: bool = True,
    render_figures: bool = False,
    skip_audit: bool = False,
    allow_audit_errors: bool = False,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    zoom_scale: int = DEFAULT_ZOOM_SCALE,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline đánh giá (audit -> pixel metrics -> chấm mù -> bảng tổng hợp -> figures -> hậu kiểm)."""
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    ds_root = Path(dataset_root).resolve()
    ds_index = load_manifest(ds_root, check_exists=True, load_native_meta=True)
    if single_reader and ds_index.get("split") != "val":
        raise ValueError(
            "Chế độ --single-reader chỉ được phép dùng trên tập val (Val40); "
            "tập test bắt buộc 2 người đọc độc lập và người thứ 3 phân xử."
        )
    selected_pair_ids, selected_sample_ids, is_subset = _resolve_target_subset(
        ds_index,
        subset_pair_ids=subset_pair_ids,
        subset_sample_ids=subset_sample_ids,
    )

    eval_dir = Path(output_root).resolve() / eval_id
    pred_root = Path(predictions_root).resolve() if predictions_root is not None else (eval_dir / "predictions")
    metrics_dir = eval_dir / "metrics"
    figures_dir = eval_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Kiểm định tính toàn vẹn dữ liệu & mặt nạ V/R/M
    audit_report: dict[str, Any] | None = None
    if not skip_audit:
        audit_report = audit_dataset_integrity(
            ds_index,
            subset_pair_ids=selected_pair_ids,
            check_qc_csv=True,
        )
        if not audit_report["passed"] and not allow_audit_errors:
            preview = audit_report["errors"][:5]
            raise ValueError(
                f"Kiểm định dữ liệu thất bại ({len(audit_report['errors'])} lỗi): {preview}"
            )

    # 2. Tìm và hậu kiểm thư mục predictions/<method>/ bằng io_contract
    pred_dirs = _discover_method_dirs(pred_root, methods=methods)
    pred_validations: dict[str, dict[str, Any]] = {}
    for method, pdir in pred_dirs.items():
        pred_validations[method] = _validate_method_predictions(
            pred_dir=pdir,
            dataset_root=ds_root,
            method=method,
            expected_eval_id=predictions_eval_id,
            selected_sample_ids=selected_sample_ids,
            total_dataset_samples=ds_index["sample_count"],
        )

    # 3. Nạp kết quả chấm mù (nếu được cung cấp --blind-dir)
    blind_resolved: dict[tuple[str, str], dict[str, Any]] = {}
    blind_reading_stats: dict[str, Any] | None = None
    blind_moire_summary: dict[str, Any] | None = None
    if blind_dir is not None:
        b_dir = Path(blind_dir).resolve()
        expected_pred_sha: dict[tuple[str, str], str] = {}
        selected_sid_set = set(selected_sample_ids)
        for m, info in pred_validations.items():
            for sid, sha in info["pred_sha256_by_sid"].items():
                if sid in selected_sid_set:
                    expected_pred_sha[(m, sid)] = sha
        blind_pack = load_and_resolve_blind_reading(
            metrics_dir=b_dir,
            ds_index=ds_index,
            adjudication_path=adjudication_log,
            single_reader=single_reader,
            require_complete=require_complete_blind,
            expected_eval_id=eval_id,
            expected_pred_sha256_by_method_sample=expected_pred_sha,
        )
        blind_resolved = blind_pack["resolved_by_method_sample"]
        blind_reading_stats = blind_pack["stats"]

        moire_sheet = b_dir / "blind_moire_sheet.csv"
        moire_key = b_dir / "blind_moire_key.json"
        if moire_sheet.is_file() and moire_key.is_file():
            blind_moire_summary = summarize_blind_moire(b_dir, require_complete=False)

    # 4. Tính độ đo pixel trên vùng hợp lệ V (đọc lại từ PNG uint8) và ghép kết quả đọc
    samples_by_id = ds_index["samples_by_id"]
    sample_tensors_cache: dict[str, dict[str, np.ndarray]] = {}
    for sid in selected_sample_ids:
        sample_tensors_cache[sid] = load_sample_tensors(samples_by_id[sid], load_clean=True, load_mask=True)

    per_sample_raw: list[dict[str, Any]] = []
    skip_reasons_count: dict[str, int] = {}

    for method, pdir in pred_dirs.items():
        path_map = pred_validations[method]["pred_path_by_sid"]
        for sid in selected_sample_ids:
            sample = samples_by_id[sid]
            tensors = sample_tensors_cache[sid]
            pred_png = checked_relative_path(pdir, path_map[sid])
            pred_rgb = load_prediction_png_float(pred_png)

            px_res = compute_pixel_metrics(
                clean_rgb=tensors["clean"],
                pred_rgb=pred_rgb,
                valid_mask=tensors["V"],
                roi_xyxy_in_crop=sample["roi_xyxy_in_crop"],
                pixel_eligible=bool(sample["pixel_eligible"]),
            )
            if px_res["skip_reason"] is not None:
                reason = str(px_res["skip_reason"])
                skip_reasons_count[reason] = skip_reasons_count.get(reason, 0) + 1

            read_info = blind_resolved.get((method, sid)) if bool(sample["reading_eligible"]) else None
            marker_count = sample.get("marker_count")
            row = {
                "eval_id": eval_id,
                "split": sample["split"],
                "method": method,
                "sample_id": sid,
                "pair_id": sample["pair_id"],
                "source_family_id": sample["source_family_id"],
                "variant": sample["variant"],
                "group": sample["group"],
                "subtype": "" if sample.get("subtype") is None else sample["subtype"],
                "capture_batch": sample["capture_batch"],
                "marker_count": "" if marker_count is None else int(marker_count),
                "pixel_eligible": bool(sample["pixel_eligible"]),
                "reading_eligible": bool(sample["reading_eligible"]),
                "valid_px_count": int(px_res["valid_px_count"]),
                "mse": _format_metric_cell(px_res["mse"]),
                "psnr": _format_metric_cell(px_res["psnr"]),
                "ssim": _format_metric_cell(px_res["ssim"]),
                "gt_target": sample["target"],
                "pred_target_raw": read_info["pred_target_raw"] if read_info else "",
                "pred_target_norm": read_info["pred_target_norm"] if read_info else "",
                "is_correct": read_info["is_correct"] if read_info else "",
                "u_correct": "",
                "transition_from_u": "",
            }
            per_sample_raw.append({col: row[col] for col in PER_SAMPLE_METRICS_COLUMNS})

    # 5. Gắn chuyển trạng thái từ U, lập bảng cấp cặp, mẫu số chung và bảng tổng hợp
    per_sample_rows = attach_u_transitions(per_sample_raw)
    per_pair_rows = build_per_pair_rows(per_sample_rows)

    method_list = list(pred_dirs.keys())
    common_support = {
        "pixel": compute_common_support(per_sample_rows, methods=method_list, criterion="pixel"),
        "reading": compute_common_support(per_sample_rows, methods=method_list, criterion="reading"),
        "pair": compute_pair_common_support(per_pair_rows, methods=method_list),
        "harm": compute_common_support(per_sample_rows, methods=method_list, criterion="harm"),
    }
    if blind_dir is not None:
        common_support_all_equal = all(
            bool(common_support[k]["all_equal"]) for k in ("pixel", "reading", "pair", "harm")
        )
    else:
        common_support_all_equal = bool(common_support["pixel"]["all_equal"])

    if strict_common_support and not common_support_all_equal:
        mismatch_details = {
            k: common_support[k]["per_method_counts"]
            for k in (("pixel", "reading", "pair", "harm") if blind_dir is not None else ("pixel",))
            if not common_support[k]["all_equal"]
        }
        raise ValueError(
            f"Vi phạm Common Support giữa các phương pháp (--strict-common-support): {mismatch_details}"
        )

    method_summaries = aggregate_method_metrics(
        per_sample_rows=per_sample_rows,
        per_pair_rows=per_pair_rows,
        methods=method_list,
    )
    summary_table_rows = build_summary_table_rows(method_summaries)
    rq1_delta = _compute_rq1_c_minus_b(per_sample_rows, per_pair_rows)
    rq2_summary = _build_rq2_summary(method_summaries, blind_moire_summary)

    sample_meta_by_sid: dict[str, dict[str, Any]] = {}
    for sid in selected_sample_ids:
        s = samples_by_id[sid]
        sample_meta_by_sid[sid] = {
            "font": s.get("font") or "",
            "font_px": "" if s.get("font_px") is None else s.get("font_px"),
            "style_id": s.get("style_id") or "",
            "bg_theme": classify_bg_theme(s.get("style_id")),
            "footprint_min_bin": classify_footprint_min_bin(s.get("footprint_px")),
        }

    rq3_subgroups = compute_subgroup_summary(
        per_sample_rows,
        per_pair_rows=per_pair_rows,
        subgroup_fields=RQ3_EXTENDED_SUBGROUP_FIELDS,
        sample_meta_by_sid=sample_meta_by_sid,
    )
    val40_ranking = rank_methods_val40(method_summaries) if (ds_index["split"] == "val" and common_support_all_equal) else None

    cs_table_path = metrics_dir / "summary_table_common_support.csv"
    if not common_support_all_equal:
        common_support_methods = aggregate_common_support_metrics(
            per_sample_rows=per_sample_rows,
            per_pair_rows=per_pair_rows,
            methods=method_list,
        )
        _write_csv(cs_table_path, SUMMARY_TABLE_COLUMNS, build_summary_table_rows(common_support_methods))
        diff_criteria = [
            k
            for k in (("pixel", "reading", "pair", "harm") if blind_dir is not None else ("pixel",))
            if not common_support[k]["all_equal"]
        ]
        common_support_warning = (
            f"Các phương pháp chưa cùng mẫu số ở tiêu chí {diff_criteria}; "
            "val40_ranking bị khóa và đã xuất bảng tập giao chung tại summary_table_common_support.csv."
        )
    else:
        common_support_methods = None
        common_support_warning = None
        if cs_table_path.is_file():
            cs_table_path.unlink()

    # 6. Xuất toàn bộ file metrics chuẩn EVAL_PROTOCOL_V1
    _write_csv(metrics_dir / "per_sample_metrics.csv", PER_SAMPLE_METRICS_COLUMNS, per_sample_rows)
    _write_csv(metrics_dir / "per_pair_metrics.csv", PER_PAIR_METRICS_COLUMNS, per_pair_rows)
    _write_csv(metrics_dir / "summary_table.csv", SUMMARY_TABLE_COLUMNS, summary_table_rows)

    summary_metrics_payload = {
        "eval_id": eval_id,
        "split": ds_index["split"],
        "protocol_version": PROTOCOL_VERSION,
        "is_subset": is_subset,
        "selected_pair_count": len(selected_pair_ids),
        "selected_sample_count": len(selected_sample_ids),
        "methods": method_summaries,
        "common_support": common_support,
        "common_support_all_equal": common_support_all_equal,
        "common_support_warning": common_support_warning,
        "common_support_methods": common_support_methods,
        "rq1_delta_c_minus_b": rq1_delta,
        "rq2_summary": rq2_summary,
        "rq3_subgroups": rq3_subgroups,
        "val40_ranking": val40_ranking,
        "blind_reading_stats": blind_reading_stats,
        "blind_moire_summary": blind_moire_summary,
    }
    (metrics_dir / "summary_metrics.json").write_text(
        json.dumps(summary_metrics_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    elapsed_sec = time.perf_counter() - t0
    finished_at = datetime.now(timezone.utc).isoformat()
    run_log_payload = {
        "eval_id": eval_id,
        "split": ds_index["split"],
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "elapsed_seconds": round(elapsed_sec, 4),
        "environment": _collect_environment_info(),
        "inputs": {
            "dataset_root": str(ds_root),
            "predictions_root": str(pred_root),
            "predictions_eval_id": predictions_eval_id,
            "blind_dir": str(Path(blind_dir).resolve()) if blind_dir is not None else None,
            "adjudication_log": str(Path(adjudication_log).resolve()) if adjudication_log is not None else None,
            "single_reader": bool(single_reader),
            "strict_common_support": bool(strict_common_support),
            "methods": method_list,
            "is_subset": is_subset,
            "selected_pair_ids": selected_pair_ids,
            "selected_sample_ids": selected_sample_ids,
        },
        "dataset_audit": audit_report,
        "prediction_validation": {
            m: {k: v for k, v in info.items() if k not in ("pred_path_by_sid", "pred_sha256_by_sid")}
            for m, info in pred_validations.items()
        },
        "pixel_skip_reasons": skip_reasons_count,
        "common_support": common_support,
        "common_support_all_equal": common_support_all_equal,
    }
    (metrics_dir / "eval_run_log.json").write_text(
        json.dumps(run_log_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # 7. Tự hậu kiểm toàn bộ file xuất ra bằng io_contract (cho phép phiếu vân moiré chưa điền đủ khi đang tổng hợp đọc ký hiệu)
    require_filled_blind = (
        blind_dir is not None
        and Path(blind_dir).resolve() == metrics_dir.resolve()
        and require_complete_blind
    )
    validated_files = validate_metrics_dir(
        metrics_dir,
        require_filled_reading=require_filled_blind,
        require_filled_moire=False,
        single_reader_val=single_reader,
    )

    # 8. Dựng ảnh ghép cặp đối chiếu mắt thường (nếu bật --render-figures)
    rendered_figures: list[str] = []
    if render_figures:
        figures_dir.mkdir(parents=True, exist_ok=True)
        row_lookup = {(str(r["method"]), str(r["sample_id"])): r for r in per_sample_rows}
        pairs_by_id = ds_index["pairs_by_id"]

        for pid in selected_pair_ids:
            pair_entry = pairs_by_id[pid]
            payloads: dict[str, dict[str, Any]] = {}
            for var_name in ("v0", "v1"):
                sid = pair_entry["variants"][var_name]["sample_id"]
                sample = samples_by_id[sid]
                method_imgs: dict[str, np.ndarray] = {}
                method_metrics: dict[str, dict[str, Any]] = {}
                for m in method_list:
                    pred_png = checked_relative_path(pred_dirs[m], pred_validations[m]["pred_path_by_sid"][sid])
                    method_imgs[m] = load_prediction_png_float(pred_png)
                    method_metrics[m] = row_lookup[(m, sid)]
                payloads[var_name] = {
                    "sample_record": sample,
                    "tensors": sample_tensors_cache[sid],
                    "method_images": method_imgs,
                    "metrics_by_method": method_metrics,
                }
            fig_path = render_pair_comparison_figure(
                pair_id=pid,
                v0_payload=payloads["v0"],
                v1_payload=payloads["v1"],
                out_path=figures_dir / f"{pid}_compare.png",
                method_order=method_list,
                box_wh=box_wh,
                scale=zoom_scale,
            )
            rendered_figures.append(str(fig_path))

    return {
        "eval_id": eval_id,
        "split": ds_index["split"],
        "eval_dir": str(eval_dir),
        "metrics_dir": str(metrics_dir),
        "figures_dir": str(figures_dir) if render_figures else None,
        "validated_files": validated_files,
        "method_summaries": method_summaries,
        "common_support": common_support,
        "rendered_figures": rendered_figures,
        "audit_passed": audit_report["passed"] if audit_report is not None else None,
        "elapsed_seconds": round(elapsed_sec, 4),
    }


def _make_synthetic_dataset_for_self_test(ds_root: Path) -> dict[str, Any]:
    """Tạo bộ Val40 giả lập đầy đủ cấu trúc 40 cặp / 80 ảnh với 3 cặp thử nghiệm chứa ca biên V và cờ QC."""
    ds_root.mkdir(parents=True, exist_ok=True)
    w_full, h_full = CANVAS_SIZE
    cw, ch = LOCKED_CROP_SIZE
    crop_xyxy = [100, 100, 100 + cw, 100 + ch]
    roi_in_crop = [150, 160, 230, 210]
    roi_bbox = [crop_xyxy[0] + roi_in_crop[0], crop_xyxy[1] + roi_in_crop[1], crop_xyxy[0] + roi_in_crop[2], crop_xyxy[1] + roi_in_crop[3]]

    # Tạo tài sản dùng chung cho VAL-004..VAL-040 để giữ test chạy dưới 1 giây
    shared_dir = ds_root / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    blank_rgb = np.full((h_full, w_full, 3), 200, dtype=np.uint8)
    Image.fromarray(blank_rgb, mode="RGB").save(shared_dir / "clean_v0.png")
    blank_v1 = blank_rgb.copy()
    blank_v1[roi_bbox[1] + 5 : roi_bbox[1] + 10, roi_bbox[0] + 5 : roi_bbox[0] + 10] = 100
    Image.fromarray(blank_v1, mode="RGB").save(shared_dir / "clean_v1.png")
    Image.fromarray(blank_rgb, mode="RGB").save(shared_dir / "camera.png")
    Image.fromarray(blank_rgb[100 : 100 + ch, 100 : 100 + cw], mode="RGB").save(shared_dir / "crop_v0.png")
    Image.fromarray(blank_v1[100 : 100 + ch, 100 : 100 + cw], mode="RGB").save(shared_dir / "crop_v1.png")

    r_full = np.zeros((h_full, w_full), dtype=np.uint8)
    r_full[roi_bbox[1] : roi_bbox[3], roi_bbox[0] : roi_bbox[2]] = 255
    m_full = np.zeros((h_full, w_full), dtype=np.uint8)
    m_full[roi_bbox[1] + 5 : roi_bbox[1] + 10, roi_bbox[0] + 5 : roi_bbox[0] + 10] = 255
    v_full_all = np.full((h_full, w_full), 255, dtype=np.uint8)
    Image.fromarray(r_full, mode="L").save(shared_dir / "R.png")
    Image.fromarray(m_full, mode="L").save(shared_dir / "M.png")
    Image.fromarray(v_full_all, mode="L").save(shared_dir / "V_all.png")

    pilot_specs = {
        "VAL-001": ("vi_tone", None, "canh", "cảnh", True, True, True, True),
        "VAL-002": ("compare", "lt_le", "<", "≤", False, True, True, True),
        "VAL-003": ("operator", None, "-", "=", True, False, True, True),
    }

    rng = np.random.default_rng(2026)
    manifest_lines: list[str] = []
    qc_rows: list[dict[str, Any]] = []

    for idx in range(1, 41):
        pid = f"VAL-{idx:03d}"
        batch = "B01" if idx <= 20 else "B02"
        if pid in pilot_specs:
            group, subtype, t0, t1, pix0, read0, pix1, read1 = pilot_specs[pid]
            pdir = ds_root / "pilot_assets" / pid
            pdir.mkdir(parents=True, exist_ok=True)

            base_full = rng.integers(80, 210, size=(h_full, w_full, 3), dtype=np.uint8)
            clean0_full = base_full.copy()
            clean1_full = base_full.copy()
            clean1_full[roi_bbox[1] + 5 : roi_bbox[1] + 10, roi_bbox[0] + 5 : roi_bbox[0] + 10] = 30

            # Với VAL-002_v1, đặt V khuyết viền 20px và nhiễu cực đại ngoài vùng V để kiểm tra mặt nạ V
            cam0_full = np.clip(clean0_full.astype(np.int16) - 20, 0, 255).astype(np.uint8)
            cam1_full = np.clip(clean1_full.astype(np.int16) - 20, 0, 255).astype(np.uint8)

            v0_rel = "shared/V_all.png"
            v1_rel = "shared/V_all.png"
            if pid == "VAL-002":
                v_partial = np.zeros((h_full, w_full), dtype=np.uint8)
                v_partial[crop_xyxy[1] + 20 : crop_xyxy[3] - 20, crop_xyxy[0] + 20 : crop_xyxy[2] - 20] = 255
                Image.fromarray(v_partial, mode="L").save(pdir / "V_v1.png")
                v1_rel = f"pilot_assets/{pid}/V_v1.png"
                outside_crop_v = v_partial[crop_xyxy[1] : crop_xyxy[3], crop_xyxy[0] : crop_xyxy[2]] == 0
                cam1_sub = cam1_full[crop_xyxy[1] : crop_xyxy[3], crop_xyxy[0] : crop_xyxy[2]]
                cam1_sub[outside_crop_v] = 255

            Image.fromarray(clean0_full, mode="RGB").save(pdir / "clean_v0.png")
            Image.fromarray(clean1_full, mode="RGB").save(pdir / "clean_v1.png")
            Image.fromarray(cam0_full, mode="RGB").save(pdir / "cam_v0.png")
            Image.fromarray(cam1_full, mode="RGB").save(pdir / "cam_v1.png")
            Image.fromarray(clean0_full[crop_xyxy[1] : crop_xyxy[3], crop_xyxy[0] : crop_xyxy[2]], mode="RGB").save(
                pdir / "clean_crop_v0.png"
            )
            Image.fromarray(clean1_full[crop_xyxy[1] : crop_xyxy[3], crop_xyxy[0] : crop_xyxy[2]], mode="RGB").save(
                pdir / "clean_crop_v1.png"
            )
            (pdir / "transcript_v0.txt").write_text(f"Câu mẫu {t0}\n", encoding="utf-8")
            (pdir / "transcript_v1.txt").write_text(f"Câu mẫu {t1}\n", encoding="utf-8")

            nm_obj = {
                "render": {"info": {"scene": {"font": "sans", "font_px": 24, "style_id": "light_paper"}}},
                "alignments": [
                    {
                        "id": f"AL0_{idx:03d}",
                        "meta": {
                            "marker_ids": [0, 1, 2, 3],
                            "reprojection_fit_mean": 0.42,
                            "local": {"footprint": {"footprint_px": [18.0, 12.0]}},
                        },
                    },
                    {
                        "id": f"AL1_{idx:03d}",
                        "meta": {
                            "marker_ids": [0, 1, 2, 3],
                            "reprojection_fit_mean": 0.48,
                            "local": {"footprint": {"footprint_px": [24.0, 20.0]}},
                        },
                    },
                ],
            }
            (pdir / "meta.json").write_text(json.dumps(nm_obj), encoding="utf-8")

            var_assets = [
                (
                    "v0",
                    t0,
                    pix0,
                    read0,
                    f"pilot_assets/{pid}/cam_v0.png",
                    f"pilot_assets/{pid}/clean_v0.png",
                    f"pilot_assets/{pid}/clean_crop_v0.png",
                    f"pilot_assets/{pid}/transcript_v0.txt",
                    v0_rel,
                ),
                (
                    "v1",
                    t1,
                    pix1,
                    read1,
                    f"pilot_assets/{pid}/cam_v1.png",
                    f"pilot_assets/{pid}/clean_v1.png",
                    f"pilot_assets/{pid}/clean_crop_v1.png",
                    f"pilot_assets/{pid}/transcript_v1.txt",
                    v1_rel,
                ),
            ]
            nm_ref = {"path": f"pilot_assets/{pid}/meta.json"}
        else:
            group, subtype = "decimal", None
            (shared_dir / "tr_v0.txt").write_text("1.5\n", encoding="utf-8")
            (shared_dir / "tr_v1.txt").write_text("15\n", encoding="utf-8")
            var_assets = [
                ("v0", "1.5", True, True, "shared/camera.png", "shared/clean_v0.png", "shared/crop_v0.png", "shared/tr_v0.txt", "shared/V_all.png"),
                ("v1", "15", True, True, "shared/camera.png", "shared/clean_v1.png", "shared/crop_v1.png", "shared/tr_v1.txt", "shared/V_all.png"),
            ]
            nm_ref = None

        variants_json = []
        for j, (vname, tgt, pix_ok, read_ok, cam_p, cln_p, cln_c_p, tr_p, v_p) in enumerate(var_assets):
            variants_json.append(
                {
                    "variant": vname,
                    "target": tgt,
                    "item_id": f"IT{j}_{idx:03d}",
                    "capture_id": f"CAP{j}_{idx:03d}",
                    "alignment_id": f"AL{j}_{idx:03d}",
                    "camera": {"path": cam_p},
                    "clean": {"path": cln_p},
                    "clean_crop": {"path": cln_c_p},
                    "transcript": {"path": tr_p},
                    "V": {"path": v_p},
                    "qc": {
                        "moire": "high",
                        "target_affected": "yes",
                        "readability": "clear",
                        "confidence": "high",
                        "blur": "slight",
                        "issues": [],
                    },
                    "pixel_eligible": pix_ok,
                    "reading_eligible": read_ok,
                }
            )
            qc_rows.append(
                {
                    "pair_id": pid,
                    "batch": batch,
                    "group": group,
                    "variant": vname,
                    "pixel_eligible": str(pix_ok),
                    "reading_eligible": str(read_ok),
                    "moire": "high",
                    "readability": "clear",
                    "target_affected": "yes",
                }
            )

        row_obj: dict[str, Any] = {
            "pair_id": pid,
            "source_family_id": f"cs406-val40-v1:F{idx:03d}",
            "split": "val",
            "capture_batch": batch,
            "group": group,
            "subtype": subtype,
            "crop_xyxy": crop_xyxy,
            "roi_bbox": roi_bbox,
            "roi_xyxy_in_crop": roi_in_crop,
            "render_revision": 1,
            "label_revision": 1,
            "R": {"path": "shared/R.png"},
            "M": {"path": "shared/M.png"},
            "variants": variants_json,
        }
        if nm_ref is not None:
            row_obj["native_metadata"] = nm_ref
        manifest_lines.append(json.dumps(row_obj, ensure_ascii=False))

    (ds_root / "manifest.jsonl").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    _write_csv(
        ds_root / "QC_VAL40.csv",
        ("pair_id", "batch", "group", "variant", "pixel_eligible", "reading_eligible", "moire", "readability", "target_affected"),
        qc_rows,
    )
    return {"pilot_pairs": ["VAL-001", "VAL-002", "VAL-003"]}


def run_self_test() -> None:
    """Chạy toàn bộ kiểm thử tự động từ metrics, blind_eval, visualize đến luồng evaluator đầu-cuối."""
    metrics_self_test()
    blind_eval_self_test()
    visualize_self_test()

    with tempfile.TemporaryDirectory(prefix="evaluator_e2e_test_") as tmp:
        tmp_path = Path(tmp)
        ds_root = tmp_path / "Val40_synth"
        meta_synth = _make_synthetic_dataset_for_self_test(ds_root)
        pilot_pairs = meta_synth["pilot_pairs"]

        ds_index = load_manifest(ds_root, check_exists=True, load_native_meta=True)
        out_root = tmp_path / "runs"
        eval_id = "val40_d03_synth"
        pred_root = out_root / eval_id / "predictions"

        # 1. Tạo dự đoán cho 3 cặp (6 ảnh) cho U, G, Med; cố ý để VAL-003_v1 của Med trùng clean (MSE=0 -> PSNR=inf)
        for method in ("U", "G", "Med"):
            mdir = pred_root / method
            mdir.mkdir(parents=True, exist_ok=True)
            records = []
            for pid in pilot_pairs:
                for var_name in ("v0", "v1"):
                    sid = make_sample_id(pid, var_name)
                    sample = ds_index["samples_by_id"][sid]
                    tensors = load_sample_tensors(sample, load_clean=True, load_mask=True)
                    if method == "U":
                        out_img = tensors["camera"]
                    elif method == "G":
                        out_img = np.clip(0.5 * tensors["camera"] + 0.5 * tensors["clean"], 0.0, 1.0).astype(np.float32)
                    else:
                        if sid == "VAL-003_v1":
                            out_img = tensors["clean"]
                        else:
                            out_img = np.clip(0.2 * tensors["camera"] + 0.8 * tensors["clean"], 0.0, 1.0).astype(np.float32)

                    png_name = f"{sid}.png"
                    sha = save_prediction_png(out_img, mdir / png_name)
                    records.append(
                        build_prediction_record(
                            eval_id=eval_id,
                            dataset_sample=sample,
                            method=method,
                            pred_path=png_name,
                            pred_sha256=sha,
                            inference_ms=4.2,
                            run_id=f"{method}_synth",
                            checkpoint_path=None,
                            checkpoint_sha256=None,
                        )
                    )
            (mdir / PREDICTION_MANIFEST_FILENAME).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                encoding="utf-8",
            )

        # 2. Chạy export-blind -> kiểm tra 5 mẫu reading_eligible x 3 phương pháp = 15 mục (loại VAL-003_v0)
        exp_res = run_export_blind(
            dataset_root=ds_root,
            eval_id=eval_id,
            output_root=out_root,
            predictions_root=pred_root,
            predictions_eval_id=eval_id,
            methods=("U", "G", "Med"),
            subset_pair_ids=pilot_pairs,
            seed=42,
        )
        assert exp_res["blind_reading"]["total_items"] == 15
        assert exp_res["blind_reading"]["skipped_ineligible_samples"] == 1

        # 3. Điền phiếu chấm mù đủ 4 nhóm chuẩn hóa + không đọc được + 1 ca bất đồng phân xử
        metrics_dir = Path(exp_res["metrics_dir"])
        key_map = json.loads((metrics_dir / "blind_reading_key.json").read_text(encoding="utf-8"))
        with (metrics_dir / "blind_reading_sheet.csv").open("r", encoding="utf-8-sig", newline="") as f:
            sheet_rows = list(csv.DictReader(f))

        disagree_bid = None
        for row in sheet_rows:
            bid = row["blind_id"]
            info = key_map[bid]
            method, sid = info["method"], info["sample_id"]
            if method == "U":
                if sid == "VAL-001_v0":
                    row["reader_1_text"], row["reader_2_text"] = "canh", "canh"  # U=1
                elif sid == "VAL-001_v1":
                    row["reader_1_text"], row["reader_2_text"] = "canh", "canh"  # U=0
                elif sid == "VAL-002_v0":
                    row["reader_1_text"], row["reader_2_text"] = "<", "<"  # U=1
                elif sid == "VAL-002_v1":
                    row["reader_1_text"], row["reader_2_text"] = "<", "<"  # U=0 (nhầm < với ≤)
                elif sid == "VAL-003_v1":
                    row["reader_1_text"], row["reader_2_text"] = UNREADABLE_LABEL, UNREADABLE_LABEL  # U=0
            elif method == "G":
                if sid == "VAL-001_v0":
                    # Tạo bất đồng có phân xử: 1 người đọc sai, người kia đúng
                    row["reader_1_text"], row["reader_2_text"] = "canh", "cảnh"
                    disagree_bid = bid
                elif sid == "VAL-001_v1":
                    row["reader_1_text"], row["reader_2_text"] = "ca\u0309nh", "cảnh"  # NFD vs NFC -> G=1 (wrong->correct)
                elif sid == "VAL-002_v0":
                    row["reader_1_text"], row["reader_2_text"] = ">", ">"  # G=0 (correct->wrong: HARM!)
                elif sid == "VAL-002_v1":
                    row["reader_1_text"], row["reader_2_text"] = "<=", "<="  # G=1 (wrong->correct)
                elif sid == "VAL-003_v1":
                    row["reader_1_text"], row["reader_2_text"] = "=", "="  # G=1
            else:  # Med: đúng toàn bộ 5/5 mẫu
                if sid == "VAL-001_v0":
                    row["reader_1_text"], row["reader_2_text"] = "canh", "canh"
                elif sid == "VAL-001_v1":
                    row["reader_1_text"], row["reader_2_text"] = "cảnh", "cảnh"
                elif sid == "VAL-002_v0":
                    row["reader_1_text"], row["reader_2_text"] = "<", "<"
                elif sid == "VAL-002_v1":
                    row["reader_1_text"], row["reader_2_text"] = "<=", "<="
                elif sid == "VAL-003_v1":
                    row["reader_1_text"], row["reader_2_text"] = "=", "="

        _write_csv(
            metrics_dir / "blind_reading_sheet.csv",
            ("blind_id", "crop_image_path", "reader_1_text", "reader_2_text", "notes"),
            sheet_rows,
        )
        _write_csv(
            metrics_dir / "adjudication_log.csv",
            ("blind_id", "sample_id", "method", "reader_1_text", "reader_2_text", "final_text", "adjudicator", "reason"),
            [
                {
                    "blind_id": disagree_bid,
                    "sample_id": "VAL-001_v0",
                    "method": "G",
                    "reader_1_text": "canh",
                    "reader_2_text": "cảnh",
                    "final_text": "canh",
                    "adjudicator": "Sơn",
                    "reason": "Không có dấu hỏi trên bản phóng 3x",
                }
            ],
        )

        # 4. Chạy evaluate đầy đủ kèm render_figures=True và đối chiếu từng con số
        eval_res = run_evaluation(
            dataset_root=ds_root,
            eval_id=eval_id,
            output_root=out_root,
            predictions_root=pred_root,
            predictions_eval_id=eval_id,
            methods=("U", "G", "Med"),
            subset_pair_ids=pilot_pairs,
            blind_dir=metrics_dir,
            require_complete_blind=True,
            render_figures=True,
        )
        assert eval_res["audit_passed"] is True
        assert len(eval_res["rendered_figures"]) == 3
        assert (metrics_dir / "eval_run_log.json").is_file()

        sg = eval_res["method_summaries"]["G"]
        assert sg["n_pixel"] == 5 and sg["psnr_inf_count"] == 0
        assert sg["n_read"] == 5 and sg["acc_target_num"] == 4 and abs(sg["acc_target_pct"] - 80.0) < 1e-12
        assert sg["n_pair"] == 2 and sg["pair_acc_num"] == 1 and abs(sg["pair_acc_pct"] - 50.0) < 1e-12
        assert sg["n_harm"] == 2 and sg["harm_num"] == 1 and abs(sg["harm_rate_pct"] - 50.0) < 1e-12
        assert sg["transitions"] == {
            "correct_to_correct": 1,
            "correct_to_wrong": 1,
            "wrong_to_correct": 3,
            "wrong_to_wrong": 0,
        }

        sm = eval_res["method_summaries"]["Med"]
        assert sm["n_pixel"] == 5 and sm["psnr_inf_count"] == 1
        assert sm["n_read"] == 5 and sm["acc_target_num"] == 5 and abs(sm["acc_target_pct"] - 100.0) < 1e-12
        assert sm["n_pair"] == 2 and sm["pair_acc_num"] == 2 and abs(sm["pair_acc_pct"] - 100.0) < 1e-12
        assert sm["n_harm"] == 2 and sm["harm_num"] == 0 and abs(sm["harm_rate_pct"] - 0.0) < 1e-12

        # Kiểm tra không cho phép chọn subset thiếu 1 biến thể v0/v1
        try:
            _resolve_target_subset(ds_index, subset_sample_ids=["VAL-001_v0"])
        except ValueError as exc:
            assert "thiếu biến thể" in str(exc)
        else:
            raise AssertionError("Tập con thiếu biến thể nhưng không báo lỗi")

        # Kiểm tra 9 trục RQ3 trong summary_metrics.json trong khi giữ nguyên 23 cột per_sample_metrics.csv
        summary_json = json.loads((metrics_dir / "summary_metrics.json").read_text(encoding="utf-8"))
        assert set(summary_json["rq3_subgroups"].keys()) == set(RQ3_EXTENDED_SUBGROUP_FIELDS)
        assert summary_json["common_support_all_equal"] is True
        with (metrics_dir / "per_sample_metrics.csv").open("r", encoding="utf-8-sig", newline="") as f:
            ps_cols = csv.DictReader(f).fieldnames
        assert tuple(ps_cols) == PER_SAMPLE_METRICS_COLUMNS

        # Kịch bản D05: xuất kèm phiếu chấm vân moiré chưa điền choice vẫn phải evaluate thành công
        from .blind_eval import export_blind_moire_pack

        export_blind_moire_pack(
            ds_index=ds_index,
            pred_dirs_by_method={m: pred_root / m for m in ("U", "G", "Med")},
            method_pairs=[("Med", "G")],
            metrics_dir=metrics_dir,
            eval_id=eval_id,
            subset_sample_ids=eval_res["method_summaries"]["U"] and [
                f"{pid}_{v}" for pid in pilot_pairs for v in ("v0", "v1")
            ],
            seed=42,
        )
        eval_with_unfilled_moire = run_evaluation(
            dataset_root=ds_root,
            eval_id=eval_id,
            output_root=out_root,
            predictions_root=pred_root,
            predictions_eval_id=eval_id,
            methods=("U", "G", "Med"),
            subset_pair_ids=pilot_pairs,
            blind_dir=metrics_dir,
            require_complete_blind=True,
            render_figures=False,
        )
        assert eval_with_unfilled_moire["audit_passed"] is True

        # Kịch bản lệch N_read (Med thiếu VAL-001_v0 trong phiếu đọc) -> khóa val40_ranking & xuất bảng Common Support
        partial_sheet = [
            r
            for r in sheet_rows
            if not (
                key_map[r["blind_id"]]["method"] == "Med"
                and key_map[r["blind_id"]]["sample_id"] == "VAL-001_v0"
            )
        ]
        partial_key = {r["blind_id"]: key_map[r["blind_id"]] for r in partial_sheet}
        partial_blind_dir = tmp_path / "partial_blind"
        partial_blind_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(
            partial_blind_dir / "blind_reading_sheet.csv",
            ("blind_id", "crop_image_path", "reader_1_text", "reader_2_text", "notes"),
            partial_sheet,
        )
        (partial_blind_dir / "blind_reading_key.json").write_text(
            json.dumps(partial_key, ensure_ascii=False), encoding="utf-8"
        )
        partial_res = run_evaluation(
            dataset_root=ds_root,
            eval_id="val40_partial_cs",
            output_root=out_root,
            predictions_root=pred_root,
            predictions_eval_id=eval_id,
            methods=("U", "G", "Med"),
            subset_pair_ids=pilot_pairs,
            blind_dir=partial_blind_dir,
            adjudication_log=metrics_dir / "adjudication_log.csv",
            require_complete_blind=True,
        )
        partial_sum = json.loads(
            (Path(partial_res["metrics_dir"]) / "summary_metrics.json").read_text(encoding="utf-8")
        )
        assert partial_sum["common_support_all_equal"] is False
        assert partial_sum["val40_ranking"] is None
        assert (Path(partial_res["metrics_dir"]) / "summary_table_common_support.csv").is_file()
        assert partial_sum["common_support_methods"]["U"]["n_read"] == 4

        try:
            run_evaluation(
                dataset_root=ds_root,
                eval_id="val40_partial_cs_strict",
                output_root=out_root,
                predictions_root=pred_root,
                predictions_eval_id=eval_id,
                methods=("U", "G", "Med"),
                subset_pair_ids=pilot_pairs,
                blind_dir=partial_blind_dir,
                adjudication_log=metrics_dir / "adjudication_log.csv",
                strict_common_support=True,
                require_complete_blind=True,
            )
        except ValueError as exc:
            assert "Common Support" in str(exc)
        else:
            raise AssertionError("strict_common_support=True nhưng không chặn khi lệch N_read")

        # Kiểm tra single_reader=True hợp lệ trên Val và bị chặn trên Test
        sr_dir = tmp_path / "single_reader_val"
        sr_dir.mkdir(parents=True, exist_ok=True)
        sr_rows = [
            {
                "blind_id": r["blind_id"],
                "crop_image_path": r["crop_image_path"],
                "reader_1_text": r["reader_1_text"],
                "reader_2_text": "",
                "notes": "",
            }
            for r in sheet_rows
        ]
        _write_csv(
            sr_dir / "blind_reading_sheet.csv",
            ("blind_id", "crop_image_path", "reader_1_text", "reader_2_text", "notes"),
            sr_rows,
        )
        (sr_dir / "blind_reading_key.json").write_text(json.dumps(key_map, ensure_ascii=False), encoding="utf-8")
        sr_res = run_evaluation(
            dataset_root=ds_root,
            eval_id="val40_sr_test",
            output_root=out_root,
            predictions_root=pred_root,
            predictions_eval_id=eval_id,
            methods=("U", "G", "Med"),
            subset_pair_ids=pilot_pairs,
            blind_dir=sr_dir,
            adjudication_log=metrics_dir / "adjudication_log.csv",
            single_reader=True,
            require_complete_blind=True,
        )
        sr_sum = json.loads((Path(sr_res["metrics_dir"]) / "summary_metrics.json").read_text(encoding="utf-8"))
        assert sr_sum["blind_reading_stats"]["reading_protocol"] == "single_reader_val_self_check"

    print("PASS kiểm thử đầu-cuối evaluator (audit, V khuyết biên, +inf, tách 4 mẫu số, chấm mù + phân xử, figures)")


def _parse_moire_pairs(raw_pairs: list[str] | None) -> list[tuple[str, str]] | None:
    if not raw_pairs:
        return None
    parsed: list[tuple[str, str]] = []
    for token in raw_pairs:
        sep = ":" if ":" in token else ("," if "," in token else None)
        if sep is None:
            raise ValueError(f"Định dạng cặp chấm vân không hợp lệ {token!r}; dùng dạng A:B (vd: C:B)")
        left, right = token.split(sep, 1)
        parsed.append((left.strip(), right.strip()))
    return parsed


def _merge_config_with_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = load_eval_config(args.config) if getattr(args, "config", None) else {}
    blind_cfg = cfg.get("blind_eval") or {}

    dataset_root = args.dataset_root or cfg.get("dataset_root")
    eval_id = args.eval_id or cfg.get("eval_id")
    output_root = args.output_root or cfg.get("output_root")
    predictions_root = args.predictions_root or cfg.get("predictions_root")
    predictions_eval_id = args.predictions_eval_id or cfg.get("predictions_eval_id")
    methods = args.methods if args.methods is not None else cfg.get("methods")
    if args.subset_samples is not None:
        subset_pairs = None
        subset_samples = args.subset_samples
    elif args.subset_pairs is not None:
        subset_pairs = args.subset_pairs
        subset_samples = None
    else:
        subset_pairs = cfg.get("subset_pairs")
        subset_samples = cfg.get("subset_samples")

    box_wh = tuple(args.box_wh) if args.box_wh is not None else tuple(blind_cfg.get("box_wh", DEFAULT_CONTEXT_BOX_WH))
    zoom_scale = args.zoom_scale if args.zoom_scale is not None else int(blind_cfg.get("zoom_scale", DEFAULT_ZOOM_SCALE))
    seed = getattr(args, "seed", None)
    if seed is None:
        seed = int(blind_cfg.get("seed", DEFAULT_BLIND_SEED))
    if getattr(args, "no_roi_guide", False):
        draw_roi_guide = False
    else:
        draw_roi_guide = bool(blind_cfg.get("draw_roi_guide", DEFAULT_DRAW_ROI_GUIDE))
    guide_pad_px = getattr(args, "guide_pad_px", None)
    if guide_pad_px is None:
        guide_pad_px = int(blind_cfg.get("guide_pad_px", DEFAULT_ROI_GUIDE_PAD_PX))

    if not dataset_root or not eval_id or not output_root:
        raise ValueError("Thiếu tham số bắt buộc: cần cung cấp đủ dataset_root, eval_id và output_root (qua --config hoặc CLI)")

    return {
        "dataset_root": dataset_root,
        "eval_id": eval_id,
        "output_root": output_root,
        "predictions_root": predictions_root,
        "predictions_eval_id": predictions_eval_id,
        "methods": methods,
        "subset_pairs": subset_pairs,
        "subset_samples": subset_samples,
        "box_wh": (int(box_wh[0]), int(box_wh[1])),
        "zoom_scale": int(zoom_scale),
        "seed": int(seed),
        "draw_roi_guide": draw_roi_guide,
        "guide_pad_px": int(guide_pad_px),
        "render_figures": bool(getattr(args, "render_figures", False) or cfg.get("render_figures", False)),
    }


def _add_shared_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None, help="Đường dẫn file JSON cấu hình đánh giá")
    p.add_argument("--dataset-root", type=Path, default=None, help="Thư mục gốc dataset (Val40_v1 hoặc Test100_v1)")
    p.add_argument("--output-root", type=Path, default=None, help="Thư mục gốc lưu kết quả (vd: runs/eval/val)")
    p.add_argument("--eval-id", type=str, default=None, help="Mã lần đánh giá (tên thư mục dưới output-root)")
    p.add_argument("--predictions-root", type=Path, default=None, help="Thư mục chứa predictions/<method>/")
    p.add_argument("--predictions-eval-id", type=str, default=None, help="eval_id kỳ vọng bên trong prediction_manifest.jsonl")
    p.add_argument("--methods", nargs="+", default=None, help="Danh sách phương pháp cần đánh giá (vd: U G Med)")
    p.add_argument("--subset-pairs", nargs="+", default=None, help="Tập con pair_id cần chạy (vd: VAL-001 VAL-006)")
    p.add_argument("--subset-samples", nargs="+", default=None, help="Tập con sample_id (phải đủ cả v0 và v1 của mỗi cặp)")
    p.add_argument("--box-wh", nargs=2, type=int, metavar=("W", "H"), default=None, help="Kích thước khung ngữ cảnh quanh R")
    p.add_argument("--zoom-scale", type=int, default=None, help="Hệ số phóng đại nguyên lần bằng NEAREST")


def main() -> None:
    """Điểm vào CLI của bộ điều phối đánh giá EVAL_PROTOCOL_V1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Chạy toàn bộ bộ kiểm thử tự động đầu-cuối")
    subparsers = parser.add_subparsers(dest="command")

    p_eval = subparsers.add_parser("evaluate", help="Kiểm định dữ liệu, tính độ đo pixel/chấm đọc và xuất bảng tổng hợp")
    _add_shared_eval_args(p_eval)
    p_eval.add_argument("--blind-dir", type=Path, default=None, help="Thư mục chứa blind_reading_sheet.csv đã điền")
    p_eval.add_argument("--adjudication-log", type=Path, default=None, help="Đường dẫn tới adjudication_log.csv (nếu tách riêng)")
    p_eval.add_argument(
        "--single-reader",
        action="store_true",
        help="Chế độ 1 người đọc tự kiểm (chỉ cho phép trên Val40; bị chặn trên Test100)",
    )
    p_eval.add_argument(
        "--strict-common-support",
        action="store_true",
        help="Dừng lỗi nếu các phương pháp có mẫu số N_pixel/N_read/N_pair/N_harm khác nhau",
    )
    p_eval.add_argument("--allow-incomplete-blind", action="store_true", help="Cho phép bỏ qua dòng chưa điền trong phiếu chấm mù")
    p_eval.add_argument("--render-figures", action="store_true", help="Xuất ảnh phóng to ghép cặp v0/v1 vào thư mục figures/")
    p_eval.add_argument("--skip-audit", action="store_true", help="Bỏ qua bước kiểm định toàn vẹn mask/clean khi đã chạy trước đó")
    p_eval.add_argument("--allow-audit-errors", action="store_true", help="Chỉ ghi nhận lỗi audit vào log thay vì dừng tiến trình")

    p_blind = subparsers.add_parser("export-blind", help="Xuất gói phiếu chấm mù ẩn danh (đọc ký hiệu / chấm vân moiré)")
    _add_shared_eval_args(p_blind)
    p_blind.add_argument("--seed", type=int, default=None, help="Seed cố định để xáo trộn blind_id (mặc định: 42)")
    p_blind.add_argument("--moire-pairs", nargs="+", default=None, help="Các cặp phương pháp chấm vân dạng A:B (vd: C:B G:U)")
    p_blind.add_argument("--no-roi-guide", action="store_true", help="Tắt khung định vị ngoài vùng R trên crop chấm đọc")
    p_blind.add_argument("--guide-pad-px", type=int, default=None, help="Khoảng đệm ngoài vùng R của khung định vị (mặc định: 6)")

    subparsers.add_parser("self-test", help="Chạy toàn bộ bộ kiểm thử tự động đầu-cuối")

    args = parser.parse_args()
    if args.self_test or args.command == "self-test":
        run_self_test()
        return

    if args.command == "evaluate":
        merged = _merge_config_with_args(args)
        res = run_evaluation(
            dataset_root=merged["dataset_root"],
            eval_id=merged["eval_id"],
            output_root=merged["output_root"],
            predictions_root=merged["predictions_root"],
            predictions_eval_id=merged["predictions_eval_id"],
            methods=merged["methods"],
            subset_pair_ids=merged["subset_pairs"],
            subset_sample_ids=merged["subset_samples"],
            blind_dir=args.blind_dir,
            adjudication_log=args.adjudication_log,
            single_reader=args.single_reader,
            strict_common_support=args.strict_common_support,
            require_complete_blind=not args.allow_incomplete_blind,
            render_figures=merged["render_figures"],
            skip_audit=args.skip_audit,
            allow_audit_errors=args.allow_audit_errors,
            box_wh=merged["box_wh"],
            zoom_scale=merged["zoom_scale"],
        )
        print(
            f"PASS evaluate: eval_id={res['eval_id']} | split={res['split']} | "
            f"audit={res['audit_passed']} | metrics={res['metrics_dir']} | "
            f"figures={len(res['rendered_figures'])} | elapsed={res['elapsed_seconds']}s"
        )
        for m, s in res["method_summaries"].items():
            psnr_txt = f"{s['psnr_mean']:.4f}" if s["psnr_mean"] is not None else "N/A"
            ssim_txt = f"{s['ssim_mean']:.4f}" if s["ssim_mean"] is not None else "N/A"
            acc_txt = f"{s['acc_target_pct']:.2f}%" if s["acc_target_pct"] is not None else "N/A"
            print(
                f"  {m:3s}: n_pixel={s['n_pixel']} (PSNR={psnr_txt} dB, SSIM={ssim_txt}, inf={s['psnr_inf_count']}) | "
                f"n_read={s['n_read']} (Acc={acc_txt}) | n_pair={s['n_pair']} | n_harm={s['n_harm']}"
            )
        return

    if args.command == "export-blind":
        merged = _merge_config_with_args(args)
        res = run_export_blind(
            dataset_root=merged["dataset_root"],
            eval_id=merged["eval_id"],
            output_root=merged["output_root"],
            predictions_root=merged["predictions_root"],
            predictions_eval_id=merged["predictions_eval_id"],
            methods=merged["methods"],
            subset_pair_ids=merged["subset_pairs"],
            subset_sample_ids=merged["subset_samples"],
            seed=merged["seed"],
            box_wh=merged["box_wh"],
            zoom_scale=merged["zoom_scale"],
            moire_pairs=_parse_moire_pairs(args.moire_pairs),
            draw_roi_guide=merged["draw_roi_guide"],
            guide_pad_px=merged["guide_pad_px"],
        )
        print(
            f"PASS export-blind: eval_id={res['eval_id']} | split={res['split']} | "
            f"items={res['blind_reading']['total_items']} -> {res['metrics_dir']}"
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
