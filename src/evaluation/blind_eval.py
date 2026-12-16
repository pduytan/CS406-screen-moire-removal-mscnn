"""Luồng chấm mù (đọc ký hiệu & chấm vân moiré) và phân xử bất đồng theo EVAL_PROTOCOL_V1."""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .io_contract import (
    ADJUDICATION_LOG_COLUMNS,
    BLIND_MOIRE_KEY_FIELDS,
    BLIND_MOIRE_SHEET_COLUMNS,
    BLIND_READING_KEY_FIELDS,
    BLIND_READING_SHEET_COLUMNS,
    LOCKED_CROP_SIZE,
    PREDICTION_MANIFEST_FILENAME,
    UNREADABLE_LABEL,
    VALID_METHODS,
    VALID_MOIRE_CHOICES,
    checked_relative_path,
    is_answer_correct,
    load_prediction_png_float,
    normalize_answer,
    quantize_rgb_float_to_uint8,
    sha256_file,
    validate_adjudication_log,
    validate_blind_moire_key,
    validate_blind_moire_sheet,
    validate_blind_reading_key,
    validate_blind_reading_sheet,
    validate_metrics_dir,
)

DEFAULT_CONTEXT_BOX_WH = (224, 112)
DEFAULT_ZOOM_SCALE = 3
DEFAULT_BLIND_SEED = 42
DEFAULT_DRAW_ROI_GUIDE = True
DEFAULT_ROI_GUIDE_PAD_PX = 6
DEFAULT_ROI_GUIDE_COLOR = (255, 80, 0)
DEFAULT_ROI_GUIDE_WIDTH = 2


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Ghi bảng CSV UTF-8 BOM để mở Excel trên Windows không lỗi dấu tiếng Việt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Đọc bảng CSV UTF-8/UTF-8 BOM thành danh sách từ điển."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_pred_path_map(pred_dir: Path, expected_method: str) -> dict[str, str]:
    """Đọc prediction_manifest.jsonl (nếu có) để ánh xạ sample_id -> pred_path."""
    manifest_path = pred_dir / PREDICTION_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {}
    path_map: dict[str, str] = {}
    for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        rec_method = rec.get("method")
        if rec_method != expected_method:
            raise ValueError(
                f"Manifest tại {manifest_path} dòng {line_no} có method={rec_method!r}, "
                f"kỳ vọng {expected_method!r}"
            )
        sid = rec.get("sample_id")
        rel_path = rec.get("pred_path")
        if not sid or not rel_path:
            raise ValueError(f"Manifest tại {manifest_path} dòng {line_no} thiếu sample_id hoặc pred_path")
        path_map[str(sid)] = str(rel_path)
    return path_map


def _load_prediction_uint8_and_sha(
    pred_dir: Path,
    sample_id: str,
    pred_path_map: dict[str, str],
) -> tuple[np.ndarray, str]:
    """Nạp ảnh dự đoán PNG RGB (384x384) dạng uint8 và trả kèm SHA-256 của file PNG."""
    rel_path = pred_path_map.get(sample_id)
    if rel_path is not None:
        png_path = checked_relative_path(pred_dir, rel_path)
    else:
        png_path = pred_dir / f"{sample_id}.png"
    arr_float = load_prediction_png_float(png_path)
    return quantize_rgb_float_to_uint8(arr_float), sha256_file(png_path)


def _load_prediction_uint8(pred_dir: Path, sample_id: str, pred_path_map: dict[str, str]) -> np.ndarray:
    """Nạp ảnh dự đoán PNG RGB (384x384) dưới dạng uint8 thông qua chuẩn io_contract."""
    arr_u8, _ = _load_prediction_uint8_and_sha(pred_dir, sample_id, pred_path_map)
    return arr_u8


def _resolve_sample_ids(
    ds_index: dict[str, Any],
    subset_sample_ids: Iterable[str] | None = None,
    only_reading_eligible: bool = False,
) -> tuple[list[str], list[str]]:
    """Chọn danh sách sample_id hợp lệ theo thứ tự tất định và tách mẫu không đủ điều kiện đọc."""
    samples_by_id = ds_index["samples_by_id"]
    if subset_sample_ids is None:
        ordered_ids = sorted(samples_by_id.keys())
    else:
        seen: set[str] = set()
        candidates: list[str] = []
        for raw_sid in subset_sample_ids:
            sid = str(raw_sid)
            if sid not in samples_by_id:
                raise ValueError(f"Không tìm thấy sample_id trong dataset: {sid!r}")
            if sid not in seen:
                seen.add(sid)
                candidates.append(sid)
        if not candidates:
            raise ValueError("subset_sample_ids không được rỗng")
        ordered_ids = sorted(candidates)

    if not only_reading_eligible:
        return ordered_ids, []

    eligible_ids: list[str] = []
    skipped_ids: list[str] = []
    for sid in ordered_ids:
        if bool(samples_by_id[sid].get("reading_eligible")):
            eligible_ids.append(sid)
        else:
            skipped_ids.append(sid)
    return eligible_ids, skipped_ids


def _validate_method_dirs(pred_dirs_by_method: dict[str, Path | str]) -> dict[str, Path]:
    """Kiểm tra ánh xạ phương pháp -> thư mục predictions hợp lệ."""
    if not isinstance(pred_dirs_by_method, dict) or not pred_dirs_by_method:
        raise ValueError("pred_dirs_by_method phải là dict khác rỗng")
    resolved: dict[str, Path] = {}
    for method, raw_dir in pred_dirs_by_method.items():
        if method not in VALID_METHODS:
            raise ValueError(f"Phương pháp không hợp lệ {method!r}; chỉ hỗ trợ {VALID_METHODS}")
        pdir = Path(raw_dir).resolve()
        if not pdir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục dự đoán của {method}: {pdir}")
        resolved[method] = pdir
    return resolved


def _clean_stale_pngs(folder: Path, prefix: str) -> None:
    """Xóa các ảnh crop cũ cùng tiền tố trước khi xuất lô phiếu chấm mới."""
    if not folder.exists():
        return
    for stale in folder.glob(f"{prefix}*.png"):
        if stale.is_file():
            stale.unlink()


def compute_context_box_xyxy(
    roi_xyxy_in_crop: list[int] | tuple[int, int, int, int],
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    crop_wh: tuple[int, int] = LOCKED_CROP_SIZE,
) -> tuple[int, int, int, int]:
    """Tính khung ngữ cảnh kích thước cố định quanh tâm R và kẹp gọn trong khung crop."""
    if len(roi_xyxy_in_crop) != 4:
        raise ValueError(f"roi_xyxy_in_crop phải có đúng 4 phần tử [x0, y0, x1, y1], nhận được: {roi_xyxy_in_crop!r}")
    if len(box_wh) != 2 or len(crop_wh) != 2:
        raise ValueError("box_wh và crop_wh phải là cặp (width, height)")

    w, h = int(crop_wh[0]), int(crop_wh[1])
    bw, bh = int(box_wh[0]), int(box_wh[1])
    if bw <= 0 or bh <= 0 or bw > w or bh > h:
        raise ValueError(f"Kích thước khung ngữ cảnh {box_wh} không hợp lệ cho ảnh {crop_wh}")

    rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy_in_crop]
    if not (0 <= rx0 < rx1 <= w and 0 <= ry0 < ry1 <= h):
        raise ValueError(f"roi_xyxy_in_crop={roi_xyxy_in_crop!r} nằm ngoài biên ảnh {crop_wh}")
    if (rx1 - rx0) > bw or (ry1 - ry0) > bh:
        raise ValueError(f"Kích thước ROI {(rx1 - rx0, ry1 - ry0)} lớn hơn khung ngữ cảnh {box_wh}")

    # 1. Đặt tâm khung ngữ cảnh trùng tâm vùng mục tiêu R
    cx = (rx0 + rx1) / 2.0
    cy = (ry0 + ry1) / 2.0
    x0 = int(round(cx - bw / 2.0))
    y0 = int(round(cy - bh / 2.0))

    # 2. Kẹp vào biên ảnh nhưng giữ nguyên đúng kích thước (bw, bh)
    x0 = max(0, min(x0, w - bw))
    y0 = max(0, min(y0, h - bh))
    x1, y1 = x0 + bw, y0 + bh

    # 3. Xác nhận khung sau khi kẹp vẫn chứa trọn vùng mục tiêu R
    if not (x0 <= rx0 and rx1 <= x1 and y0 <= ry0 and ry1 <= y1):
        raise ValueError(f"Khung ngữ cảnh {[x0, y0, x1, y1]} không bao trọn ROI {[rx0, ry0, rx1, ry1]}")
    return (x0, y0, x1, y1)


def make_target_context_crop(
    img_rgb_u8: np.ndarray,
    roi_xyxy_in_crop: list[int] | tuple[int, int, int, int],
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    scale: int = DEFAULT_ZOOM_SCALE,
    draw_roi_guide: bool = False,
    guide_pad_px: int = DEFAULT_ROI_GUIDE_PAD_PX,
    guide_color: tuple[int, int, int] = DEFAULT_ROI_GUIDE_COLOR,
    guide_width: int = DEFAULT_ROI_GUIDE_WIDTH,
) -> np.ndarray:
    """Cắt khung ngữ cảnh cố định quanh R và phóng đại nguyên lần bằng nội suy NEAREST."""
    if not isinstance(img_rgb_u8, np.ndarray):
        raise TypeError(f"img_rgb_u8 phải là numpy.ndarray, nhận được {type(img_rgb_u8).__name__}")
    expected_shape = (LOCKED_CROP_SIZE[1], LOCKED_CROP_SIZE[0], 3)
    if img_rgb_u8.shape != expected_shape or img_rgb_u8.dtype != np.uint8:
        raise ValueError(f"Kỳ vọng ảnh RGB uint8 shape {expected_shape}, nhận được {img_rgb_u8.shape}/{img_rgb_u8.dtype}")
    if not (isinstance(scale, int) and not isinstance(scale, bool) and scale >= 1):
        raise ValueError(f"scale phải là số nguyên >= 1, nhận được {scale!r}")

    x0, y0, x1, y1 = compute_context_box_xyxy(roi_xyxy_in_crop, box_wh=box_wh)
    patch = img_rgb_u8[y0:y1, x0:x1]
    if scale == 1:
        zoomed = patch.copy()
    else:
        zoomed = np.repeat(np.repeat(patch, scale, axis=0), scale, axis=1)

    if not draw_roi_guide:
        return zoomed

    if not (isinstance(guide_width, int) and not isinstance(guide_width, bool) and guide_width >= 1):
        raise ValueError(f"guide_width phải là số nguyên >= 1, nhận được {guide_width!r}")
    if not (isinstance(guide_pad_px, int) and not isinstance(guide_pad_px, bool) and guide_pad_px >= guide_width):
        raise ValueError(
            f"guide_pad_px ({guide_pad_px!r}) phải là số nguyên >= guide_width ({guide_width}) để không che pixel của R"
        )

    rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy_in_crop]
    zx0 = (rx0 - x0) * scale
    zy0 = (ry0 - y0) * scale
    zx1 = (rx1 - x0) * scale
    zy1 = (ry1 - y0) * scale

    zh, zw = zoomed.shape[:2]
    pad_l = min(guide_pad_px, zx0)
    pad_t = min(guide_pad_px, zy0)
    pad_r = min(guide_pad_px, zw - zx1)
    pad_b = min(guide_pad_px, zh - zy1)

    x_out0 = zx0 - pad_l
    x_out1 = zx1 + pad_r
    y_out0 = zy0 - pad_t
    y_out1 = zy1 + pad_b

    guided = zoomed.copy()
    if pad_t >= guide_width:
        guided[y_out0 : y_out0 + guide_width, x_out0:x_out1] = guide_color
    if pad_b >= guide_width:
        guided[y_out1 - guide_width : y_out1, x_out0:x_out1] = guide_color
    if pad_l >= guide_width:
        guided[y_out0:y_out1, x_out0 : x_out0 + guide_width] = guide_color
    if pad_r >= guide_width:
        guided[y_out0:y_out1, x_out1 - guide_width : x_out1] = guide_color

    if not np.array_equal(guided[zy0:zy1, zx0:zx1], zoomed[zy0:zy1, zx0:zx1]):
        raise RuntimeError("Khung định vị cam đã xâm phạm vào vùng pixel bên trong ROI R")
    return guided


def shuffle_with_min_separation(
    items: list[tuple[str, str]],
    pair_id_of: dict[str, str],
    seed: int,
) -> list[tuple[str, str]]:
    """Xáo trộn tất định các mục chấm (sample_id, label) sao cho hạn chế tối đa hai mục cùng pair_id đứng cạnh nhau."""
    if len(items) <= 1:
        return list(items)

    rng = random.Random(seed)
    by_pair: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sid, label in items:
        by_pair[pair_id_of[sid]].append((sid, label))

    for pid in sorted(by_pair.keys()):
        rng.shuffle(by_pair[pid])

    ordered: list[tuple[str, str]] = []
    remaining = len(items)
    last_pid: str | None = None
    last_sid: str | None = None

    while remaining > 0:
        non_empty = [pid for pid, bucket in by_pair.items() if bucket]
        eligible = [pid for pid in non_empty if pid != last_pid]
        if not eligible:
            eligible = non_empty

        max_sz = max(len(by_pair[pid]) for pid in eligible)
        # Nếu một pair_id chiếm quá nửa số mục còn lại, ưu tiên lấy từ nhóm lớn nhất để tránh kẹt liền kề về sau.
        if max_sz * 2 > remaining:
            pool = [pid for pid in eligible if len(by_pair[pid]) == max_sz]
        else:
            pool = eligible

        chosen_pid = rng.choice(pool)
        bucket = by_pair[chosen_pid]
        pick_idx = len(bucket) - 1
        for i in range(len(bucket) - 1, -1, -1):
            if bucket[i][0] != last_sid:
                pick_idx = i
                break
        item = bucket.pop(pick_idx)
        ordered.append(item)
        last_pid = chosen_pid
        last_sid = item[0]
        remaining -= 1

    return ordered


def export_blind_reading_pack(
    ds_index: dict[str, Any],
    pred_dirs_by_method: dict[str, Path | str],
    metrics_dir: Path | str,
    eval_id: str,
    subset_sample_ids: Iterable[str] | None = None,
    seed: int = DEFAULT_BLIND_SEED,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    scale: int = DEFAULT_ZOOM_SCALE,
    draw_roi_guide: bool = DEFAULT_DRAW_ROI_GUIDE,
    guide_pad_px: int = DEFAULT_ROI_GUIDE_PAD_PX,
) -> dict[str, Any]:
    """Xuất gói chấm mù độ đúng ký hiệu (crops/BL-*.png, blind_reading_sheet.csv, blind_reading_key.json)."""
    if not isinstance(eval_id, str) or not eval_id.strip():
        raise ValueError(f"eval_id không hợp lệ: {eval_id!r}")
    if not (isinstance(seed, int) and not isinstance(seed, bool)):
        raise ValueError(f"seed phải là số nguyên, nhận được {seed!r}")

    resolved_dirs = _validate_method_dirs(pred_dirs_by_method)
    sorted_methods = sorted(resolved_dirs.keys())

    # 1. Chỉ giữ các mẫu có reading_eligible == True (tách riêng v0 và v1)
    eligible_sids, skipped_sids = _resolve_sample_ids(
        ds_index,
        subset_sample_ids=subset_sample_ids,
        only_reading_eligible=True,
    )
    if not eligible_sids:
        raise ValueError("Không có mẫu nào đạt reading_eligible=True để xuất phiếu chấm mù")

    pred_path_maps = {m: _load_pred_path_map(pdir, m) for m, pdir in resolved_dirs.items()}

    # 2. Tạo danh sách mục chấm độc lập và xáo trộn tất định tách liền kề cùng pair_id theo seed
    raw_items: list[tuple[str, str]] = [(sid, method) for sid in eligible_sids for method in sorted_methods]
    samples_by_id = ds_index["samples_by_id"]
    pair_id_of = {sid: str(samples_by_id[sid]["pair_id"]) for sid in eligible_sids}
    items = shuffle_with_min_separation(raw_items, pair_id_of=pair_id_of, seed=seed)

    # 3. Chuẩn bị thư mục xuất và dọn ảnh crop cũ (nếu có)
    out_dir = Path(metrics_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    _clean_stale_pngs(crops_dir, "BL-")

    sheet_rows: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}

    for idx, (sid, method) in enumerate(items, start=1):
        sample = samples_by_id[sid]
        roi_xyxy = sample.get("roi_xyxy_in_crop")
        if roi_xyxy is None:
            raise ValueError(f"Mẫu {sid} thiếu roi_xyxy_in_crop; hãy nạp bằng dataset_adapter.load_manifest()")

        img_u8, pred_sha = _load_prediction_uint8_and_sha(resolved_dirs[method], sid, pred_path_maps[method])
        zoomed = make_target_context_crop(
            img_u8,
            roi_xyxy,
            box_wh=box_wh,
            scale=scale,
            draw_roi_guide=draw_roi_guide,
            guide_pad_px=guide_pad_px,
        )

        blind_id = f"BL-{idx:04d}"
        rel_crop_path = f"crops/{blind_id}.png"
        Image.fromarray(zoomed, mode="RGB").save(out_dir / rel_crop_path, format="PNG")

        sheet_rows.append({
            "blind_id": blind_id,
            "crop_image_path": rel_crop_path,
            "reader_1_text": "",
            "reader_2_text": "",
            "notes": "",
        })
        key_entry = {
            "eval_id": eval_id,
            "split": sample["split"],
            "method": method,
            "sample_id": sid,
            "pair_id": sample["pair_id"],
            "source_family_id": sample["source_family_id"],
            "variant": sample["variant"],
            "gt_target": sample["target"],
            "pred_sha256": pred_sha,
        }
        key_rec = {field: key_entry[field] for field in BLIND_READING_KEY_FIELDS}
        key_rec["pred_sha256"] = pred_sha
        key_map[blind_id] = key_rec

    # 4. Ghi phiếu + khóa ánh xạ và tự kiểm chống rò rỉ bằng io_contract
    sheet_path = out_dir / "blind_reading_sheet.csv"
    key_path = out_dir / "blind_reading_key.json"
    _write_csv(sheet_path, BLIND_READING_SHEET_COLUMNS, sheet_rows)
    key_path.write_text(json.dumps(key_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    validate_blind_reading_sheet(sheet_path, require_filled=False)
    validate_blind_reading_key(key_path)

    print(
        f"Đã xuất gói chấm mù đọc ký hiệu: {len(sheet_rows)} mục "
        f"({len(eligible_sids)} mẫu hợp lệ x {len(sorted_methods)} phương pháp, "
        f"bỏ qua {len(skipped_sids)} mẫu reading_eligible=False) -> {sheet_path}"
    )
    return {
        "eval_id": eval_id,
        "sheet_path": str(sheet_path),
        "key_path": str(key_path),
        "crops_dir": str(crops_dir),
        "total_items": len(sheet_rows),
        "eligible_samples": len(eligible_sids),
        "skipped_ineligible_samples": len(skipped_sids),
        "methods": sorted_methods,
        "seed": seed,
        "box_wh": list(box_wh),
        "scale": scale,
        "draw_roi_guide": bool(draw_roi_guide),
        "guide_pad_px": int(guide_pad_px),
    }


def load_and_resolve_blind_reading(
    metrics_dir: Path | str,
    ds_index: dict[str, Any],
    adjudication_path: Path | str | None = None,
    single_reader: bool = False,
    require_complete: bool = True,
    export_pending_adjudication: bool = True,
    expected_eval_id: str | None = None,
    expected_pred_sha256_by_method_sample: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Nạp phiếu chấm mù đã điền, chuẩn hóa đáp án, phân xử bất đồng và chấm đúng/sai theo (method, sample_id)."""
    if single_reader and ds_index.get("split") != "val":
        raise ValueError(
            "Chế độ --single-reader chỉ được phép dùng trên tập val (Val40); "
            "tập test bắt buộc 2 người đọc độc lập và người thứ 3 phân xử."
        )

    m_dir = Path(metrics_dir).resolve()
    sheet_path = m_dir / "blind_reading_sheet.csv"
    key_path = m_dir / "blind_reading_key.json"
    adj_path = Path(adjudication_path).resolve() if adjudication_path is not None else (m_dir / "adjudication_log.csv")

    # 1. Kiểm tra schema và chống rò rỉ đầu vào qua io_contract
    validate_blind_reading_sheet(
        sheet_path,
        require_filled=(require_complete and not single_reader),
        single_reader_val=single_reader,
    )
    validate_blind_reading_key(key_path)

    sheet_rows = _read_csv(sheet_path)
    key_map: dict[str, dict[str, Any]] = json.loads(key_path.read_text(encoding="utf-8"))

    sheet_ids = {r["blind_id"] for r in sheet_rows}
    key_ids = set(key_map.keys())
    if sheet_ids != key_ids:
        missing_in_key = sorted(sheet_ids - key_ids)[:5]
        missing_in_sheet = sorted(key_ids - sheet_ids)[:5]
        raise ValueError(
            f"Lệch blind_id giữa blind_reading_sheet.csv và blind_reading_key.json "
            f"(thiếu trong key={missing_in_key}, thiếu trong sheet={missing_in_sheet})"
        )

    # 2. Đọc log phân xử (nếu có) và kiểm trùng lặp/lệch khóa
    adj_map: dict[str, dict[str, str]] = {}
    if adj_path.is_file():
        validate_adjudication_log(adj_path)
        for adj_row in _read_csv(adj_path):
            bid = adj_row["blind_id"].strip()
            if bid in adj_map:
                raise ValueError(f"Trùng blind_id {bid!r} trong {adj_path}")
            if bid not in key_map:
                raise ValueError(f"blind_id {bid!r} trong {adj_path} không tồn tại trong {key_path}")
            meta = key_map[bid]
            if adj_row["sample_id"].strip() != meta["sample_id"] or adj_row["method"].strip() != meta["method"]:
                raise ValueError(
                    f"Lệch sample_id/method tại {adj_path} cho {bid}: "
                    f"({adj_row['sample_id']}, {adj_row['method']}) != ({meta['sample_id']}, {meta['method']})"
                )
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

    # 3. Chuẩn hóa đáp án trước khi so đồng thuận giữa 2 người đọc
    for row in sheet_rows:
        bid = row["blind_id"]
        meta = key_map[bid]
        sid = meta["sample_id"]
        method = meta["method"]

        if meta["split"] != ds_index["split"]:
            raise ValueError(
                f"Lệch split trong blind_reading_key cho {bid}: {meta['split']!r} != {ds_index['split']!r}"
            )
        if sid not in samples_by_id:
            raise ValueError(f"Không tìm thấy sample_id {sid!r} (blind_id={bid}) trong ds_index")
        sample = samples_by_id[sid]
        if meta["gt_target"] != sample["target"]:
            raise ValueError(
                f"Lệch gt_target cho {sid} ({bid}): key={meta['gt_target']!r} != dataset={sample['target']!r}"
            )

        if expected_pred_sha256_by_method_sample is not None and (method, sid) in expected_pred_sha256_by_method_sample:
            expected_sha = expected_pred_sha256_by_method_sample[(method, sid)]
            key_sha = meta.get("pred_sha256")
            if isinstance(key_sha, str) and key_sha.strip():
                if key_sha != expected_sha:
                    raise ValueError(
                        f"Lệch pred_sha256 cho ({method}, {sid}) tại {bid}: "
                        f"blind_key={key_sha} != predictions={expected_sha}. Phiếu chấm mù không khớp ảnh dự đoán hiện tại!"
                    )
                pred_sha256_verified_count += 1
            else:
                pred_sha256_missing_legacy_count += 1
                if expected_eval_id is not None and meta.get("eval_id") != expected_eval_id:
                    raise ValueError(
                        f"Lệch eval_id trên blind key cũ (thiếu pred_sha256) cho {bid}: "
                        f"{meta.get('eval_id')!r} != {expected_eval_id!r}"
                    )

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
                    unresolved_rows.append({
                        "blind_id": bid,
                        "sample_id": sid,
                        "method": method,
                        "reader_1_text": r1_raw,
                        "reader_2_text": r2_raw,
                        "final_text": "",
                        "adjudicator": "",
                        "reason": "",
                    })
                    continue
                adj_r1_norm = normalize_answer(adj_entry["reader_1_text"].strip(), group)
                adj_r2_norm = normalize_answer(adj_entry["reader_2_text"].strip(), group)
                if adj_r1_norm != r1_norm or adj_r2_norm != r2_norm:
                    raise ValueError(
                        f"Dòng phân xử {bid} trong {adj_path} không khớp câu trả lời hiện tại trong phiếu chấm "
                        f"(adj=({adj_entry['reader_1_text']!r}, {adj_entry['reader_2_text']!r}) != "
                        f"sheet=({r1_raw!r}, {r2_raw!r}))"
                    )
                final_raw = adj_entry["final_text"].strip()
                final_norm = normalize_answer(final_raw, group)
                adjudicated = True
                adjudicated_count += 1

        # 4. Chấm đúng/sai bằng quy tắc chuẩn hóa & nhãn không đọc được của io_contract
        correct = int(is_answer_correct(final_raw, meta["gt_target"], group))
        is_unreadable = final_norm == UNREADABLE_LABEL
        if is_unreadable:
            unreadable_count += 1

        pair_key = (method, sid)
        if pair_key in resolved:
            raise ValueError(f"Trùng kết quả chấm mù cho cặp khóa (method={method}, sample_id={sid})")

        resolved[pair_key] = {
            "blind_id": bid,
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

    # 5. Nếu còn ca bất đồng chưa phân xử -> xuất file mẫu và dừng rõ ràng
    if unresolved_rows:
        pending_path = m_dir / "adjudication_pending.csv"
        if export_pending_adjudication:
            _write_csv(pending_path, ADJUDICATION_LOG_COLUMNS, unresolved_rows)
        sample_bids = [r["blind_id"] for r in unresolved_rows[:5]]
        msg = (
            f"Phát hiện {len(unresolved_rows)} ca bất đồng giữa 2 người đọc chưa có phân xử "
            f"(vd: {sample_bids})."
        )
        if export_pending_adjudication:
            msg += f" Đã xuất danh sách chờ phân xử tại: {pending_path}"
        raise ValueError(msg)

    if pred_sha256_missing_legacy_count > 0:
        print(
            f"Cảnh báo tương thích cũ: {pred_sha256_missing_legacy_count} mục trong {key_path.name} "
            "chưa có trường pred_sha256."
        )

    total_scored = len(resolved)
    disagreement_rate_pct = float(100.0 * disagreement_count / dual_checked_count) if dual_checked_count > 0 else 0.0
    reading_protocol = (
        "single_reader_val_self_check"
        if (single_reader and dual_checked_count == 0)
        else "two_readers_with_adjudication"
    )
    stats = {
        "reading_protocol": reading_protocol,
        "total_items": total_scored,
        "dual_checked_items": dual_checked_count,
        "skipped_unfilled": skipped_unfilled,
        "disagreement_count": disagreement_count,
        "disagreement_rate_pct": disagreement_rate_pct,
        "adjudicated_count": adjudicated_count,
        "unreadable_count": unreadable_count,
        "pred_sha256_verified_count": pred_sha256_verified_count,
        "pred_sha256_missing_legacy_count": pred_sha256_missing_legacy_count,
    }
    print(
        f"Đã nạp & khớp phiếu chấm mù ({reading_protocol}): {total_scored} mục | "
        f"bất đồng={disagreement_count}/{dual_checked_count} ({disagreement_rate_pct:.2f}%) | "
        f"đã phân xử={adjudicated_count} | không đọc được={unreadable_count}"
    )
    return {
        "resolved_by_method_sample": resolved,
        "stats": stats,
    }


def export_blind_moire_pack(
    ds_index: dict[str, Any],
    pred_dirs_by_method: dict[str, Path | str],
    method_pairs: Iterable[tuple[str, str]],
    metrics_dir: Path | str,
    eval_id: str,
    subset_sample_ids: Iterable[str] | None = None,
    seed: int = DEFAULT_BLIND_SEED,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    scale: int = DEFAULT_ZOOM_SCALE,
) -> dict[str, Any]:
    """Xuất gói chấm vân moiré cặp Trái-Phải ẩn danh (sẵn sàng cho D05)."""
    if not isinstance(eval_id, str) or not eval_id.strip():
        raise ValueError(f"eval_id không hợp lệ: {eval_id!r}")
    if not (isinstance(seed, int) and not isinstance(seed, bool)):
        raise ValueError(f"seed phải là số nguyên, nhận được {seed!r}")

    resolved_dirs = _validate_method_dirs(pred_dirs_by_method)

    # 1. Kiểm tra danh sách cặp phương pháp cần so (không trùng, 2 phương pháp khác nhau)
    normalized_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pair in method_pairs:
        if len(pair) != 2:
            raise ValueError(f"Mỗi cặp phương pháp phải có đúng 2 phần tử, nhận được: {pair!r}")
        m_a, m_b = str(pair[0]), str(pair[1])
        if m_a == m_b:
            raise ValueError(f"Không thể so sánh cùng một phương pháp với chính nó: {m_a!r}")
        for m in (m_a, m_b):
            if m not in VALID_METHODS:
                raise ValueError(f"Phương pháp không hợp lệ {m!r}; chỉ hỗ trợ {VALID_METHODS}")
            if m not in resolved_dirs:
                raise ValueError(f"Thiếu thư mục predictions cho phương pháp {m!r}")
        canon = (min(m_a, m_b), max(m_a, m_b))
        if canon not in seen_pairs:
            seen_pairs.add(canon)
            normalized_pairs.append((m_a, m_b))

    if not normalized_pairs:
        raise ValueError("method_pairs không được rỗng")

    sample_ids, _ = _resolve_sample_ids(ds_index, subset_sample_ids=subset_sample_ids, only_reading_eligible=False)
    needed_methods = sorted({m for pair in normalized_pairs for m in pair})
    pred_path_maps = {m: _load_pred_path_map(resolved_dirs[m], m) for m in needed_methods}

    # 2. Tạo danh sách cặp so sánh, cân bằng chính xác 50/50 Trái-Phải cho mỗi cặp phương pháp rồi xáo trộn thứ tự
    rng = random.Random(seed)
    n_samples = len(sample_ids)
    oriented_tasks: list[tuple[str, str, str]] = []
    for m_a, m_b in normalized_pairs:
        half = n_samples // 2
        flags = [True] * half + [False] * (n_samples - half)
        if n_samples % 2 == 1 and rng.random() < 0.5:
            # Khi số mẫu lẻ, ngẫu nhiên đảo phần dư giữa m_a và m_b để không thiên vị cố định
            flags[-1] = True
        rng.shuffle(flags)
        for sid, a_on_left in zip(sample_ids, flags):
            left_m, right_m = (m_a, m_b) if a_on_left else (m_b, m_a)
            oriented_tasks.append((sid, left_m, right_m))
    rng.shuffle(oriented_tasks)

    out_dir = Path(metrics_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    moire_crops_dir = out_dir / "moire_crops"
    moire_crops_dir.mkdir(parents=True, exist_ok=True)
    _clean_stale_pngs(moire_crops_dir, "MB-")

    samples_by_id = ds_index["samples_by_id"]
    sheet_rows: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}

    for idx, (sid, left_m, right_m) in enumerate(oriented_tasks, start=1):
        sample = samples_by_id[sid]
        roi_xyxy = sample.get("roi_xyxy_in_crop")
        if roi_xyxy is None:
            raise ValueError(f"Mẫu {sid} thiếu roi_xyxy_in_crop; hãy nạp bằng dataset_adapter.load_manifest()")

        left_u8, left_sha = _load_prediction_uint8_and_sha(resolved_dirs[left_m], sid, pred_path_maps[left_m])
        right_u8, right_sha = _load_prediction_uint8_and_sha(resolved_dirs[right_m], sid, pred_path_maps[right_m])
        left_zoom = make_target_context_crop(left_u8, roi_xyxy, box_wh=box_wh, scale=scale)
        right_zoom = make_target_context_crop(right_u8, roi_xyxy, box_wh=box_wh, scale=scale)

        mb_id = f"MB-{idx:04d}"
        rel_left = f"moire_crops/{mb_id}_L.png"
        rel_right = f"moire_crops/{mb_id}_R.png"
        Image.fromarray(left_zoom, mode="RGB").save(out_dir / rel_left, format="PNG")
        Image.fromarray(right_zoom, mode="RGB").save(out_dir / rel_right, format="PNG")

        sheet_rows.append({
            "moire_blind_id": mb_id,
            "left_image_path": rel_left,
            "right_image_path": rel_right,
            "choice": "",
        })
        key_entry = {
            "eval_id": eval_id,
            "split": sample["split"],
            "sample_id": sid,
            "pair_id": sample["pair_id"],
            "source_family_id": sample["source_family_id"],
            "variant": sample["variant"],
            "left_method": left_m,
            "right_method": right_m,
        }
        key_rec = {field: key_entry[field] for field in BLIND_MOIRE_KEY_FIELDS}
        key_rec["left_pred_sha256"] = left_sha
        key_rec["right_pred_sha256"] = right_sha
        key_map[mb_id] = key_rec

    # 3. Ghi file và hậu kiểm chống rò rỉ bằng io_contract
    sheet_path = out_dir / "blind_moire_sheet.csv"
    key_path = out_dir / "blind_moire_key.json"
    _write_csv(sheet_path, BLIND_MOIRE_SHEET_COLUMNS, sheet_rows)
    key_path.write_text(json.dumps(key_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    validate_blind_moire_sheet(sheet_path, require_filled=False)
    validate_blind_moire_key(key_path)

    print(
        f"Đã xuất gói chấm vân moiré mù tên: {len(sheet_rows)} lượt so sánh "
        f"({len(sample_ids)} mẫu x {len(normalized_pairs)} cặp phương pháp) -> {sheet_path}"
    )
    return {
        "eval_id": eval_id,
        "sheet_path": str(sheet_path),
        "key_path": str(key_path),
        "moire_crops_dir": str(moire_crops_dir),
        "total_items": len(sheet_rows),
        "sample_count": len(sample_ids),
        "method_pairs": [list(p) for p in normalized_pairs],
        "seed": seed,
    }


def summarize_blind_moire(metrics_dir: Path | str, require_complete: bool = True) -> dict[str, Any]:
    """Tổng hợp tỷ lệ Thắng / Hòa / Thua từ phiếu chấm vân moiré đã điền."""
    m_dir = Path(metrics_dir).resolve()
    sheet_path = m_dir / "blind_moire_sheet.csv"
    key_path = m_dir / "blind_moire_key.json"

    validate_blind_moire_sheet(sheet_path, require_filled=require_complete)
    validate_blind_moire_key(key_path)

    sheet_rows = _read_csv(sheet_path)
    key_map: dict[str, dict[str, Any]] = json.loads(key_path.read_text(encoding="utf-8"))
    if {r["moire_blind_id"] for r in sheet_rows} != set(key_map.keys()):
        raise ValueError("Lệch moire_blind_id giữa blind_moire_sheet.csv và blind_moire_key.json")

    pair_stats: dict[str, dict[str, Any]] = {}
    skipped_unfilled = 0

    for row in sheet_rows:
        bid = row["moire_blind_id"]
        choice = row["choice"].strip()
        if not choice:
            if require_complete:
                raise ValueError(f"Thiếu lựa chọn choice ở dòng {bid}")
            skipped_unfilled += 1
            continue
        if choice not in VALID_MOIRE_CHOICES:
            raise ValueError(f"Giá trị choice không hợp lệ tại {bid}: {choice!r}")

        meta = key_map[bid]
        left_m = meta["left_method"]
        right_m = meta["right_method"]
        m1, m2 = sorted((left_m, right_m))
        pair_label = f"{m1}_vs_{m2}"
        bucket = pair_stats.setdefault(
            pair_label,
            {
                "method_a": m1,
                "method_b": m2,
                "total": 0,
                "a_cleaner": 0,
                "b_cleaner": 0,
                "tie": 0,
            },
        )
        bucket["total"] += 1
        if choice == "tie":
            bucket["tie"] += 1
        elif choice == "left_cleaner":
            if left_m == m1:
                bucket["a_cleaner"] += 1
            else:
                bucket["b_cleaner"] += 1
        else:  # right_cleaner
            if right_m == m1:
                bucket["a_cleaner"] += 1
            else:
                bucket["b_cleaner"] += 1

    for bucket in pair_stats.values():
        tot = bucket["total"]
        bucket["a_cleaner_pct"] = float(100.0 * bucket["a_cleaner"] / tot) if tot > 0 else 0.0
        bucket["b_cleaner_pct"] = float(100.0 * bucket["b_cleaner"] / tot) if tot > 0 else 0.0
        bucket["tie_pct"] = float(100.0 * bucket["tie"] / tot) if tot > 0 else 0.0

    total_judged = sum(b["total"] for b in pair_stats.values())
    print(f"Đã tổng hợp chấm vân moiré: {total_judged} lượt hợp lệ (chưa điền={skipped_unfilled})")
    return {
        "total_judged": total_judged,
        "skipped_unfilled": skipped_unfilled,
        "pair_comparisons": pair_stats,
    }


def run_self_test() -> None:
    """Chạy bộ kiểm thử tự động cho crop ngữ cảnh, chống rò rỉ, chuẩn hóa, phân xử và chấm vân."""
    # 1. Kiểm tra kẹp biên của compute_context_box_xyxy và bảo toàn pixel của make_target_context_crop
    box_tl = compute_context_box_xyxy([2, 3, 42, 23], box_wh=(224, 112))
    assert box_tl == (0, 0, 224, 112)
    box_br = compute_context_box_xyxy([340, 355, 382, 383], box_wh=(224, 112))
    assert box_br == (160, 272, 384, 384)
    try:
        compute_context_box_xyxy([10, 10, 260, 50], box_wh=(224, 112))
    except ValueError:
        pass
    else:
        raise AssertionError("ROI lớn hơn khung ngữ cảnh nhưng không báo lỗi")

    grad = np.zeros((384, 384, 3), dtype=np.uint8)
    grad[170, 180] = (12, 34, 56)
    zoom = make_target_context_crop(grad, [160, 160, 200, 190], box_wh=(224, 112), scale=3)
    assert zoom.shape == (336, 672, 3) and zoom.dtype == np.uint8
    bx0, by0, _, _ = compute_context_box_xyxy([160, 160, 200, 190], box_wh=(224, 112))
    dy, dx = 170 - by0, 180 - bx0
    assert tuple(zoom[dy * 3, dx * 3]) == (12, 34, 56)
    assert tuple(zoom[dy * 3 + 2, dx * 3 + 2]) == (12, 34, 56)

    zoom_guided = make_target_context_crop(
        grad,
        [160, 160, 200, 190],
        box_wh=(224, 112),
        scale=3,
        draw_roi_guide=True,
        guide_pad_px=DEFAULT_ROI_GUIDE_PAD_PX,
    )
    zx0, zy0 = (160 - bx0) * 3, (160 - by0) * 3
    zx1, zy1 = (200 - bx0) * 3, (190 - by0) * 3
    assert np.array_equal(zoom_guided[zy0:zy1, zx0:zx1], zoom[zy0:zy1, zx0:zx1])
    assert tuple(zoom_guided[zy0 - DEFAULT_ROI_GUIDE_PAD_PX, zx0 - DEFAULT_ROI_GUIDE_PAD_PX]) == DEFAULT_ROI_GUIDE_COLOR

    # Ca biên: ROI sát góc trên-trái [0, 0, 40, 30] -> khung cam không được vẽ đè vào R
    corner_roi = [0, 0, 40, 30]
    zoom_corner_raw = make_target_context_crop(grad, corner_roi, box_wh=(224, 112), scale=3, draw_roi_guide=False)
    zoom_corner_guided = make_target_context_crop(
        grad, corner_roi, box_wh=(224, 112), scale=3, draw_roi_guide=True, guide_pad_px=DEFAULT_ROI_GUIDE_PAD_PX
    )
    assert np.array_equal(zoom_corner_guided[0 : 30 * 3, 0 : 40 * 3], zoom_corner_raw[0 : 30 * 3, 0 : 40 * 3])

    # Kiểm tra xáo trộn tách liền kề cùng pair_id và sample_id
    sep_items = [(f"VAL-{p:03d}_{v}", m) for p in range(1, 5) for v in ("v0", "v1") for m in ("U", "G", "Med")]
    sep_pair_of = {sid: sid.rsplit("_", 1)[0] for sid, _ in sep_items}
    shuffled_sep = shuffle_with_min_separation(sep_items, sep_pair_of, seed=42)
    assert len(shuffled_sep) == len(sep_items)
    assert all(sep_pair_of[shuffled_sep[i][0]] != sep_pair_of[shuffled_sep[i + 1][0]] for i in range(len(shuffled_sep) - 1))
    print("PASS kiểm tra khung ngữ cảnh quanh R (kẹp biên, 0 pixel trong R bị che, tách liền kề)")

    with tempfile.TemporaryDirectory(prefix="blind_eval_test_") as tmp:
        tmp_path = Path(tmp)
        ds_index = {
            "split": "val",
            "samples_by_id": {
                "VAL-001_v0": {
                    "split": "val",
                    "pair_id": "VAL-001",
                    "source_family_id": "F001",
                    "variant": "v0",
                    "group": "vi_tone",
                    "target": "cảnh",
                    "roi_xyxy_in_crop": [150, 170, 220, 205],
                    "reading_eligible": True,
                },
                "VAL-001_v1": {
                    "split": "val",
                    "pair_id": "VAL-001",
                    "source_family_id": "F001",
                    "variant": "v1",
                    "group": "compare",
                    "target": "≤",
                    "roi_xyxy_in_crop": [150, 170, 220, 205],
                    "reading_eligible": True,
                },
                "VAL-002_v0": {
                    "split": "val",
                    "pair_id": "VAL-002",
                    "source_family_id": "F002",
                    "variant": "v0",
                    "group": "operator",
                    "target": "-",
                    "roi_xyxy_in_crop": [150, 170, 220, 205],
                    "reading_eligible": True,
                },
                "VAL-002_v1": {
                    "split": "val",
                    "pair_id": "VAL-002",
                    "source_family_id": "F002",
                    "variant": "v1",
                    "group": "operator",
                    "target": "=",
                    "roi_xyxy_in_crop": [150, 170, 220, 205],
                    "reading_eligible": False,  # phải bị loại khỏi phiếu chấm đọc
                },
            },
        }

        pred_dirs: dict[str, Path] = {}
        for idx_m, method in enumerate(("U", "G")):
            pdir = tmp_path / f"pred_{method}"
            pdir.mkdir(parents=True, exist_ok=True)
            for idx_s, sid in enumerate(ds_index["samples_by_id"]):
                img = np.full((384, 384, 3), 50 + idx_m * 40 + idx_s * 10, dtype=np.uint8)
                Image.fromarray(img, mode="RGB").save(pdir / f"{sid}.png", format="PNG")
            pred_dirs[method] = pdir

        # 2. Xuất phiếu đọc lần 1 & lần 2 cùng seed=42 -> phải lọc bỏ VAL-002_v1 và tái lập 100%
        m_dir_1 = tmp_path / "metrics_1"
        m_dir_2 = tmp_path / "metrics_2"
        # Đặt 1 ảnh cũ thừa để kiểm tra chức năng dọn file BL-*.png cũ
        (m_dir_1 / "crops").mkdir(parents=True, exist_ok=True)
        (m_dir_1 / "crops" / "BL-9999.png").write_bytes(b"stale")

        exp1 = export_blind_reading_pack(ds_index, pred_dirs, m_dir_1, eval_id="test_d03", seed=42)
        exp2 = export_blind_reading_pack(ds_index, pred_dirs, m_dir_2, eval_id="test_d03", seed=42)
        assert exp1["total_items"] == 6 and exp1["skipped_ineligible_samples"] == 1
        assert not (m_dir_1 / "crops" / "BL-9999.png").exists()
        assert (m_dir_1 / "blind_reading_key.json").read_text(encoding="utf-8") == (
            m_dir_2 / "blind_reading_key.json"
        ).read_text(encoding="utf-8")
        print("PASS xuất gói chấm mù đọc (lọc reading_eligible, dọn ảnh cũ, tái lập theo seed)")

        # 3. Chuẩn hóa trước khi tính bất đồng + ca bất đồng chưa phân xử -> phải báo lỗi & sinh pending
        key_map = json.loads((m_dir_1 / "blind_reading_key.json").read_text(encoding="utf-8"))
        sheet_rows = _read_csv(m_dir_1 / "blind_reading_sheet.csv")
        disagree_bid = None
        unreadable_bid = None

        for row in sheet_rows:
            bid = row["blind_id"]
            meta = key_map[bid]
            sid, method = meta["sample_id"], meta["method"]
            if sid == "VAL-001_v0" and method == "U":
                # Cố tình tạo bất đồng giữa 2 người đọc
                row["reader_1_text"] = "canh"
                row["reader_2_text"] = "cảnh"
                disagree_bid = bid
            elif sid == "VAL-001_v0" and method == "G":
                # Khác dạng Unicode NFD vs NFC -> sau chuẩn hóa phải ĐỒNG THUẬN
                row["reader_1_text"] = "ca\u0309nh"
                row["reader_2_text"] = "cảnh"
            elif sid == "VAL-001_v1":
                # <= vs ≤ trên nhóm compare -> sau chuẩn hóa phải ĐỒNG THUẬN
                row["reader_1_text"] = "<="
                row["reader_2_text"] = "≤"
            elif sid == "VAL-002_v0" and method == "U":
                row["reader_1_text"] = UNREADABLE_LABEL
                row["reader_2_text"] = UNREADABLE_LABEL
                unreadable_bid = bid
            else:  # VAL-002_v0 method G: − (U+2212) vs - (U+002D) -> ĐỒNG THUẬN
                row["reader_1_text"] = "\u2212"
                row["reader_2_text"] = "-"

        _write_csv(m_dir_1 / "blind_reading_sheet.csv", BLIND_READING_SHEET_COLUMNS, sheet_rows)

        try:
            load_and_resolve_blind_reading(m_dir_1, ds_index, require_complete=True)
        except ValueError as exc:
            assert "chưa có phân xử" in str(exc)
            assert (m_dir_1 / "adjudication_pending.csv").is_file()
        else:
            raise AssertionError("Còn bất đồng chưa phân xử nhưng load_and_resolve_blind_reading không báo lỗi")

        # 4. Tạo adjudication_log.csv và chấm lại -> phải PASS
        _write_csv(
            m_dir_1 / "adjudication_log.csv",
            ADJUDICATION_LOG_COLUMNS,
            [
                {
                    "blind_id": disagree_bid,
                    "sample_id": "VAL-001_v0",
                    "method": "U",
                    "reader_1_text": "canh",
                    "reader_2_text": "cảnh",
                    "final_text": "cảnh",
                    "adjudicator": "Sơn",
                    "reason": "Dấu hỏi nhìn rõ ở bản phóng 3x",
                }
            ],
        )
        res_read = load_and_resolve_blind_reading(m_dir_1, ds_index, require_complete=True)
        assert res_read["stats"]["total_items"] == 6
        assert res_read["stats"]["disagreement_count"] == 1
        assert res_read["stats"]["adjudicated_count"] == 1
        assert res_read["stats"]["unreadable_count"] == 1
        assert res_read["stats"]["reading_protocol"] == "two_readers_with_adjudication"

        # Kiểm tra khóa pred_sha256, stale adjudication_log, legacy key và single_reader trên test
        expected_shas = {}
        for bid, meta in key_map.items():
            assert "pred_sha256" in meta
            expected_shas[(meta["method"], meta["sample_id"])] = meta["pred_sha256"]

        res_sha_ok = load_and_resolve_blind_reading(
            m_dir_1,
            ds_index,
            require_complete=True,
            expected_pred_sha256_by_method_sample=expected_shas,
        )
        assert res_sha_ok["stats"]["pred_sha256_verified_count"] == 6

        bad_shas = dict(expected_shas)
        first_k = next(iter(bad_shas))
        bad_shas[first_k] = "0" * 64
        try:
            load_and_resolve_blind_reading(
                m_dir_1,
                ds_index,
                require_complete=True,
                expected_pred_sha256_by_method_sample=bad_shas,
            )
        except ValueError as exc:
            assert "pred_sha256" in str(exc)
        else:
            raise AssertionError("Lệch pred_sha256 nhưng load_and_resolve_blind_reading không chặn")

        # Chặn single_reader trên split='test'
        ds_fake_test = dict(ds_index, split="test")
        try:
            load_and_resolve_blind_reading(m_dir_1, ds_fake_test, single_reader=True)
        except ValueError as exc:
            assert "Val40" in str(exc) or "test" in str(exc)
        else:
            raise AssertionError("single_reader không bị chặn trên split='test'")

        # Legacy key thiếu pred_sha256 vẫn đọc được kèm cảnh báo
        legacy_dir = tmp_path / "metrics_legacy"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "blind_reading_sheet.csv").write_text(
            (m_dir_1 / "blind_reading_sheet.csv").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (legacy_dir / "adjudication_log.csv").write_text(
            (m_dir_1 / "adjudication_log.csv").read_text(encoding="utf-8"), encoding="utf-8"
        )
        legacy_key = {bid: {k: v for k, v in meta.items() if k != "pred_sha256"} for bid, meta in key_map.items()}
        (legacy_dir / "blind_reading_key.json").write_text(json.dumps(legacy_key, ensure_ascii=False), encoding="utf-8")
        res_legacy = load_and_resolve_blind_reading(
            legacy_dir,
            ds_index,
            require_complete=True,
            expected_eval_id="test_d03",
            expected_pred_sha256_by_method_sample=expected_shas,
        )
        assert res_legacy["stats"]["pred_sha256_missing_legacy_count"] == 6

        # Stale adjudication_log (không khớp reader_1_text hiện tại) phải bị từ chối
        _write_csv(
            m_dir_1 / "adjudication_log.csv",
            ADJUDICATION_LOG_COLUMNS,
            [
                {
                    "blind_id": disagree_bid,
                    "sample_id": "VAL-001_v0",
                    "method": "U",
                    "reader_1_text": "cảnh",
                    "reader_2_text": "cảnh",
                    "final_text": "cảnh",
                    "adjudicator": "Sơn",
                    "reason": "Cũ",
                }
            ],
        )
        try:
            load_and_resolve_blind_reading(m_dir_1, ds_index, require_complete=True)
        except ValueError as exc:
            assert "không khớp" in str(exc)
        else:
            raise AssertionError("adjudication_log lệch với sheet nhưng không bị chặn")

        # Khôi phục adjudication_log đúng để chạy tiếp test moiré
        _write_csv(
            m_dir_1 / "adjudication_log.csv",
            ADJUDICATION_LOG_COLUMNS,
            [
                {
                    "blind_id": disagree_bid,
                    "sample_id": "VAL-001_v0",
                    "method": "U",
                    "reader_1_text": "canh",
                    "reader_2_text": "cảnh",
                    "final_text": "cảnh",
                    "adjudicator": "Sơn",
                    "reason": "Dấu hỏi nhìn rõ ở bản phóng 3x",
                }
            ],
        )
        assert res_read["resolved_by_method_sample"][("U", "VAL-001_v0")]["is_correct"] == 1
        assert res_read["resolved_by_method_sample"][("G", "VAL-001_v0")]["is_correct"] == 1
        assert res_read["resolved_by_method_sample"][("G", "VAL-001_v1")]["is_correct"] == 1
        assert res_read["resolved_by_method_sample"][("G", "VAL-002_v0")]["is_correct"] == 1
        assert res_read["resolved_by_method_sample"][("U", "VAL-002_v0")]["is_correct"] == 0
        assert res_read["resolved_by_method_sample"][("U", "VAL-002_v0")]["blind_id"] == unreadable_bid
        print("PASS chuẩn hóa đáp án trước so sánh, cảnh báo thiếu phân xử & phân xử hoàn chỉnh")

        # 5. Xuất & tổng hợp chấm vân moiré cặp Trái-Phải
        exp_m = export_blind_moire_pack(
            ds_index,
            pred_dirs,
            method_pairs=[("G", "U")],
            metrics_dir=m_dir_1,
            eval_id="test_d03",
            seed=42,
        )
        assert exp_m["total_items"] == 4
        m_key = json.loads((m_dir_1 / "blind_moire_key.json").read_text(encoding="utf-8"))
        # Cân bằng chính xác 50/50 Trái-Phải trên n=4
        g_left_cnt = sum(1 for v in m_key.values() if v["left_method"] == "G")
        assert g_left_cnt == 2
        assert all("left_pred_sha256" in v and "right_pred_sha256" in v for v in m_key.values())
        m_rows = _read_csv(m_dir_1 / "blind_moire_sheet.csv")
        for idx_r, r in enumerate(m_rows):
            meta = m_key[r["moire_blind_id"]]
            if idx_r == 0:
                r["choice"] = "tie"
            else:
                r["choice"] = "left_cleaner" if meta["left_method"] == "G" else "right_cleaner"
        _write_csv(m_dir_1 / "blind_moire_sheet.csv", BLIND_MOIRE_SHEET_COLUMNS, m_rows)

        moire_sum = summarize_blind_moire(m_dir_1, require_complete=True)
        comp = moire_sum["pair_comparisons"]["G_vs_U"]
        assert comp["total"] == 4 and comp["a_cleaner"] == 3 and comp["b_cleaner"] == 0 and comp["tie"] == 1
        checked = validate_metrics_dir(m_dir_1, require_filled_blind=True)
        assert "blind_reading_sheet.csv" in checked and "blind_moire_sheet.csv" in checked
        print("PASS xuất & tổng hợp chấm vân moiré + validate_metrics_dir không rò rỉ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Chạy bộ kiểm thử tự động cho luồng chấm mù")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
