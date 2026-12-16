"""Các độ đo lõi ở mức pixel, chấm đọc, ghép cặp, Paired Bootstrap CI và phân nhóm theo EVAL_PROTOCOL_V1."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim

from .io_contract import (
    BOOTSTRAP_CONFIG,
    LOCKED_CROP_SIZE,
    PER_PAIR_METRICS_COLUMNS,
    SSIM_PARAMS,
    SUMMARY_TABLE_COLUMNS,
    VALID_METHODS,
    VALID_TRANSITIONS,
    classify_transition,
    normalize_cer_text,
)

RQ3_FOOTPRINT_MIN_BINS_PX = (15.0, 25.0)
RQ3_EXTENDED_SUBGROUP_FIELDS = (
    "group",
    "subtype",
    "capture_batch",
    "marker_count",
    "font",
    "font_px",
    "style_id",
    "bg_theme",
    "footprint_min_bin",
)


def classify_footprint_min_bin(footprint_px: Any) -> str:
    """Phân khoảng cạnh ngắn nhất footprint_px trên camera theo ngưỡng vật lý cố định (<15px, 15-25px, >=25px)."""
    if not isinstance(footprint_px, (list, tuple)) or len(footprint_px) != 2:
        return ""
    try:
        w = float(footprint_px[0])
        h = float(footprint_px[1])
    except (TypeError, ValueError):
        return ""
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        return ""
    min_side = min(w, h)
    if min_side < RQ3_FOOTPRINT_MIN_BINS_PX[0]:
        return "<15px"
    if min_side < RQ3_FOOTPRINT_MIN_BINS_PX[1]:
        return "15-25px"
    return ">=25px"


def classify_bg_theme(style_id: Any) -> str:
    """Phân nhóm nền tối/sáng từ style_id (dark* -> dark, ngược lại -> light)."""
    if style_id is None:
        return ""
    s = str(style_id).strip()
    if not s:
        return ""
    return "dark" if s.lower().startswith("dark") else "light"


def _validate_rgb_crop(arr: np.ndarray, name: str, require_locked_size: bool = True) -> None:
    """Kiểm tra mảng ảnh RGB là kiểu số thực hữu hạn theo định dạng HWC (3 kênh)."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} phải là numpy.ndarray, nhận được {type(arr).__name__}")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} phải có shape (H, W, 3), nhận được {arr.shape}")
    if require_locked_size:
        expected_shape = (LOCKED_CROP_SIZE[1], LOCKED_CROP_SIZE[0], 3)
        if arr.shape != expected_shape:
            raise ValueError(f"{name} phải có shape {expected_shape}, nhận được {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{name} phải có kiểu dữ liệu số thực (float), nhận được {arr.dtype}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} chứa giá trị NaN hoặc Inf")


def _validate_valid_mask(valid_mask: np.ndarray, expected_hw: tuple[int, int]) -> None:
    """Kiểm tra valid_mask là mảng bool 2 chiều khớp kích thước expected_hw."""
    if not isinstance(valid_mask, np.ndarray):
        raise TypeError(f"valid_mask phải là numpy.ndarray, nhận được {type(valid_mask).__name__}")
    if valid_mask.ndim != 2 or valid_mask.shape != expected_hw:
        raise ValueError(f"valid_mask phải có shape {expected_hw}, nhận được {valid_mask.shape}")
    if valid_mask.dtype != np.bool_:
        raise ValueError(f"valid_mask phải có kiểu bool, nhận được {valid_mask.dtype}")


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) in (0, 1):
            return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1"):
            return True
        if low in ("false", "0"):
            return False
    raise ValueError(f"Không thể diễn giải giá trị {value!r} thành kiểu bool")


def _parse_optional_binary(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (0, 1):
            return iv
        raise ValueError(f"Chỉ số nhị phân phải là 0 hoặc 1, nhận được {value!r}")
    if isinstance(value, str):
        s = value.strip()
        if s == "":
            return None
        if s in ("0", "1"):
            return int(s)
        low = s.lower()
        if low == "true":
            return 1
        if low == "false":
            return 0
    raise ValueError(f"Chỉ số nhị phân không hợp lệ: {value!r}")


def _parse_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if s == "" or s.upper() == "N/A":
            return None
        return float(s)
    raise ValueError(f"Giá trị số không hợp lệ: {value!r}")


def _normalize_optional_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def compute_masked_mse_psnr(
    clean_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    valid_mask: np.ndarray,
    require_locked_size: bool = True,
) -> dict[str, Any]:
    """Tính MSE và PSNR chỉ trên các pixel thuộc valid_mask ở không gian RGB [0, 1] bằng float64."""
    _validate_rgb_crop(clean_rgb, "clean_rgb", require_locked_size=require_locked_size)
    _validate_rgb_crop(pred_rgb, "pred_rgb", require_locked_size=require_locked_size)
    if clean_rgb.shape != pred_rgb.shape:
        raise ValueError(f"Kích thước không khớp: clean_rgb={clean_rgb.shape} vs pred_rgb={pred_rgb.shape}")
    if float(clean_rgb.min()) < 0.0 or float(clean_rgb.max()) > 1.0:
        raise ValueError("Giá trị của clean_rgb phải nằm trong đoạn [0.0, 1.0]")
    _validate_valid_mask(valid_mask, clean_rgb.shape[:2])

    valid_px_count = int(valid_mask.sum())
    if valid_px_count == 0:
        return {
            "valid_px_count": 0,
            "mse": None,
            "psnr": None,
            "psnr_is_inf": False,
        }

    pred_clipped = np.clip(pred_rgb, 0.0, 1.0)
    diff = pred_clipped[valid_mask].astype(np.float64) - clean_rgb[valid_mask].astype(np.float64)
    mse = float(np.mean(diff * diff))

    if mse == 0.0:
        return {
            "valid_px_count": valid_px_count,
            "mse": 0.0,
            "psnr": math.inf,
            "psnr_is_inf": True,
        }

    psnr = float(10.0 * math.log10(1.0 / mse))
    return {
        "valid_px_count": valid_px_count,
        "mse": mse,
        "psnr": psnr,
        "psnr_is_inf": False,
    }


def find_largest_valid_rect(
    valid_mask: np.ndarray,
    roi_xyxy_in_crop: list[int] | tuple[int, int, int, int] | None = None,
    min_side: int = SSIM_PARAMS["win_size"],
) -> tuple[int, int, int, int] | None:
    """Tìm hình chữ nhật hợp lệ lớn nhất (all-True trong valid_mask) theo trục, tùy chọn chứa trọn ROI."""
    if not isinstance(valid_mask, np.ndarray) or valid_mask.ndim != 2 or valid_mask.dtype != np.bool_:
        raise ValueError("valid_mask phải là mảng numpy.ndarray 2D kiểu bool")
    if not (isinstance(min_side, int) and not isinstance(min_side, bool) and min_side >= 1):
        raise ValueError(f"min_side phải là số nguyên >= 1, nhận được {min_side!r}")

    h, w = valid_mask.shape

    if roi_xyxy_in_crop is not None:
        if len(roi_xyxy_in_crop) != 4:
            raise ValueError(f"roi_xyxy_in_crop phải có 4 số nguyên, nhận được {roi_xyxy_in_crop!r}")
        rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy_in_crop]
        if not (0 <= rx0 < rx1 <= w and 0 <= ry0 < ry1 <= h):
            raise ValueError(f"roi_xyxy_in_crop={roi_xyxy_in_crop!r} nằm ngoài biên ảnh {(h, w)}")

    if bool(valid_mask.all()):
        return (0, 0, w, h) if min(h, w) >= min_side else None

    if roi_xyxy_in_crop is not None:
        rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy_in_crop]
        if not bool(valid_mask[ry0:ry1, rx0:rx1].all()):
            return None

        y_min = ry0
        while y_min > 0 and bool(valid_mask[y_min - 1, rx0:rx1].all()):
            y_min -= 1
        y_max = ry1
        while y_max < h and bool(valid_mask[y_max, rx0:rx1].all()):
            y_max += 1

        left_reach: dict[int, int] = {}
        right_reach: dict[int, int] = {}
        for y in range(y_min, y_max):
            xl = rx0
            while xl > 0 and bool(valid_mask[y, xl - 1]):
                xl -= 1
            xr = rx1
            while xr < w and bool(valid_mask[y, xr]):
                xr += 1
            left_reach[y] = xl
            right_reach[y] = xr

        base_l = max(left_reach[y] for y in range(ry0, ry1))
        base_r = min(right_reach[y] for y in range(ry0, ry1))

        y0_vals = np.arange(ry0, y_min - 1, -1, dtype=np.int64)
        l_up = np.empty(len(y0_vals), dtype=np.int64)
        r_up = np.empty(len(y0_vals), dtype=np.int64)
        cur_l, cur_r = base_l, base_r
        l_up[0], r_up[0] = cur_l, cur_r
        for idx in range(1, len(y0_vals)):
            y = int(y0_vals[idx])
            cur_l = max(cur_l, left_reach[y])
            cur_r = min(cur_r, right_reach[y])
            l_up[idx], r_up[idx] = cur_l, cur_r

        y1_vals = np.arange(ry1, y_max + 1, dtype=np.int64)
        l_dn = np.empty(len(y1_vals), dtype=np.int64)
        r_dn = np.empty(len(y1_vals), dtype=np.int64)
        cur_l, cur_r = base_l, base_r
        l_dn[0], r_dn[0] = cur_l, cur_r
        for idx in range(1, len(y1_vals)):
            y_added = int(y1_vals[idx]) - 1
            cur_l = max(cur_l, left_reach[y_added])
            cur_r = min(cur_r, right_reach[y_added])
            l_dn[idx], r_dn[idx] = cur_l, cur_r

        x0_mat = np.maximum(l_up[:, None], l_dn[None, :])
        x1_mat = np.minimum(r_up[:, None], r_dn[None, :])
        rect_w = x1_mat - x0_mat
        rect_h = y1_vals[None, :] - y0_vals[:, None]
        ok = (rect_w >= min_side) & (rect_h >= min_side) & (x0_mat <= rx0) & (x1_mat >= rx1)
        if not bool(ok.any()):
            return None

        areas = np.where(ok, rect_w * rect_h, -1)
        best_i, best_j = np.unravel_index(int(np.argmax(areas)), areas.shape)
        return (
            int(x0_mat[best_i, best_j]),
            int(y0_vals[best_i]),
            int(x1_mat[best_i, best_j]),
            int(y1_vals[best_j]),
        )

    heights = np.zeros(w, dtype=np.int64)
    best_area = 0
    best_rect: tuple[int, int, int, int] | None = None
    for y in range(h):
        row = valid_mask[y]
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for x in range(w + 1):
            cur_h = int(heights[x]) if x < w else 0
            start = x
            while stack and stack[-1][1] > cur_h:
                idx, height = stack.pop()
                rect_w = x - idx
                if height >= min_side and rect_w >= min_side:
                    area = rect_w * height
                    if area > best_area:
                        best_area = area
                        best_rect = (idx, y - height + 1, x, y + 1)
                start = idx
            if not stack or stack[-1][1] < cur_h:
                stack.append((start, cur_h))
    return best_rect


def compute_ssim_on_valid(
    clean_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    valid_mask: np.ndarray,
    roi_xyxy_in_crop: list[int] | tuple[int, int, int, int] | None = None,
    require_locked_size: bool = True,
) -> dict[str, Any]:
    """Tính SSIM trên hình chữ nhật hợp lệ lớn nhất (chứa trọn ROI nếu được cung cấp)."""
    _validate_rgb_crop(clean_rgb, "clean_rgb", require_locked_size=require_locked_size)
    _validate_rgb_crop(pred_rgb, "pred_rgb", require_locked_size=require_locked_size)
    if clean_rgb.shape != pred_rgb.shape:
        raise ValueError(f"Kích thước không khớp: clean_rgb={clean_rgb.shape} vs pred_rgb={pred_rgb.shape}")
    if float(clean_rgb.min()) < 0.0 or float(clean_rgb.max()) > 1.0:
        raise ValueError("Giá trị của clean_rgb phải nằm trong đoạn [0.0, 1.0]")
    _validate_valid_mask(valid_mask, clean_rgb.shape[:2])

    rect = find_largest_valid_rect(
        valid_mask,
        roi_xyxy_in_crop=roi_xyxy_in_crop,
        min_side=SSIM_PARAMS["win_size"],
    )
    if rect is None:
        return {
            "ssim": None,
            "ssim_rect": None,
            "ssim_full_crop": False,
        }

    x0, y0, x1, y1 = rect
    pred_clipped = np.clip(pred_rgb, 0.0, 1.0)
    clean_sub = clean_rgb[y0:y1, x0:x1]
    pred_sub = pred_clipped[y0:y1, x0:x1]
    score = float(skimage_ssim(clean_sub, pred_sub, **SSIM_PARAMS))
    h, w = clean_rgb.shape[:2]
    return {
        "ssim": score,
        "ssim_rect": [x0, y0, x1, y1],
        "ssim_full_crop": rect == (0, 0, w, h),
    }


def compute_pixel_metrics(
    clean_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    valid_mask: np.ndarray,
    roi_xyxy_in_crop: list[int] | tuple[int, int, int, int] | None = None,
    pixel_eligible: bool = True,
    require_locked_size: bool = True,
) -> dict[str, Any]:
    """Tính MSE/PSNR trên mặt nạ V và SSIM trên hình chữ nhật hợp lệ theo đúng cùng tập mẫu số N_pixel."""
    _validate_rgb_crop(clean_rgb, "clean_rgb", require_locked_size=require_locked_size)
    _validate_rgb_crop(pred_rgb, "pred_rgb", require_locked_size=require_locked_size)
    if clean_rgb.shape != pred_rgb.shape:
        raise ValueError(f"Kích thước không khớp: clean_rgb={clean_rgb.shape} vs pred_rgb={pred_rgb.shape}")
    _validate_valid_mask(valid_mask, clean_rgb.shape[:2])

    valid_px_count = int(valid_mask.sum())
    if not pixel_eligible:
        return {
            "pixel_computed": False,
            "valid_px_count": valid_px_count,
            "mse": None,
            "psnr": None,
            "psnr_is_inf": False,
            "ssim": None,
            "ssim_rect": None,
            "ssim_full_crop": False,
            "skip_reason": "pixel_ineligible",
        }
    if valid_px_count == 0:
        return {
            "pixel_computed": False,
            "valid_px_count": 0,
            "mse": None,
            "psnr": None,
            "psnr_is_inf": False,
            "ssim": None,
            "ssim_rect": None,
            "ssim_full_crop": False,
            "skip_reason": "empty_valid_mask",
        }

    ssim_res = compute_ssim_on_valid(
        clean_rgb,
        pred_rgb,
        valid_mask,
        roi_xyxy_in_crop=roi_xyxy_in_crop,
        require_locked_size=require_locked_size,
    )
    if ssim_res["ssim"] is None:
        return {
            "pixel_computed": False,
            "valid_px_count": valid_px_count,
            "mse": None,
            "psnr": None,
            "psnr_is_inf": False,
            "ssim": None,
            "ssim_rect": None,
            "ssim_full_crop": False,
            "skip_reason": "no_valid_ssim_rect",
        }

    psnr_res = compute_masked_mse_psnr(
        clean_rgb,
        pred_rgb,
        valid_mask,
        require_locked_size=require_locked_size,
    )
    return {
        "pixel_computed": True,
        "valid_px_count": psnr_res["valid_px_count"],
        "mse": psnr_res["mse"],
        "psnr": psnr_res["psnr"],
        "psnr_is_inf": psnr_res["psnr_is_inf"],
        "ssim": ssim_res["ssim"],
        "ssim_rect": ssim_res["ssim_rect"],
        "ssim_full_crop": ssim_res["ssim_full_crop"],
        "skip_reason": None,
    }


def compute_cer(pred_text: str, ref_text: str) -> dict[str, Any]:
    """Tính khoảng cách chỉnh sửa ký tự (S, D, I, CER) trên chuỗi Unicode đã chuẩn hóa NFC."""
    ref_norm = normalize_cer_text(ref_text)
    pred_norm = normalize_cer_text(pred_text)
    ref_len = len(ref_norm)
    pred_len = len(pred_norm)

    if ref_len == 0:
        return {
            "eligible": False,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "edits": 0,
            "ref_len": 0,
            "cer": None,
        }

    dp = [[0] * (pred_len + 1) for _ in range(ref_len + 1)]
    op = [[0] * (pred_len + 1) for _ in range(ref_len + 1)]  # 0=khớp/thay thế, 1=xóa, 2=chèn
    for i in range(1, ref_len + 1):
        dp[i][0] = i
        op[i][0] = 1
    for j in range(1, pred_len + 1):
        dp[0][j] = j
        op[0][j] = 2

    for i in range(1, ref_len + 1):
        r_ch = ref_norm[i - 1]
        for j in range(1, pred_len + 1):
            p_ch = pred_norm[j - 1]
            sub_cost = dp[i - 1][j - 1] + (0 if r_ch == p_ch else 1)
            del_cost = dp[i - 1][j] + 1
            ins_cost = dp[i][j - 1] + 1
            if sub_cost <= del_cost and sub_cost <= ins_cost:
                dp[i][j] = sub_cost
                op[i][j] = 0
            elif del_cost <= ins_cost:
                dp[i][j] = del_cost
                op[i][j] = 1
            else:
                dp[i][j] = ins_cost
                op[i][j] = 2

    subs = dels = ins = 0
    i, j = ref_len, pred_len
    while i > 0 or j > 0:
        move = op[i][j]
        if move == 0 and i > 0 and j > 0:
            if ref_norm[i - 1] != pred_norm[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif move == 1 and i > 0:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    edits = subs + dels + ins
    return {
        "eligible": True,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "edits": edits,
        "ref_len": ref_len,
        "cer": float(edits / ref_len),
    }


def aggregate_cer(cer_items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Tổng hợp CER toàn tập = tổng(S + D + I) / tổng(N) trên các dòng hợp lệ."""
    total_s = total_d = total_i = total_edits = total_ref = n_lines = 0
    for item in cer_items:
        if not item.get("eligible") or int(item.get("ref_len", 0)) <= 0:
            continue
        n_lines += 1
        total_s += int(item["substitutions"])
        total_d += int(item["deletions"])
        total_i += int(item["insertions"])
        total_edits += int(item["edits"])
        total_ref += int(item["ref_len"])
    return {
        "n_lines": n_lines,
        "substitutions": total_s,
        "deletions": total_d,
        "insertions": total_i,
        "edits": total_edits,
        "ref_len": total_ref,
        "cer": float(total_edits / total_ref) if total_ref > 0 else None,
    }


def attach_u_transitions(per_sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trả về bản sao của per_sample_rows đã gắn thêm u_correct và transition_from_u theo U."""
    u_correct_by_sid: dict[str, int] = {}
    for row in per_sample_rows:
        if row.get("method") != "U":
            continue
        if not _to_bool(row["reading_eligible"]):
            continue
        is_ok = _parse_optional_binary(row.get("is_correct"))
        if is_ok is not None:
            sid = str(row["sample_id"])
            u_correct_by_sid[sid] = is_ok

    updated: list[dict[str, Any]] = []
    for row in per_sample_rows:
        copy_row = dict(row)
        read_ok = _to_bool(copy_row["reading_eligible"])
        is_ok = _parse_optional_binary(copy_row.get("is_correct"))
        sid = str(copy_row["sample_id"])
        if read_ok and is_ok is not None and sid in u_correct_by_sid:
            u_ok = u_correct_by_sid[sid]
            copy_row["u_correct"] = u_ok
            copy_row["transition_from_u"] = classify_transition(u_ok, is_ok)
        else:
            copy_row["u_correct"] = ""
            copy_row["transition_from_u"] = ""
        updated.append(copy_row)
    return updated


def build_per_pair_rows(per_sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gom các dòng theo mẫu thành bảng per_pair_metrics, bắt buộc đủ cặp biến thể v0/v1."""
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in per_sample_rows:
        key = (str(row["eval_id"]), str(row["split"]), str(row["method"]), str(row["pair_id"]))
        variant = str(row["variant"])
        if variant not in ("v0", "v1"):
            raise ValueError(f"Biến thể không hợp lệ {variant!r} cho cặp {key}")
        if variant in grouped[key]:
            raise ValueError(f"Trùng biến thể {variant!r} cho cặp {key}")
        grouped[key][variant] = row

    pair_rows: list[dict[str, Any]] = []
    for (eval_id, split, method, pair_id), variants in grouped.items():
        if set(variants.keys()) != {"v0", "v1"}:
            missing = sorted({"v0", "v1"} - set(variants.keys()))
            raise ValueError(f"Cặp {pair_id} chưa đủ biến thể (method={method}, split={split}): thiếu {missing}")
        s0, s1 = variants["v0"], variants["v1"]
        for shared_key in ("source_family_id", "group", "subtype", "capture_batch"):
            if _normalize_optional_str(s0.get(shared_key)) != _normalize_optional_str(s1.get(shared_key)):
                raise ValueError(
                    f"Lệch metadata trong cặp {pair_id} ({method}) ở trường {shared_key}: "
                    f"{s0.get(shared_key)!r} != {s1.get(shared_key)!r}"
                )

        pair_read_elig = _to_bool(s0["reading_eligible"]) and _to_bool(s1["reading_eligible"])
        v0_ok = _parse_optional_binary(s0.get("is_correct")) if _to_bool(s0["reading_eligible"]) else None
        v1_ok = _parse_optional_binary(s1.get("is_correct")) if _to_bool(s1["reading_eligible"]) else None
        if pair_read_elig and v0_ok is not None and v1_ok is not None:
            pair_ok: int | str = int(v0_ok == 1 and v1_ok == 1)
        else:
            pair_ok = ""

        pair_row = {
            "eval_id": eval_id,
            "split": split,
            "method": method,
            "pair_id": pair_id,
            "source_family_id": s0["source_family_id"],
            "group": s0["group"],
            "subtype": _normalize_optional_str(s0.get("subtype")),
            "capture_batch": s0["capture_batch"],
            "pair_reading_eligible": pair_read_elig,
            "v0_correct": v0_ok if v0_ok is not None else "",
            "v1_correct": v1_ok if v1_ok is not None else "",
            "pair_correct": pair_ok,
        }
        pair_rows.append({col: pair_row[col] for col in PER_PAIR_METRICS_COLUMNS})

    return pair_rows


def _is_row_in_criterion(row: dict[str, Any], criterion: str) -> bool:
    if criterion == "pixel":
        if not _to_bool(row["pixel_eligible"]):
            return False
        mse = _parse_optional_float(row.get("mse"))
        ssim_val = _parse_optional_float(row.get("ssim"))
        return mse is not None and math.isfinite(mse) and ssim_val is not None and math.isfinite(ssim_val)
    if criterion == "reading":
        if not _to_bool(row["reading_eligible"]):
            return False
        return _parse_optional_binary(row.get("is_correct")) is not None
    if criterion == "harm":
        if not _to_bool(row["reading_eligible"]):
            return False
        return _parse_optional_binary(row.get("is_correct")) is not None and _parse_optional_binary(row.get("u_correct")) == 1
    raise ValueError(f"Tiêu chí mẫu số chung không hợp lệ {criterion!r}; chỉ nhận 'pixel', 'reading', hoặc 'harm'")


def compute_common_support(
    per_sample_rows: list[dict[str, Any]],
    methods: Iterable[str] | None = None,
    criterion: str = "pixel",
) -> dict[str, Any]:
    """Tìm tập giao sample_id hợp lệ chung giữa các phương pháp để đảm bảo so sánh cùng mẫu số."""
    method_list = list(dict.fromkeys(methods)) if methods is not None else list(dict.fromkeys(str(r["method"]) for r in per_sample_rows))
    if not method_list:
        raise ValueError("Không có phương pháp nào để tính tập mẫu số chung")

    by_method: dict[str, set[str]] = {m: set() for m in method_list}
    for row in per_sample_rows:
        m = str(row["method"])
        if m in by_method and _is_row_in_criterion(row, criterion):
            by_method[m].add(str(row["sample_id"]))

    sets = list(by_method.values())
    common = sorted(set.intersection(*sets)) if sets else []
    per_method_counts = {m: len(by_method[m]) for m in method_list}
    all_equal = all(by_method[m] == by_method[method_list[0]] for m in method_list)
    return {
        "criterion": criterion,
        "methods": method_list,
        "common_sample_ids": common,
        "common_count": len(common),
        "per_method_counts": per_method_counts,
        "all_equal": all_equal,
    }


def compute_pair_common_support(
    per_pair_rows: list[dict[str, Any]],
    methods: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Tìm tập giao pair_id hợp lệ chung giữa các phương pháp cho chỉ số PairAcc."""
    method_list = (
        list(dict.fromkeys(methods))
        if methods is not None
        else list(dict.fromkeys(str(r["method"]) for r in per_pair_rows))
    )
    if not method_list:
        raise ValueError("Không có phương pháp nào để tính tập mẫu số chung cấp cặp")

    by_method: dict[str, set[str]] = {m: set() for m in method_list}
    for pr in per_pair_rows:
        m = str(pr["method"])
        if m in by_method and _to_bool(pr["pair_reading_eligible"]):
            if _parse_optional_binary(pr.get("pair_correct")) in (0, 1):
                by_method[m].add(str(pr["pair_id"]))

    sets = list(by_method.values())
    common = sorted(set.intersection(*sets)) if sets else []
    per_method_counts = {m: len(by_method[m]) for m in method_list}
    all_equal = all(by_method[m] == by_method[method_list[0]] for m in method_list)
    return {
        "criterion": "pair",
        "methods": method_list,
        "common_pair_ids": common,
        "common_count": len(common),
        "per_method_counts": per_method_counts,
        "all_equal": all_equal,
    }


def aggregate_common_support_metrics(
    per_sample_rows: list[dict[str, Any]],
    per_pair_rows: list[dict[str, Any]] | None = None,
    methods: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Tổng hợp lại từng chỉ số trên đúng tập giao hợp lệ chung (Common Support) giữa các phương pháp."""
    if per_pair_rows is None:
        per_pair_rows = build_per_pair_rows(per_sample_rows)

    method_list = (
        list(dict.fromkeys(methods))
        if methods is not None
        else list(dict.fromkeys(str(r["method"]) for r in per_sample_rows))
    )
    if not method_list:
        return {}

    cs_pixel = set(compute_common_support(per_sample_rows, methods=method_list, criterion="pixel")["common_sample_ids"])
    cs_read = set(compute_common_support(per_sample_rows, methods=method_list, criterion="reading")["common_sample_ids"])
    cs_harm = set(compute_common_support(per_sample_rows, methods=method_list, criterion="harm")["common_sample_ids"])
    cs_pair = set(compute_pair_common_support(per_pair_rows, methods=method_list)["common_pair_ids"])

    samples_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_sample_rows:
        samples_by_method[str(row["method"])].append(row)

    pairs_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_pair_rows:
        pairs_by_method[str(row["method"])].append(row)

    out: dict[str, dict[str, Any]] = {}
    for method in method_list:
        finite_psnrs: list[float] = []
        ssim_vals: list[float] = []
        n_pixel = 0
        psnr_inf_count = 0

        n_read = 0
        acc_target_num = 0
        n_harm = 0
        harm_num = 0
        transitions = {t: 0 for t in VALID_TRANSITIONS}

        for row in samples_by_method.get(method, []):
            sid = str(row["sample_id"])
            if sid in cs_pixel and _to_bool(row["pixel_eligible"]):
                mse_val = _parse_optional_float(row.get("mse"))
                psnr_val = _parse_optional_float(row.get("psnr"))
                ssim_val = _parse_optional_float(row.get("ssim"))
                if mse_val is not None and math.isfinite(mse_val) and ssim_val is not None and math.isfinite(ssim_val):
                    n_pixel += 1
                    ssim_vals.append(ssim_val)
                    if psnr_val is not None and math.isinf(psnr_val) and psnr_val > 0:
                        psnr_inf_count += 1
                    elif psnr_val is not None and math.isfinite(psnr_val):
                        finite_psnrs.append(psnr_val)

            if _to_bool(row["reading_eligible"]):
                is_ok = _parse_optional_binary(row.get("is_correct"))
                if is_ok is not None:
                    if sid in cs_read:
                        n_read += 1
                        acc_target_num += is_ok
                    if sid in cs_harm:
                        u_ok = _parse_optional_binary(row.get("u_correct"))
                        if u_ok == 1:
                            n_harm += 1
                            if is_ok == 0:
                                harm_num += 1
                            trans = _normalize_optional_str(row.get("transition_from_u"))
                            if not trans:
                                trans = classify_transition(u_ok, is_ok)
                            if trans in transitions:
                                transitions[trans] += 1

        n_pair = 0
        pair_acc_num = 0
        for row in pairs_by_method.get(method, []):
            pid = str(row["pair_id"])
            if pid in cs_pair and _to_bool(row["pair_reading_eligible"]):
                pair_ok = _parse_optional_binary(row.get("pair_correct"))
                if pair_ok is not None:
                    n_pair += 1
                    pair_acc_num += pair_ok

        psnr_mean = float(statistics.fmean(finite_psnrs)) if finite_psnrs else None
        ssim_mean = float(statistics.fmean(ssim_vals)) if ssim_vals else None
        acc_target_pct = float(100.0 * acc_target_num / n_read) if n_read > 0 else None
        pair_acc_pct = float(100.0 * pair_acc_num / n_pair) if n_pair > 0 else None
        if n_harm > 0:
            harm_rate_pct: float | str | None = float(100.0 * harm_num / n_harm)
        elif n_read > 0:
            harm_rate_pct = "N/A"
        else:
            harm_rate_pct = None

        out[method] = {
            "method": method,
            "n_pixel": n_pixel,
            "n_read": n_read,
            "n_pair": n_pair,
            "n_harm": n_harm,
            "psnr_mean": psnr_mean,
            "psnr_inf_count": psnr_inf_count,
            "ssim_mean": ssim_mean,
            "acc_target_num": acc_target_num,
            "acc_target_pct": acc_target_pct,
            "pair_acc_num": pair_acc_num,
            "pair_acc_pct": pair_acc_pct,
            "harm_rate_pct": harm_rate_pct,
            "harm_num": harm_num,
            "harm_den": n_harm,
            "transitions": transitions,
        }

    return out


def aggregate_method_metrics(
    per_sample_rows: list[dict[str, Any]],
    per_pair_rows: list[dict[str, Any]] | None = None,
    methods: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Tổng hợp chỉ số theo từng phương pháp, tách độc lập 4 mẫu số N_pixel, N_read, N_pair và N_harm."""
    if per_pair_rows is None:
        per_pair_rows = build_per_pair_rows(per_sample_rows)

    present_methods = list(dict.fromkeys(str(r["method"]) for r in per_sample_rows))
    if methods is None:
        ordered = [m for m in VALID_METHODS if m in present_methods]
        for m in present_methods:
            if m not in ordered:
                ordered.append(m)
        method_list = ordered
    else:
        method_list = list(dict.fromkeys(methods))

    samples_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_sample_rows:
        samples_by_method[str(row["method"])].append(row)

    pairs_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_pair_rows:
        pairs_by_method[str(row["method"])].append(row)

    summaries: dict[str, dict[str, Any]] = {}
    for method in method_list:
        s_rows = samples_by_method.get(method, [])
        p_rows = pairs_by_method.get(method, [])

        finite_psnrs: list[float] = []
        ssim_vals: list[float] = []
        n_pixel = 0
        psnr_inf_count = 0

        n_read = 0
        acc_target_num = 0
        n_harm = 0
        harm_num = 0
        transitions = {t: 0 for t in VALID_TRANSITIONS}

        for row in s_rows:
            if _to_bool(row["pixel_eligible"]):
                mse_val = _parse_optional_float(row.get("mse"))
                psnr_val = _parse_optional_float(row.get("psnr"))
                ssim_val = _parse_optional_float(row.get("ssim"))
                if mse_val is not None and math.isfinite(mse_val) and ssim_val is not None and math.isfinite(ssim_val):
                    n_pixel += 1
                    ssim_vals.append(ssim_val)
                    if psnr_val is not None and math.isinf(psnr_val) and psnr_val > 0:
                        psnr_inf_count += 1
                    elif psnr_val is not None and math.isfinite(psnr_val):
                        finite_psnrs.append(psnr_val)

            if _to_bool(row["reading_eligible"]):
                is_ok = _parse_optional_binary(row.get("is_correct"))
                if is_ok is not None:
                    n_read += 1
                    acc_target_num += is_ok
                    u_ok = _parse_optional_binary(row.get("u_correct"))
                    if u_ok is not None:
                        trans = _normalize_optional_str(row.get("transition_from_u"))
                        if not trans:
                            trans = classify_transition(u_ok, is_ok)
                        if trans in transitions:
                            transitions[trans] += 1
                        if u_ok == 1:
                            n_harm += 1
                            if is_ok == 0:
                                harm_num += 1

        n_pair = 0
        pair_acc_num = 0
        for row in p_rows:
            if _to_bool(row["pair_reading_eligible"]):
                pair_ok = _parse_optional_binary(row.get("pair_correct"))
                if pair_ok is not None:
                    n_pair += 1
                    pair_acc_num += pair_ok

        psnr_mean = float(statistics.fmean(finite_psnrs)) if finite_psnrs else None
        ssim_mean = float(statistics.fmean(ssim_vals)) if ssim_vals else None
        acc_target_pct = float(100.0 * acc_target_num / n_read) if n_read > 0 else None
        pair_acc_pct = float(100.0 * pair_acc_num / n_pair) if n_pair > 0 else None
        if n_harm > 0:
            harm_rate_pct: float | str | None = float(100.0 * harm_num / n_harm)
        elif n_read > 0:
            harm_rate_pct = "N/A"
        else:
            harm_rate_pct = None

        summaries[method] = {
            "method": method,
            "n_pixel": n_pixel,
            "n_read": n_read,
            "n_pair": n_pair,
            "n_harm": n_harm,
            "psnr_mean": psnr_mean,
            "psnr_inf_count": psnr_inf_count,
            "ssim_mean": ssim_mean,
            "acc_target_num": acc_target_num,
            "acc_target_pct": acc_target_pct,
            "pair_acc_num": pair_acc_num,
            "pair_acc_pct": pair_acc_pct,
            "harm_rate_pct": harm_rate_pct,
            "harm_num": harm_num,
            "harm_den": n_harm,
            "transitions": transitions,
        }

    return summaries


def build_summary_table_rows(method_summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Định dạng từ điển tổng hợp theo phương pháp thành các dòng CSV khớp SUMMARY_TABLE_COLUMNS."""
    rows: list[dict[str, Any]] = []
    for entry in method_summaries.values():
        row: dict[str, Any] = {}
        for col in SUMMARY_TABLE_COLUMNS:
            val = entry.get(col)
            row[col] = "" if val is None else val
        rows.append(row)
    return rows


def _extract_family_arrays(
    family_a: dict[str, tuple[float, float] | float],
    family_b: dict[str, tuple[float, float] | float],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    common_ids = sorted(set(family_a.keys()) & set(family_b.keys()))
    kept_ids: list[str] = []
    num_a: list[float] = []
    den_a: list[float] = []
    num_b: list[float] = []
    den_b: list[float] = []

    def _unpack(val: tuple[float, float] | float) -> tuple[float, float]:
        if isinstance(val, tuple):
            return float(val[0]), float(val[1])
        return float(val), 1.0

    for fid in common_ids:
        na, da = _unpack(family_a[fid])
        nb, db = _unpack(family_b[fid])
        if da > 0.0 and db > 0.0:
            kept_ids.append(fid)
            num_a.append(na)
            den_a.append(da)
            num_b.append(nb)
            den_b.append(db)

    if not kept_ids:
        raise ValueError("Không có source_family_id chung nào có mẫu số dương để tính Bootstrap CI")

    return (
        kept_ids,
        np.asarray(num_a, dtype=np.float64),
        np.asarray(den_a, dtype=np.float64),
        np.asarray(num_b, dtype=np.float64),
        np.asarray(den_b, dtype=np.float64),
    )


def compute_paired_bootstrap_ci(
    family_a: dict[str, tuple[float, float] | float],
    family_b: dict[str, tuple[float, float] | float],
    resamples: int = BOOTSTRAP_CONFIG["resamples"],
    seed: int = BOOTSTRAP_CONFIG["seed"],
    ci: float = BOOTSTRAP_CONFIG["ci"],
    scale: float = 100.0,
) -> dict[str, Any]:
    """Tính khoảng tin cậy 95% Paired Bootstrap của chênh lệch (A - B) gom cụm theo source_family_id."""
    if not (isinstance(resamples, int) and not isinstance(resamples, bool) and resamples >= 1):
        raise ValueError(f"resamples phải là số nguyên >= 1, nhận được {resamples!r}")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci phải nằm trong khoảng (0, 1), nhận được {ci!r}")

    kept_ids, num_a, den_a, num_b, den_b = _extract_family_arrays(family_a, family_b)
    n_families = len(kept_ids)

    rate_a = float(num_a.sum() / den_a.sum())
    rate_b = float(num_b.sum() / den_b.sum())
    delta_point = (rate_a - rate_b) * float(scale)

    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(resamples, 2_000_000 // max(1, n_families)))
    deltas_chunks: list[np.ndarray] = []
    remaining = resamples
    while remaining > 0:
        cur_b = min(remaining, chunk_size)
        idx = rng.integers(0, n_families, size=(cur_b, n_families))
        ra_boot = num_a[idx].sum(axis=1) / den_a[idx].sum(axis=1)
        rb_boot = num_b[idx].sum(axis=1) / den_b[idx].sum(axis=1)
        deltas_chunks.append((ra_boot - rb_boot) * float(scale))
        remaining -= cur_b

    deltas = np.concatenate(deltas_chunks, axis=0)
    alpha = (1.0 - float(ci)) / 2.0
    ci_low, ci_high = np.quantile(deltas, [alpha, 1.0 - alpha])

    return {
        "unit": BOOTSTRAP_CONFIG["unit"],
        "n_families": n_families,
        "rate_a": float(rate_a * scale),
        "rate_b": float(rate_b * scale),
        "delta_point": float(delta_point),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_level": float(ci),
        "resamples": int(resamples),
        "seed": int(seed),
    }


def rank_methods_val40(method_summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Xếp hạng các phương pháp trên Val40 theo thứ tự ưu tiên ở Mục 7.1 của EVAL_PROTOCOL_V1."""

    def _sort_key(item: tuple[str, dict[str, Any]]) -> tuple[float, float, int, float, float, float, str]:
        method, s = item
        acc = -1.0 if s.get("acc_target_pct") is None else float(s["acc_target_pct"])
        psnr_raw = s.get("psnr_mean")
        psnr_inf_cnt = int(s.get("psnr_inf_count", 0))
        if psnr_raw is not None:
            psnr_score = float(psnr_raw)
        elif psnr_inf_cnt > 0:
            psnr_score = math.inf
        else:
            psnr_score = -1e9
        pair_acc = -1.0 if s.get("pair_acc_pct") is None else float(s["pair_acc_pct"])
        harm_raw = s.get("harm_rate_pct")
        harm_score = (
            float(harm_raw)
            if isinstance(harm_raw, (int, float)) and not isinstance(harm_raw, bool)
            else math.inf
        )
        ssim_raw = s.get("ssim_mean")
        ssim_score = -1.0 if ssim_raw is None else float(ssim_raw)
        # Đảo dấu các tiêu chí lấy lớn hơn (Acc, PSNR, psnr_inf_count, PairAcc, SSIM); giữ nguyên HarmRate; cuối cùng theo tên phương pháp.
        return (-acc, -psnr_score, -psnr_inf_cnt, -pair_acc, harm_score, -ssim_score, method)

    ranked: list[dict[str, Any]] = []
    for idx, (method, s) in enumerate(sorted(method_summaries.items(), key=_sort_key), start=1):
        ranked.append(
            {
                "rank": idx,
                "method": method,
                "acc_target_pct": s.get("acc_target_pct"),
                "psnr_mean": s.get("psnr_mean"),
                "psnr_inf_count": s.get("psnr_inf_count", 0),
                "pair_acc_pct": s.get("pair_acc_pct"),
                "harm_rate_pct": s.get("harm_rate_pct"),
                "ssim_mean": s.get("ssim_mean"),
                "n_pixel": s.get("n_pixel", 0),
                "n_read": s.get("n_read", 0),
                "n_pair": s.get("n_pair", 0),
                "n_harm": s.get("n_harm", 0),
            }
        )
    return ranked


def compute_subgroup_summary(
    per_sample_rows: list[dict[str, Any]],
    per_pair_rows: list[dict[str, Any]] | None = None,
    subgroup_fields: Iterable[str] = ("group", "subtype", "capture_batch", "marker_count"),
    sample_meta_by_sid: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Tính bảng phân tách chỉ số theo phân nhóm (RQ3) trên các trường metadata yêu cầu."""
    if per_pair_rows is None:
        per_pair_rows = build_per_pair_rows(per_sample_rows)

    out: dict[str, Any] = {}
    for field in subgroup_fields:
        sample_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pair_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for row in per_sample_rows:
            if field in row:
                raw_val = row.get(field)
            elif sample_meta_by_sid is not None:
                raw_val = sample_meta_by_sid.get(str(row["sample_id"]), {}).get(field)
            else:
                raw_val = None
            val_str = _normalize_optional_str(raw_val)
            if val_str != "":
                sample_buckets[val_str].append(row)

        for row in per_pair_rows:
            if field in row:
                val_str = _normalize_optional_str(row.get(field))
                if val_str != "":
                    pair_buckets[val_str].append(row)

        field_summary: dict[str, Any] = {}
        for bucket_key in sorted(sample_buckets.keys()):
            s_sub = sample_buckets[bucket_key]
            if field in PER_PAIR_METRICS_COLUMNS:
                p_sub = pair_buckets.get(bucket_key, [])
            else:
                # Với trường chỉ có ở mức mẫu (vd: marker_count), chỉ giữ các cặp mà cả v0 và v1 cùng thuộc nhóm này.
                pair_method_counts: dict[tuple[str, str, str, str], int] = defaultdict(int)
                for sr in s_sub:
                    pair_method_counts[(str(sr["eval_id"]), str(sr["split"]), str(sr["method"]), str(sr["pair_id"]))] += 1
                valid_pair_keys = {k for k, cnt in pair_method_counts.items() if cnt == 2}
                p_sub = [
                    pr
                    for pr in per_pair_rows
                    if (str(pr["eval_id"]), str(pr["split"]), str(pr["method"]), str(pr["pair_id"])) in valid_pair_keys
                ]

            family_count = len({str(r["source_family_id"]) for r in s_sub})
            field_summary[bucket_key] = {
                "n_families": family_count,
                "methods": aggregate_method_metrics(s_sub, per_pair_rows=p_sub),
            }
        out[field] = field_summary
    return out


def _make_sample_row(
    method: str,
    pair_id: str,
    variant: str,
    family_id: str,
    group: str = "vi_tone",
    capture_batch: str = "B01",
    pixel_eligible: bool = True,
    reading_eligible: bool = True,
    mse: float | None = 0.01,
    psnr: float | None = 20.0,
    ssim: float | None = 0.9,
    is_correct: int | str | None = 1,
    marker_count: int = 4,
) -> dict[str, Any]:
    return {
        "eval_id": "selftest",
        "split": "val",
        "method": method,
        "sample_id": f"{pair_id}_{variant}",
        "pair_id": pair_id,
        "source_family_id": family_id,
        "variant": variant,
        "group": group,
        "subtype": "",
        "capture_batch": capture_batch,
        "marker_count": marker_count,
        "pixel_eligible": pixel_eligible,
        "reading_eligible": reading_eligible,
        "valid_px_count": 147456 if pixel_eligible else 0,
        "mse": "" if mse is None else mse,
        "psnr": "" if psnr is None else psnr,
        "ssim": "" if ssim is None else ssim,
        "gt_target": "canh",
        "pred_target_raw": "canh",
        "pred_target_norm": "canh",
        "is_correct": "" if is_correct is None else is_correct,
        "u_correct": "",
        "transition_from_u": "",
    }


def run_self_test() -> None:
    """Chạy bộ kiểm thử giải tích, ca biên V, tách 4 mẫu số, CER, Bootstrap CI và xếp hạng Val40."""
    # 1. Kiểm tra PSNR giải tích
    clean = np.full((384, 384, 3), 0.5, dtype=np.float32)
    pred = np.full((384, 384, 3), 0.5 + 10.0 / 255.0, dtype=np.float32)
    mask_all = np.ones((384, 384), dtype=bool)
    res_ana = compute_masked_mse_psnr(clean, pred, mask_all)
    expected_mse = float(np.mean((pred.astype(np.float64) - clean.astype(np.float64)) ** 2))
    expected_psnr = 10.0 * math.log10(1.0 / expected_mse)
    assert res_ana["valid_px_count"] == 384 * 384
    assert abs(res_ana["mse"] - expected_mse) < 1e-12
    assert abs(res_ana["psnr"] - expected_psnr) < 1e-9
    assert abs(res_ana["psnr"] - (10.0 * math.log10(255.0**2 / 100.0))) < 1e-4
    assert res_ana["psnr_is_inf"] is False

    # 2. Ca MSE == 0 -> PSNR = +inf
    res_inf = compute_pixel_metrics(clean, clean.copy(), mask_all, roi_xyxy_in_crop=[160, 160, 220, 200])
    assert res_inf["pixel_computed"] is True
    assert res_inf["mse"] == 0.0
    assert math.isinf(res_inf["psnr"]) and res_inf["psnr_is_inf"] is True
    assert abs(res_inf["ssim"] - 1.0) < 1e-12
    print("PASS kiểm tra MSE/PSNR giải tích (gồm +inf) & SSIM=1.0")

    # 3. Kiểm tra mặt nạ V: nhiễu cực đại ngoài vùng V không được làm đổi MSE/PSNR hay SSIM
    rng = np.random.default_rng(123)
    clean_tex = rng.uniform(0.2, 0.8, size=(384, 384, 3)).astype(np.float32)
    pred_tex = np.clip(clean_tex + 0.02, 0.0, 1.0).astype(np.float32)
    mask_center = np.zeros((384, 384), dtype=bool)
    mask_center[40:344, 40:344] = True
    roi_center = [150, 160, 230, 210]

    ref_pixel = compute_pixel_metrics(clean_tex, pred_tex, mask_center, roi_xyxy_in_crop=roi_center)
    clean_noisy_border = clean_tex.copy()
    pred_noisy_border = pred_tex.copy()
    clean_noisy_border[~mask_center] = 0.0
    pred_noisy_border[~mask_center] = 1.0
    masked_pixel = compute_pixel_metrics(clean_noisy_border, pred_noisy_border, mask_center, roi_xyxy_in_crop=roi_center)
    assert ref_pixel["pixel_computed"] is True
    assert masked_pixel["valid_px_count"] == 304 * 304
    assert masked_pixel["ssim_rect"] == [40, 40, 344, 344]
    assert masked_pixel["ssim_full_crop"] is False
    assert abs(ref_pixel["mse"] - masked_pixel["mse"]) < 1e-12
    assert abs(ref_pixel["psnr"] - masked_pixel["psnr"]) < 1e-12
    assert abs(ref_pixel["ssim"] - masked_pixel["ssim"]) < 1e-12

    # V cắt vào vùng ROI R -> loại khỏi mẫu số N_pixel
    mask_cut_roi = mask_center.copy()
    mask_cut_roi[170, 180] = False
    res_cut = compute_pixel_metrics(clean_tex, pred_tex, mask_cut_roi, roi_xyxy_in_crop=roi_center)
    assert res_cut["pixel_computed"] is False and res_cut["skip_reason"] == "no_valid_ssim_rect"
    assert res_cut["mse"] is None and res_cut["psnr"] is None and res_cut["ssim"] is None

    # Mặt nạ V khuyết góc (hình chữ L) nhưng vẫn chứa trọn ROI -> kiểm tra hình chữ nhật hợp lệ lớn nhất
    mask_l = mask_center.copy()
    mask_l[40:120, 260:344] = False
    rect_l = find_largest_valid_rect(mask_l, roi_xyxy_in_crop=roi_center)
    assert rect_l is not None
    rx0, ry0, rx1, ry1 = rect_l
    assert rx0 <= roi_center[0] and rx1 >= roi_center[2] and ry0 <= roi_center[1] and ry1 >= roi_center[3]
    assert bool(mask_l[ry0:ry1, rx0:rx1].all())
    print("PASS kiểm tra mặt nạ V (bất biến nhiễu biên, loại khi cắt ROI, tìm HCN lớn nhất)")

    # 4. Tách 4 mẫu số N_pixel, N_read, N_pair, N_harm + bảng chuyển trạng thái 2x2
    rows = [
        # Mốc U: 6 ảnh (5 reading_eligible: P1_v0=1, P1_v1=0, P2_v0=1, P2_v1=1, P3_v1=0; P3_v0 chỉ tính pixel)
        _make_sample_row("U", "VAL-001", "v0", "F1", pixel_eligible=True, reading_eligible=True, mse=0.01, psnr=20.0, ssim=0.80, is_correct=1),
        _make_sample_row("U", "VAL-001", "v1", "F1", pixel_eligible=True, reading_eligible=True, mse=0.01, psnr=20.0, ssim=0.80, is_correct=0),
        _make_sample_row("U", "VAL-002", "v0", "F2", pixel_eligible=False, reading_eligible=True, mse=None, psnr=None, ssim=None, is_correct=1),
        _make_sample_row("U", "VAL-002", "v1", "F2", pixel_eligible=True, reading_eligible=True, mse=0.02, psnr=17.0, ssim=0.70, is_correct=1),
        _make_sample_row("U", "VAL-003", "v0", "F3", pixel_eligible=True, reading_eligible=False, mse=0.01, psnr=20.0, ssim=0.80, is_correct=None),
        _make_sample_row("U", "VAL-003", "v1", "F3", pixel_eligible=True, reading_eligible=True, mse=0.0, psnr=math.inf, ssim=1.0, is_correct=0),
        # Phương pháp C: P1_v0=1 (Đúng->Đúng), P1_v1=1 (Sai->Đúng), P2_v0=0 (Đúng->Sai, Harm!), P2_v1=1 (Đúng->Đúng), P3_v0 không chấm đọc, P3_v1=0 (Sai->Sai)
        _make_sample_row("C", "VAL-001", "v0", "F1", pixel_eligible=True, reading_eligible=True, mse=0.005, psnr=23.0, ssim=0.90, is_correct=1),
        _make_sample_row("C", "VAL-001", "v1", "F1", pixel_eligible=True, reading_eligible=True, mse=0.005, psnr=23.0, ssim=0.90, is_correct=1),
        _make_sample_row("C", "VAL-002", "v0", "F2", pixel_eligible=False, reading_eligible=True, mse=None, psnr=None, ssim=None, is_correct=0),
        _make_sample_row("C", "VAL-002", "v1", "F2", pixel_eligible=True, reading_eligible=True, mse=0.005, psnr=23.0, ssim=0.90, is_correct=1),
        _make_sample_row("C", "VAL-003", "v0", "F3", pixel_eligible=True, reading_eligible=False, mse=0.005, psnr=23.0, ssim=0.90, is_correct=None),
        _make_sample_row("C", "VAL-003", "v1", "F3", pixel_eligible=True, reading_eligible=True, mse=0.0, psnr=math.inf, ssim=1.0, is_correct=0),
    ]
    rows_with_u = attach_u_transitions(rows)
    pair_rows = build_per_pair_rows(rows_with_u)
    summaries = aggregate_method_metrics(rows_with_u, per_pair_rows=pair_rows)

    sc = summaries["C"]
    assert sc["n_pixel"] == 5 and sc["psnr_inf_count"] == 1
    assert abs(sc["psnr_mean"] - 23.0) < 1e-12  # loại ca +inf khỏi trung bình hữu hạn
    assert abs(sc["ssim_mean"] - (4 * 0.9 + 1.0) / 5.0) < 1e-12
    assert sc["n_read"] == 5 and sc["acc_target_num"] == 3 and abs(sc["acc_target_pct"] - 60.0) < 1e-12
    assert sc["n_pair"] == 2 and sc["pair_acc_num"] == 1 and abs(sc["pair_acc_pct"] - 50.0) < 1e-12
    assert sc["n_harm"] == 3 and sc["harm_num"] == 1 and abs(sc["harm_rate_pct"] - (100.0 / 3.0)) < 1e-9
    assert sc["transitions"] == {
        "correct_to_correct": 2,
        "correct_to_wrong": 1,
        "wrong_to_correct": 1,
        "wrong_to_wrong": 1,
    }

    # N_harm == 0 -> "N/A"
    rows_no_harm = [
        _make_sample_row("U", "VAL-001", "v0", "F1", is_correct=0),
        _make_sample_row("U", "VAL-001", "v1", "F1", is_correct=0),
        _make_sample_row("B", "VAL-001", "v0", "F1", is_correct=1),
        _make_sample_row("B", "VAL-001", "v1", "F1", is_correct=0),
    ]
    sum_no_harm = aggregate_method_metrics(attach_u_transitions(rows_no_harm))
    assert sum_no_harm["B"]["n_harm"] == 0 and sum_no_harm["B"]["harm_rate_pct"] == "N/A"
    table_rows = build_summary_table_rows(sum_no_harm)
    assert list(table_rows[0].keys()) == list(SUMMARY_TABLE_COLUMNS)

    # Thiếu biến thể v1 phải báo ValueError
    try:
        build_per_pair_rows([rows[0]])
    except ValueError as exc:
        assert "thiếu ['v1']" in str(exc)
    else:
        raise AssertionError("Cặp thiếu biến thể nhưng không bị từ chối")

    # Kiểm tra tập mẫu số chung
    cs_pix = compute_common_support(rows_with_u, methods=["U", "C"], criterion="pixel")
    assert cs_pix["common_count"] == 5 and cs_pix["all_equal"] is True
    print("PASS tách 4 mẫu số (N_pixel/N_read/N_pair/N_harm), N_harm=0->N/A, bảng 2x2, kiểm đủ cặp")

    # 5. Kiểm tra CER & chuẩn hóa NFC
    cer_nfc = compute_cer("  ca\u0309nh  ", "cảnh")
    assert cer_nfc["eligible"] is True and cer_nfc["edits"] == 0 and cer_nfc["cer"] == 0.0
    cer_multiline = compute_cer("  a\u0301  b \r\n  c  ", "á  b\nc")
    assert cer_multiline["eligible"] is True and cer_multiline["edits"] == 0
    cer_sub = compute_cer("canh", "cảnh")
    assert cer_sub["substitutions"] == 1 and cer_sub["deletions"] == 0 and cer_sub["insertions"] == 0
    assert abs(cer_sub["cer"] - 0.25) < 1e-12
    cer_empty = compute_cer("abc", "   ")
    assert cer_empty["eligible"] is False and cer_empty["cer"] is None
    agg_c = aggregate_cer([cer_nfc, cer_sub, cer_empty])
    assert agg_c["n_lines"] == 2 and abs(agg_c["cer"] - (1.0 / 8.0)) < 1e-12
    print("PASS CER (NFC, S/D/I, tổng hợp toàn tập)")

    # 6. Kiểm tra tính tái lập và biên của Paired Bootstrap CI
    fam_a = {f"F{i:02d}": (2, 2) for i in range(10)}
    fam_b = {f"F{i:02d}": (1, 2) for i in range(10)}
    ci_const = compute_paired_bootstrap_ci(fam_a, fam_b, resamples=1000, seed=42)
    assert abs(ci_const["delta_point"] - 50.0) < 1e-12
    assert abs(ci_const["ci_low"] - 50.0) < 1e-12 and abs(ci_const["ci_high"] - 50.0) < 1e-12

    fam_var_a = {f"F{i:02d}": (2 if i % 2 == 0 else 1, 2) for i in range(20)}
    fam_var_b = {f"F{i:02d}": (1 if i % 3 == 0 else 0, 2) for i in range(20)}
    ci1 = compute_paired_bootstrap_ci(fam_var_a, fam_var_b, resamples=2000, seed=42)
    ci2 = compute_paired_bootstrap_ci(fam_var_a, fam_var_b, resamples=2000, seed=42)
    assert ci1 == ci2 and ci1["ci_low"] <= ci1["delta_point"] <= ci1["ci_high"]
    print("PASS Paired Bootstrap CI (tái lập theo seed & biên hợp lệ)")

    # 7. Kiểm tra thứ tự ưu tiên xếp hạng trên Val40 (Acc -> PSNR -> PairAcc -> HarmRate)
    cand = {
        "A": {"acc_target_pct": 90.0, "psnr_mean": 24.0, "pair_acc_pct": 85.0, "harm_rate_pct": 2.0, "ssim_mean": 0.90},
        "B": {"acc_target_pct": 90.0, "psnr_mean": 25.0, "pair_acc_pct": 80.0, "harm_rate_pct": 5.0, "ssim_mean": 0.89},
        "C": {"acc_target_pct": 90.0, "psnr_mean": 25.0, "pair_acc_pct": 85.0, "harm_rate_pct": 5.0, "ssim_mean": 0.91},
        "P": {"acc_target_pct": 85.0, "psnr_mean": 28.0, "pair_acc_pct": 80.0, "harm_rate_pct": 1.0, "ssim_mean": 0.95},
    }
    ranked = rank_methods_val40(cand)
    assert [r["method"] for r in ranked] == ["C", "B", "A", "P"]

    # 8. Kiểm tra tổng hợp phân nhóm RQ3 (gồm cả metadata ngoài per_sample_metrics.csv)
    assert classify_footprint_min_bin([12.0, 18.0]) == "<15px"
    assert classify_footprint_min_bin([25.0, 18.0]) == "15-25px"
    assert classify_footprint_min_bin([30.0, 25.0]) == ">=25px"
    assert classify_footprint_min_bin(None) == ""
    assert classify_bg_theme("dark_navy") == "dark"
    assert classify_bg_theme("light_paper") == "light"
    assert classify_bg_theme(None) == ""

    meta_by_sid = {
        "VAL-001_v0": {"font": "sans", "font_px": 20, "style_id": "light_paper", "bg_theme": "light", "footprint_min_bin": "<15px"},
        "VAL-001_v1": {"font": "sans", "font_px": 20, "style_id": "light_paper", "bg_theme": "light", "footprint_min_bin": "15-25px"},
        "VAL-002_v0": {"font": "mono", "font_px": 26, "style_id": "dark_navy", "bg_theme": "dark", "footprint_min_bin": ">=25px"},
        "VAL-002_v1": {"font": "mono", "font_px": 26, "style_id": "dark_navy", "bg_theme": "dark", "footprint_min_bin": ">=25px"},
        "VAL-003_v0": {"font": "sans", "font_px": 32, "style_id": "soft_blue", "bg_theme": "light", "footprint_min_bin": "15-25px"},
        "VAL-003_v1": {"font": "sans", "font_px": 32, "style_id": "soft_blue", "bg_theme": "light", "footprint_min_bin": "15-25px"},
    }
    sub = compute_subgroup_summary(
        rows_with_u,
        per_pair_rows=pair_rows,
        subgroup_fields=RQ3_EXTENDED_SUBGROUP_FIELDS,
        sample_meta_by_sid=meta_by_sid,
    )
    assert "vi_tone" in sub["group"] and sub["group"]["vi_tone"]["n_families"] == 3
    assert set(sub.keys()) == set(RQ3_EXTENDED_SUBGROUP_FIELDS)
    # VAL-001 có v0 (<15px) và v1 (15-25px) khác bin -> chỉ VAL-003 (cả 2 biến thể 15-25px) có pair reading
    assert sub["footprint_min_bin"]["<15px"]["methods"]["C"]["n_pair"] == 0
    assert sub["bg_theme"]["dark"]["n_families"] == 1

    # 9. Kiểm tra aggregate_common_support_metrics khi các phương pháp lệch N_read & rank tie-break psnr_inf_count
    uneven_rows = [
        _make_sample_row("U", "VAL-001", "v0", "F1", is_correct=1),
        _make_sample_row("U", "VAL-001", "v1", "F1", is_correct=1),
        _make_sample_row("B", "VAL-001", "v0", "F1", is_correct=1),
        _make_sample_row("B", "VAL-001", "v1", "F1", is_correct=1),
        _make_sample_row("G", "VAL-001", "v0", "F1", is_correct=0),
        _make_sample_row("G", "VAL-001", "v1", "F1", is_correct=None),
    ]
    uneven_u = attach_u_transitions(uneven_rows)
    uneven_pairs = build_per_pair_rows(uneven_u)
    cs_agg = aggregate_common_support_metrics(uneven_u, uneven_pairs, methods=("U", "B", "G"))
    assert cs_agg["B"]["n_read"] == 1 and cs_agg["B"]["n_pair"] == 0
    assert cs_agg["G"]["n_read"] == 1 and cs_agg["G"]["acc_target_pct"] == 0.0

    inf_tie = {
        "A": {"acc_target_pct": 100.0, "psnr_mean": 25.0, "psnr_inf_count": 0, "pair_acc_pct": 100.0, "harm_rate_pct": 0.0, "ssim_mean": 0.9},
        "B": {"acc_target_pct": 100.0, "psnr_mean": 25.0, "psnr_inf_count": 2, "pair_acc_pct": 100.0, "harm_rate_pct": 0.0, "ssim_mean": 0.9},
    }
    assert [r["method"] for r in rank_methods_val40(inf_tie)] == ["B", "A"]
    print("PASS xếp hạng ưu tiên Val40, tổng hợp phân nhóm RQ3 mở rộng & Common Support")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Chạy bộ kiểm thử đơn vị và ca biên cho module độ đo")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
