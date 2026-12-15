"""Dựng dải ảnh phóng to đồng bộ quanh vùng mục tiêu R phục vụ kiểm tay và đối chiếu QC."""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .blind_eval import (
    DEFAULT_CONTEXT_BOX_WH,
    DEFAULT_ZOOM_SCALE,
    compute_context_box_xyxy,
    make_target_context_crop,
)
from .io_contract import LOCKED_CROP_SIZE, VALID_METHODS, quantize_rgb_float_to_uint8


def _load_unicode_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Tải font TrueType hỗ trợ đầy đủ dấu tiếng Việt và ký hiệu toán học."""
    candidates: list[Path] = []
    try:
        import matplotlib

        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")
    except Exception:
        pass
    candidates.extend(
        [
            Path(r"C:\Windows\Fonts\segoeui.ttf"),
            Path(r"C:\Windows\Fonts\arial.ttf"),
        ]
    )
    for font_path in candidates:
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _to_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Chuẩn hóa mảng ảnh RGB (384x384x3) về uint8."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Ảnh phải là numpy.ndarray, nhận được {type(img).__name__}")
    expected_shape = (LOCKED_CROP_SIZE[1], LOCKED_CROP_SIZE[0], 3)
    if img.shape != expected_shape:
        raise ValueError(f"Ảnh phải có shape {expected_shape}, nhận được {img.shape}")
    if img.dtype == np.uint8:
        return img.copy()
    if np.issubdtype(img.dtype, np.floating):
        return quantize_rgb_float_to_uint8(img)
    raise ValueError(f"Kiểu dữ liệu ảnh không hỗ trợ: {img.dtype}; chỉ nhận uint8 hoặc float")


def _validate_mask_2d(mask: np.ndarray, name: str) -> np.ndarray:
    """Kiểm tra mặt nạ bool 2D kích thước 384x384."""
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"Mặt nạ {name} phải là numpy.ndarray, nhận được {type(mask).__name__}")
    expected_hw = (LOCKED_CROP_SIZE[1], LOCKED_CROP_SIZE[0])
    if mask.shape != expected_hw or mask.dtype != np.bool_:
        raise ValueError(f"Mặt nạ {name} phải có shape {expected_hw} và dtype bool, nhận được {mask.shape}/{mask.dtype}")
    return mask


def _blend_mask(canvas: np.ndarray, mask: np.ndarray, color_rgb: tuple[int, int, int], alpha: float) -> None:
    """Pha màu có độ trong suốt alpha lên các pixel True của mask ngay trên canvas float32."""
    if not bool(mask.any()):
        return
    color = np.asarray(color_rgb, dtype=np.float32)
    canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color


def build_rm_overlay(
    clean_rgb: np.ndarray,
    mask_r: np.ndarray,
    mask_m: np.ndarray,
    valid_mask: np.ndarray | None = None,
    roi_xyxy_in_crop: list[int] | tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Tạo ảnh RGB uint8 (384x384) chồng lớp vùng R (xanh), điểm khác biệt M (đỏ) và vùng biên không hợp lệ ~V."""
    clean_u8 = _to_rgb_uint8(clean_rgb)
    r_bool = _validate_mask_2d(mask_r, "R")
    m_bool = _validate_mask_2d(mask_m, "M")

    canvas = clean_u8.astype(np.float32)

    if valid_mask is not None:
        v_bool = _validate_mask_2d(valid_mask, "V")
        _blend_mask(canvas, ~v_bool, (220, 40, 180), alpha=0.45)

    _blend_mask(canvas, r_bool, (0, 170, 255), alpha=0.16)
    _blend_mask(canvas, m_bool, (255, 45, 45), alpha=0.60)

    out_u8 = np.rint(np.clip(canvas, 0.0, 255.0)).astype(np.uint8)

    if roi_xyxy_in_crop is not None:
        if len(roi_xyxy_in_crop) != 4:
            raise ValueError(f"roi_xyxy_in_crop phải có 4 phần tử, nhận được {roi_xyxy_in_crop!r}")
        rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy_in_crop]
        w, h = LOCKED_CROP_SIZE
        if not (0 <= rx0 < rx1 <= w and 0 <= ry0 < ry1 <= h):
            raise ValueError(f"roi_xyxy_in_crop={roi_xyxy_in_crop!r} nằm ngoài biên {(w, h)}")
        pil_tmp = Image.fromarray(out_u8, mode="RGB")
        draw = ImageDraw.Draw(pil_tmp)
        draw.rectangle([rx0, ry0, rx1 - 1, ry1 - 1], outline=(0, 200, 255), width=1)
        out_u8 = np.asarray(pil_tmp, dtype=np.uint8)

    return out_u8


def _format_psnr(psnr_val: Any) -> str:
    if psnr_val is None or psnr_val == "":
        return "N/A"
    try:
        fval = float(psnr_val)
    except (TypeError, ValueError):
        return str(psnr_val)
    if math.isinf(fval):
        return "inf dB"
    return f"{fval:.2f} dB"


def _format_ssim(ssim_val: Any) -> str:
    if ssim_val is None or ssim_val == "":
        return "N/A"
    try:
        fval = float(ssim_val)
    except (TypeError, ValueError):
        return str(ssim_val)
    return f"{fval:.4f}"


def _resolve_method_order(method_images: dict[str, np.ndarray], method_order: Iterable[str] | None) -> list[str]:
    if method_order is not None:
        ordered = [m for m in method_order if m in method_images]
        for m in method_images:
            if m not in ordered:
                ordered.append(m)
        return ordered
    ordered = [m for m in VALID_METHODS if m in method_images]
    for m in method_images:
        if m not in ordered:
            ordered.append(m)
    return ordered


def compose_comparison_strip_image(
    sample_record: dict[str, Any],
    tensors: dict[str, np.ndarray],
    method_images: dict[str, np.ndarray],
    metrics_by_method: dict[str, dict[str, Any]] | None = None,
    method_order: Iterable[str] | None = None,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    scale: int = DEFAULT_ZOOM_SCALE,
) -> Image.Image:
    """Ghép dải ảnh phóng to đồng bộ quanh R: Clean | Clean + R/M | các phương pháp (U, G, Med, P, A, B, C)."""
    if not isinstance(method_images, dict) or not method_images:
        raise ValueError("method_images phải là dict khác rỗng")
    roi_xyxy = sample_record.get("roi_xyxy_in_crop")
    if roi_xyxy is None:
        raise ValueError(f"Mẫu {sample_record.get('sample_id', '?')} thiếu roi_xyxy_in_crop")
    for req_tensor in ("clean", "R", "M"):
        if req_tensor not in tensors:
            raise ValueError(f"tensors thiếu khóa bắt buộc {req_tensor!r}")

    # Xác nhận khung ngữ cảnh hợp lệ trước khi cắt phóng đại
    compute_context_box_xyxy(roi_xyxy, box_wh=box_wh)

    clean_u8 = _to_rgb_uint8(tensors["clean"])
    valid_mask = tensors.get("V")
    if valid_mask is not None:
        v_bool = _validate_mask_2d(valid_mask, "V")
        valid_px = int(v_bool.sum())
        total_px = int(v_bool.size)
    else:
        v_bool = None
        total_px = LOCKED_CROP_SIZE[0] * LOCKED_CROP_SIZE[1]
        valid_px = total_px
    valid_pct = 100.0 * valid_px / total_px

    overlay_u8 = build_rm_overlay(
        clean_u8,
        tensors["R"],
        tensors["M"],
        valid_mask=v_bool,
        roi_xyxy_in_crop=roi_xyxy,
    )

    rx0, ry0, rx1, ry1 = [int(v) for v in roi_xyxy]
    target_text = str(sample_record.get("target", ""))
    panels: list[tuple[str, str, np.ndarray]] = [
        (
            "Clean",
            f"đáp án=\"{target_text}\" | ROI {rx1 - rx0}x{ry1 - ry0}px",
            make_target_context_crop(clean_u8, roi_xyxy, box_wh=box_wh, scale=scale),
        ),
        (
            "Clean + R/M",
            f"R=xanh, M=đỏ | V={valid_px}/{total_px} ({valid_pct:.1f}%)",
            make_target_context_crop(overlay_u8, roi_xyxy, box_wh=box_wh, scale=scale),
        ),
    ]

    ordered_methods = _resolve_method_order(method_images, method_order)
    metrics_map = metrics_by_method or {}
    for method in ordered_methods:
        pred_u8 = _to_rgb_uint8(method_images[method])
        zoomed = make_target_context_crop(pred_u8, roi_xyxy, box_wh=box_wh, scale=scale)
        m_info = metrics_map.get(method, {})

        title_line = method
        is_ok = m_info.get("is_correct")
        if is_ok in (0, 1, "0", "1", True, False):
            ok_int = int(is_ok) if not isinstance(is_ok, str) else int(is_ok)
            if ok_int == 1:
                title_line = f"{method} [ĐÚNG]"
            else:
                pred_raw = str(m_info.get("pred_target_raw", "")).strip()
                title_line = f"{method} [SAI: \"{pred_raw}\"]" if pred_raw else f"{method} [SAI]"

        psnr_str = _format_psnr(m_info.get("psnr"))
        ssim_str = _format_ssim(m_info.get("ssim"))
        sub_line = f"PSNR: {psnr_str} | SSIM: {ssim_str}"
        panels.append((title_line, sub_line, zoomed))

    panel_h, panel_w = panels[0][2].shape[:2]
    pad = 12
    gutter = 12
    banner_h = 54
    caption_h = 46

    n_panels = len(panels)
    canvas_w = pad * 2 + n_panels * panel_w + (n_panels - 1) * gutter
    canvas_h = pad + banner_h + pad + panel_h + caption_h + pad

    canvas_img = Image.new("RGB", (canvas_w, canvas_h), (246, 248, 250))
    draw = ImageDraw.Draw(canvas_img)

    font_title = _load_unicode_font(17)
    font_meta = _load_unicode_font(14)
    font_cap_bold = _load_unicode_font(15)
    font_cap_sub = _load_unicode_font(13)

    # Thanh tiêu đề nền tối phía trên cùng
    draw.rectangle([0, 0, canvas_w - 1, banner_h], fill=(24, 32, 46))

    sid = str(sample_record.get("sample_id", ""))
    pid = str(sample_record.get("pair_id", ""))
    variant = str(sample_record.get("variant", ""))
    group = str(sample_record.get("group", ""))
    subtype = sample_record.get("subtype")
    group_str = f"{group} ({subtype})" if subtype else group
    batch = str(sample_record.get("capture_batch", ""))
    mc = sample_record.get("marker_count")
    mc_str = str(mc) if mc not in (None, "") else "?"

    line1 = (
        f"{sid} | {pid} ({variant}) | nhóm={group_str} | đợt={batch} | "
        f"marker={mc_str} | đáp án=\"{target_text}\""
    )

    reproj = sample_record.get("reprojection_fit_mean")
    reproj_str = f"{float(reproj):.3f}px" if isinstance(reproj, (int, float)) else "N/A"
    qc = sample_record.get("qc") or {}
    qc_str = f"moire={qc.get('moire', '?')}, blur={qc.get('blur', '?')}, conf={qc.get('confidence', '?')}"
    line2 = (
        f"valid_px={valid_px}/{total_px} ({valid_pct:.1f}%) | "
        f"crop={sample_record.get('crop_xyxy')} | ROI={list(roi_xyxy)} | reproj={reproj_str} | QC: {qc_str}"
    )

    draw.text((pad, 6), line1, fill=(255, 255, 255), font=font_title)
    draw.text((pad, 30), line2, fill=(198, 212, 232), font=font_meta)

    y_img = banner_h + pad
    y_cap1 = y_img + panel_h + 6
    y_cap2 = y_cap1 + 20

    for idx, (cap1, cap2, patch_u8) in enumerate(panels):
        x_left = pad + idx * (panel_w + gutter)
        panel_pil = Image.fromarray(patch_u8, mode="RGB")
        canvas_img.paste(panel_pil, (x_left, y_img))
        draw.rectangle([x_left - 1, y_img - 1, x_left + panel_w, y_img + panel_h], outline=(180, 188, 198), width=1)
        draw.text((x_left, y_cap1), cap1, fill=(20, 28, 38), font=font_cap_bold)
        draw.text((x_left, y_cap2), cap2, fill=(68, 78, 92), font=font_cap_sub)

    return canvas_img


def render_comparison_strip(
    sample_record: dict[str, Any],
    tensors: dict[str, np.ndarray],
    method_images: dict[str, np.ndarray],
    metrics_by_method: dict[str, dict[str, Any]] | None,
    out_path: Path | str,
    method_order: Iterable[str] | None = None,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    scale: int = DEFAULT_ZOOM_SCALE,
) -> Path:
    """Xuất file PNG dải ảnh phóng to đồng bộ cho một mẫu đơn lẻ."""
    strip = compose_comparison_strip_image(
        sample_record=sample_record,
        tensors=tensors,
        method_images=method_images,
        metrics_by_method=metrics_by_method,
        method_order=method_order,
        box_wh=box_wh,
        scale=scale,
    )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    strip.save(target, format="PNG")
    return target


def render_pair_comparison_figure(
    pair_id: str,
    v0_payload: dict[str, Any],
    v1_payload: dict[str, Any],
    out_path: Path | str,
    method_order: Iterable[str] | None = None,
    box_wh: tuple[int, int] = DEFAULT_CONTEXT_BOX_WH,
    scale: int = DEFAULT_ZOOM_SCALE,
) -> Path:
    """Ghép dọc hai dải ảnh v0 và v1 của cùng một cặp pair_id vào một ảnh PNG để đối chiếu biến thể."""
    if not pair_id:
        raise ValueError("pair_id không được rỗng")

    img_v0 = compose_comparison_strip_image(
        sample_record=v0_payload["sample_record"],
        tensors=v0_payload["tensors"],
        method_images=v0_payload["method_images"],
        metrics_by_method=v0_payload.get("metrics_by_method"),
        method_order=method_order,
        box_wh=box_wh,
        scale=scale,
    )
    img_v1 = compose_comparison_strip_image(
        sample_record=v1_payload["sample_record"],
        tensors=v1_payload["tensors"],
        method_images=v1_payload["method_images"],
        metrics_by_method=v1_payload.get("metrics_by_method"),
        method_order=method_order,
        box_wh=box_wh,
        scale=scale,
    )

    divider_h = 6
    out_w = max(img_v0.width, img_v1.width)
    out_h = img_v0.height + divider_h + img_v1.height
    combined = Image.new("RGB", (out_w, out_h), (210, 216, 224))
    combined.paste(img_v0, (0, 0))
    combined.paste(img_v1, (0, img_v0.height + divider_h))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    combined.save(target, format="PNG")
    return target


def run_self_test() -> None:
    """Chạy kiểm thử tự động cho overlay R/M/V, dải ảnh đơn và ảnh ghép cặp v0/v1."""
    clean = np.full((384, 384, 3), 0.9, dtype=np.float32)
    r_mask = np.zeros((384, 384), dtype=bool)
    r_mask[170:210, 150:230] = True
    m_mask = np.zeros((384, 384), dtype=bool)
    m_mask[180:190, 185:195] = True
    v_mask = np.ones((384, 384), dtype=bool)
    v_mask[:10, :] = False

    overlay = build_rm_overlay(clean, r_mask, m_mask, valid_mask=v_mask, roi_xyxy_in_crop=[150, 170, 230, 210])
    assert overlay.shape == (384, 384, 3) and overlay.dtype == np.uint8
    # Pixel trong M phải ngả đỏ rõ (R > G, B)
    assert int(overlay[185, 190, 0]) > int(overlay[185, 190, 1]) + 50
    # Pixel ngoài V phải ngả tím hồng khác nền sạch
    assert not np.array_equal(overlay[2, 2], np.full(3, 230, dtype=np.uint8))

    rng = np.random.default_rng(7)
    u_img = np.clip(clean - rng.uniform(0.0, 0.15, size=clean.shape).astype(np.float32), 0.0, 1.0)
    g_img = np.clip(clean - rng.uniform(0.0, 0.08, size=clean.shape).astype(np.float32), 0.0, 1.0)
    med_img = clean.copy()

    sample_v0 = {
        "sample_id": "VAL-001_v0",
        "pair_id": "VAL-001",
        "variant": "v0",
        "group": "vi_tone",
        "subtype": None,
        "capture_batch": "B01",
        "marker_count": 4,
        "target": "canh",
        "crop_xyxy": [124, 32, 508, 416],
        "roi_xyxy_in_crop": [150, 170, 230, 210],
        "reprojection_fit_mean": 0.45,
        "qc": {"moire": "high", "blur": "slight", "confidence": "high"},
    }
    sample_v1 = dict(sample_v0)
    sample_v1.update({"sample_id": "VAL-001_v1", "variant": "v1", "group": "compare", "subtype": "lt_le", "target": "≤"})

    tensors = {"clean": clean, "R": r_mask, "M": m_mask, "V": v_mask}
    methods = {"U": u_img, "G": g_img, "Med": med_img}
    metrics_map = {
        "U": {"psnr": 21.34, "ssim": 0.8123, "is_correct": 0, "pred_target_raw": "cảnh"},
        "G": {"psnr": None, "ssim": None},
        "Med": {"psnr": math.inf, "ssim": 1.0, "is_correct": 1, "pred_target_raw": "canh"},
    }

    with tempfile.TemporaryDirectory(prefix="visualize_test_") as tmp:
        tmp_path = Path(tmp)
        single_out = render_comparison_strip(sample_v0, tensors, methods, metrics_map, tmp_path / "single.png")
        assert single_out.is_file()
        with Image.open(single_out) as im_s:
            assert im_s.mode == "RGB"
            assert im_s.width > 672 * 5

        pair_out = render_pair_comparison_figure(
            "VAL-001",
            {"sample_record": sample_v0, "tensors": tensors, "method_images": methods, "metrics_by_method": metrics_map},
            {"sample_record": sample_v1, "tensors": tensors, "method_images": methods, "metrics_by_method": metrics_map},
            tmp_path / "VAL-001_compare.png",
        )
        assert pair_out.is_file()
        with Image.open(pair_out) as im_p, Image.open(single_out) as im_s:
            assert im_p.mode == "RGB"
            assert im_p.height == im_s.height * 2 + 6
    print("PASS kiểm thử trực quan hóa (overlay R/M/V, dải ảnh phóng 3x & ảnh ghép cặp v0/v1)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Chạy bộ kiểm thử tự động cho module trực quan hóa")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
