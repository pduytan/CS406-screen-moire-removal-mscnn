import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .dataset_adapter import load_manifest, load_sample_tensors
from .io_contract import (
    BASELINE_METHODS,
    LOCKED_CROP_SIZE as CROP_SIZE,
    PREDICTION_MANIFEST_FILENAME,
    build_prediction_record,
    quantize_rgb_float_to_uint8,
    save_prediction_png,
    validate_predictions_dir,
)


def apply_u(img_rgb):
    """Validate and return an un-filtered RGB float32 crop in [0.0, 1.0]."""
    if not isinstance(img_rgb, np.ndarray):
        raise TypeError(f"img_rgb không phải numpy.ndarray, nhận được {type(img_rgb).__name__}")

    expected_shape = (CROP_SIZE[1], CROP_SIZE[0], 3)
    if img_rgb.shape != expected_shape:
        raise ValueError(f"img_rgb phải có shape {expected_shape}, nhận được {img_rgb.shape}")

    if not np.issubdtype(img_rgb.dtype, np.floating):
        raise ValueError(f"img_rgb không phải là mảng float [0, 1], nhận được dtype {img_rgb.dtype}")

    if not np.isfinite(img_rgb).all():
        raise ValueError("img_rgb chứa giá trị NaN hoặc Inf")
    return np.clip(img_rgb, 0.0, 1.0).astype(np.float32, copy=True)


def apply_gaussian(img_rgb, ksize, sigma):
    """Apply symmetric 2D Gaussian blur on an RGB float32 crop."""
    if not (isinstance(ksize, int) and not isinstance(ksize, bool) and ksize >= 3 and ksize % 2 == 1):
        raise ValueError(f"ksize phải là số nguyên lẻ >= 3, nhận được: {ksize!r}")

    if not (isinstance(sigma, (int, float)) and not isinstance(sigma, bool) and np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma phải là số hữu hạn > 0, nhận được: {sigma!r}")

    img_clean = apply_u(img_rgb)
    image_filtered = cv2.GaussianBlur(
        img_clean,
        (ksize, ksize),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )
    return np.clip(image_filtered, 0.0, 1.0).astype(np.float32, copy=True)


def apply_median(img_rgb, ksize):
    """Apply channel-wise RGB median filter on a quantized uint8 crop."""
    if not (isinstance(ksize, int) and not isinstance(ksize, bool) and ksize >= 3 and ksize % 2 == 1):
        raise ValueError(f"Kernel size phải là số nguyên lẻ có kích thước >= 3, nhận được: {ksize!r}")

    img_u8 = quantize_rgb_float_to_uint8(img_rgb)
    image_filter = cv2.medianBlur(img_u8, ksize)
    return image_filter.astype(np.float32) / 255.0


def apply_baseline(img_rgb, method, params=None):
    """Dispatch U, G, or Med baseline filtering on a 384x384 RGB float32 crop."""
    if method == "U":
        img = apply_u(img_rgb)
    elif method == "G":
        if not isinstance(params, dict):
            raise ValueError(f"params không phải là dictionary, nhận được {type(params).__name__}")
        missing = [k for k in ("ksize", "sigma") if k not in params]
        if missing:
            raise ValueError(f"Thiếu tham số bắt buộc cho G: {missing}")
        img = apply_gaussian(img_rgb, params["ksize"], params["sigma"])
    elif method == "Med":
        if not isinstance(params, dict):
            raise ValueError(f"params không phải là dictionary, nhận được {type(params).__name__}")
        if "ksize" not in params:
            raise ValueError("Thiếu tham số bắt buộc cho Med: ['ksize']")
        img = apply_median(img_rgb, params["ksize"])
    else:
        raise ValueError("Mã bạn nhập không thuộc 1 trong 3 mã: U, G, Med")

    return img


def _select_sample_records(
    ds_index: dict[str, Any],
    subset_sample_ids: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str] | None]:
    samples_by_id = ds_index["samples_by_id"]
    if subset_sample_ids is None:
        return list(samples_by_id.values()), None

    ordered_ids: list[str] = []
    seen: set[str] = set()
    for sid in subset_sample_ids:
        if sid not in samples_by_id:
            raise ValueError(f"Không tìm thấy sample_id trong dataset: {sid!r}")
        if sid not in seen:
            seen.add(sid)
            ordered_ids.append(sid)

    if not ordered_ids:
        raise ValueError("subset_sample_ids không được rỗng")

    return [samples_by_id[sid] for sid in ordered_ids], ordered_ids


def run_baseline_method(
    ds_index: dict[str, Any],
    dataset_root: Path | str,
    eval_id: str,
    method: str,
    pred_dir: Path | str,
    params: dict[str, Any] | None = None,
    run_id: str | None = None,
    subset_sample_ids: Iterable[str] | None = None,
    warmup: int = 2,
) -> dict[str, Any]:
    """Run one baseline method (U, G, or Med), save PNGs + manifest, and validate against io_contract."""
    if method not in BASELINE_METHODS:
        raise ValueError(f"Method {method!r} không hợp lệ; chỉ hỗ trợ {BASELINE_METHODS}")
    if not (isinstance(warmup, int) and not isinstance(warmup, bool) and warmup >= 0):
        raise ValueError(f"warmup phải là số nguyên >= 0, nhận được: {warmup!r}")

    sample_records, subset_ids = _select_sample_records(ds_index, subset_sample_ids)

    pred_path = Path(pred_dir)
    pred_path.mkdir(parents=True, exist_ok=True)
    for stale_png in pred_path.glob("*.png"):
        if stale_png.is_file():
            stale_png.unlink()

    if warmup > 0:
        first_cam = load_sample_tensors(sample_records[0], load_clean=False, load_mask=False)["camera"]
        for _ in range(warmup):
            apply_baseline(first_cam, method, params)

    records: list[dict[str, Any]] = []
    filter_times_ms: list[float] = []
    total_times_ms: list[float] = []

    for sample in sample_records:
        total_t0 = time.perf_counter()
        cam = load_sample_tensors(sample, load_clean=False, load_mask=False)["camera"]

        t0 = time.perf_counter()
        out_img = apply_baseline(cam, method, params)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        png_name = f"{sample['sample_id']}.png"
        pred_sha = save_prediction_png(out_img, pred_path / png_name)
        total_ms = (time.perf_counter() - total_t0) * 1000.0

        filter_times_ms.append(inference_ms)
        total_times_ms.append(total_ms)

        records.append(
            build_prediction_record(
                eval_id=eval_id,
                dataset_sample=sample,
                method=method,
                pred_path=png_name,
                pred_sha256=pred_sha,
                inference_ms=inference_ms,
                run_id=run_id,
                checkpoint_path=None,
                checkpoint_sha256=None,
            )
        )

    manifest_file = pred_path / PREDICTION_MANIFEST_FILENAME
    manifest_file.write_text(
        "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records),
        encoding="utf-8",
    )

    val_res = validate_predictions_dir(
        pred_path,
        Path(dataset_root),
        expected_method=method,
        expected_eval_id=eval_id,
        subset_sample_ids=subset_ids,
    )

    return {
        "eval_id": val_res["eval_id"],
        "split": val_res["split"],
        "method": val_res["method"],
        "run_id": run_id,
        "params": params,
        "sample_count": val_res["sample_count"],
        "pred_dir": val_res["pred_dir"],
        "median_inference_ms": statistics.median(filter_times_ms),
        "median_total_ms": statistics.median(total_times_ms),
    }


def _resolve_subset_ids(
    ds_index: dict[str, Any],
    subset_pair_ids: Iterable[str] | None,
    subset_sample_ids: Iterable[str] | None,
) -> list[str] | None:
    if subset_pair_ids is not None and subset_sample_ids is not None:
        raise ValueError("Chỉ chọn một trong hai: subset_pair_ids hoặc subset_sample_ids")

    if subset_sample_ids is not None:
        ids = list(subset_sample_ids)
        if not ids:
            raise ValueError("subset_sample_ids không được rỗng")
        for sid in ids:
            if sid not in ds_index["samples_by_id"]:
                raise ValueError(f"Không tìm thấy sample_id trong dataset: {sid!r}")
        return ids

    if subset_pair_ids is not None:
        pair_ids = list(subset_pair_ids)
        if not pair_ids:
            raise ValueError("subset_pair_ids không được rỗng")
        expanded: list[str] = []
        pairs_by_id = ds_index["pairs_by_id"]
        for pid in pair_ids:
            if pid not in pairs_by_id:
                raise ValueError(f"Không tìm thấy pair_id trong dataset: {pid!r}")
            variants = pairs_by_id[pid]["variants"]
            expanded.append(variants["v0"]["sample_id"])
            expanded.append(variants["v1"]["sample_id"])
        return expanded

    return None


def run_from_config(
    config_path: Path | str,
    methods_filter: Iterable[str] | None = None,
    eval_id_override: str | None = None,
    subset_pair_ids: Iterable[str] | None = None,
    subset_sample_ids: Iterable[str] | None = None,
    check_exists: bool = True,
) -> list[dict[str, Any]]:
    """Load an evaluation baseline config JSON and run selected baseline methods."""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    for req_key in ("eval_id", "dataset_root", "output_root", "methods"):
        if req_key not in cfg:
            raise ValueError(f"Thiếu khóa bắt buộc {req_key!r} trong config {cfg_path}")

    eval_id = eval_id_override if eval_id_override is not None else cfg["eval_id"]
    if not isinstance(eval_id, str) or not eval_id.strip():
        raise ValueError(f"eval_id không hợp lệ: {eval_id!r}")

    dataset_root = Path(cfg["dataset_root"])
    output_root = Path(cfg["output_root"])
    warmup = cfg.get("warmup", 2)
    methods_cfg = cfg["methods"]
    if not isinstance(methods_cfg, dict) or not methods_cfg:
        raise ValueError(f"methods trong {cfg_path} phải là object khác rỗng")

    if methods_filter is not None:
        selected_methods = list(dict.fromkeys(methods_filter))
        if not selected_methods:
            raise ValueError("methods_filter không được rỗng")
        for m in selected_methods:
            if m not in methods_cfg:
                raise ValueError(f"Method {m!r} không có trong config {cfg_path}")
    else:
        selected_methods = list(methods_cfg.keys())

    ds_index = load_manifest(dataset_root, check_exists=check_exists)
    subset_ids = _resolve_subset_ids(ds_index, subset_pair_ids, subset_sample_ids)

    summaries: list[dict[str, Any]] = []
    for method in selected_methods:
        entry = methods_cfg[method]
        if not isinstance(entry, dict):
            raise ValueError(f"Cấu hình của method {method!r} phải là object")
        pred_dir = output_root / eval_id / "predictions" / method
        summary = run_baseline_method(
            ds_index=ds_index,
            dataset_root=dataset_root,
            eval_id=eval_id,
            method=method,
            pred_dir=pred_dir,
            params=entry.get("params"),
            run_id=entry.get("run_id"),
            subset_sample_ids=subset_ids,
            warmup=warmup,
        )
        summaries.append(summary)

    return summaries


def main() -> None:
    """CLI entry point for generating U, G, and Med baseline predictions."""
    parser = argparse.ArgumentParser(description="Generate U, G, and Med baseline predictions under EVAL_PROTOCOL_V1.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval/baselines_val_d02.json"),
        help="Path to baseline JSON config file",
    )
    parser.add_argument("--methods", nargs="+", default=None, help="Subset of methods to run (e.g. U G Med)")
    parser.add_argument("--eval-id", type=str, default=None, help="Override eval_id from config")
    parser.add_argument("--subset-pairs", nargs="+", default=None, help="Optional pair_ids to run (e.g. VAL-001)")
    parser.add_argument("--subset-samples", nargs="+", default=None, help="Optional sample_ids to run (e.g. VAL-001_v0)")
    parser.add_argument("--no-check-exists", action="store_true", help="Skip upfront file existence check in load_manifest")
    args = parser.parse_args()

    summaries = run_from_config(
        config_path=args.config,
        methods_filter=args.methods,
        eval_id_override=args.eval_id,
        subset_pair_ids=args.subset_pairs,
        subset_sample_ids=args.subset_samples,
        check_exists=not args.no_check_exists,
    )
    for item in summaries:
        print(
            f"PASS {item['method']:3s} | run_id={item['run_id']} | "
            f"samples={item['sample_count']} | "
            f"median_filter_ms={item['median_inference_ms']:.3f} | "
            f"median_total_ms={item['median_total_ms']:.3f}"
        )


if __name__ == "__main__":
    main()
