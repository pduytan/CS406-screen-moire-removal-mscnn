"""Evaluation I/O contract and schema validators matching EVAL_PROTOCOL_V1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np
from PIL import Image

PROTOCOL_VERSION = "EVAL_PROTOCOL_V1"

VALID_SPLITS = ("val", "test")
EXPECTED_SPLIT_COUNTS = {"val": (40, 80), "test": (100, 200)}
VALID_VARIANTS = ("v0", "v1")
BASELINE_METHODS = ("U", "G", "Med")
MODEL_METHODS = ("P", "A", "B", "C", "B_m")
VALID_METHODS = BASELINE_METHODS + MODEL_METHODS
VALID_GROUPS = ("vi_tone", "decimal", "compare", "operator")
VALID_COMPARE_SUBTYPES = ("lt_le", "gt_ge")

LOCKED_FRAME = "crop"
LOCKED_CROP_SIZE = (384, 384)  # (width, height)
CANVAS_SIZE = (1280, 720)  # (width, height)

UNREADABLE_LABEL = "không đọc được"
SSIM_PARAMS = {"data_range": 1.0, "win_size": 7, "channel_axis": -1}
BOOTSTRAP_CONFIG = {"unit": "source_family_id", "resamples": 10000, "seed": 42, "ci": 0.95}

PREDICTION_MANIFEST_FILENAME = "prediction_manifest.jsonl"
PREDICTION_MANIFEST_FIELDS = (
    "eval_id",
    "split",
    "method",
    "run_id",
    "checkpoint_path",
    "checkpoint_sha256",
    "pair_id",
    "source_family_id",
    "variant",
    "sample_id",
    "frame",
    "crop_xyxy",
    "pred_path",
    "pred_sha256",
    "width",
    "height",
    "inference_ms",
)

PER_SAMPLE_METRICS_COLUMNS = (
    "eval_id",
    "split",
    "method",
    "sample_id",
    "pair_id",
    "source_family_id",
    "variant",
    "group",
    "subtype",
    "capture_batch",
    "marker_count",
    "pixel_eligible",
    "reading_eligible",
    "valid_px_count",
    "mse",
    "psnr",
    "ssim",
    "gt_target",
    "pred_target_raw",
    "pred_target_norm",
    "is_correct",
    "u_correct",
    "transition_from_u",
)

PER_PAIR_METRICS_COLUMNS = (
    "eval_id",
    "split",
    "method",
    "pair_id",
    "source_family_id",
    "group",
    "subtype",
    "capture_batch",
    "pair_reading_eligible",
    "v0_correct",
    "v1_correct",
    "pair_correct",
)

SUMMARY_TABLE_COLUMNS = (
    "method",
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

SUMMARY_METRICS_REQUIRED_KEYS = (
    "eval_id",
    "split",
    "methods",
    "rq1_delta_c_minus_b",
    "rq2_summary",
    "rq3_subgroups",
)

BLIND_READING_SHEET_COLUMNS = (
    "blind_id",
    "crop_image_path",
    "reader_1_text",
    "reader_2_text",
    "notes",
)
BLIND_READING_FORBIDDEN_COLUMNS = (
    "method",
    "pair_id",
    "variant",
    "sample_id",
    "source_family_id",
    "gt_target",
    "target",
)
BLIND_READING_KEY_FIELDS = (
    "eval_id",
    "split",
    "method",
    "sample_id",
    "pair_id",
    "source_family_id",
    "variant",
    "gt_target",
)

BLIND_MOIRE_SHEET_COLUMNS = (
    "moire_blind_id",
    "left_image_path",
    "right_image_path",
    "choice",
)
VALID_MOIRE_CHOICES = ("left_cleaner", "right_cleaner", "tie")
BLIND_MOIRE_KEY_FIELDS = (
    "eval_id",
    "split",
    "sample_id",
    "pair_id",
    "source_family_id",
    "variant",
    "left_method",
    "right_method",
)

ADJUDICATION_LOG_COLUMNS = (
    "blind_id",
    "sample_id",
    "method",
    "reader_1_text",
    "reader_2_text",
    "final_text",
    "adjudicator",
    "reason",
)

VALID_TRANSITIONS = (
    "correct_to_correct",
    "correct_to_wrong",
    "wrong_to_correct",
    "wrong_to_wrong",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LEAK_PATH_RE = re.compile(
    r"(?:VAL-\d+|TEST-\d+|_v[01](?:[^\da-zA-Z]|$)|(?:^|/)(?:U|G|Med|P|A|B|C|B_m)(?:/|$))"
)


class ContractError(ValueError):
    """Raised when an evaluation input, output, or schema violates EVAL_PROTOCOL_V1."""


def require(condition: bool, message: str) -> None:
    """Assert a contract condition, raising ContractError with a clear message on failure."""
    if not condition:
        raise ContractError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def make_sample_id(pair_id: str, variant: str) -> str:
    """Build deterministic sample_id '{pair_id}_{variant}' per Section 2."""
    require(_is_nonempty_str(pair_id), f"Invalid pair_id: {pair_id!r}")
    require(variant in VALID_VARIANTS, f"Invalid variant {variant!r}; expected one of {VALID_VARIANTS}")
    return f"{pair_id}_{variant}"


def parse_sample_id(sample_id: str) -> tuple[str, str]:
    """Split sample_id into (pair_id, variant)."""
    require(isinstance(sample_id, str) and "_" in sample_id, f"Invalid sample_id: {sample_id!r}")
    pair_id, variant = sample_id.rsplit("_", 1)
    require(_is_nonempty_str(pair_id) and variant in VALID_VARIANTS, f"Invalid sample_id: {sample_id!r}")
    return pair_id, variant


def make_composite_key(split: str, pair_id: str, variant: str) -> tuple[str, str, str, str]:
    """Return the unique pipeline join key (split, pair_id, variant, sample_id)."""
    require(split in VALID_SPLITS, f"Invalid split {split!r}; expected one of {VALID_SPLITS}")
    return (split, pair_id, variant, make_sample_id(pair_id, variant))


def is_sha256_hex(value: Any) -> bool:
    """Return True iff value is a lowercase 64-char SHA-256 hex digest."""
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_relative_path(base_dir: Path, rel_path: str) -> Path:
    """Resolve rel_path safely inside base_dir, rejecting absolute paths, backslashes, or escapes."""
    require(_is_nonempty_str(rel_path), f"Empty relative path: {rel_path!r}")
    require("\\" not in rel_path and not rel_path.startswith("/"), f"Unsafe path separator or root: {rel_path!r}")
    posix = PurePosixPath(rel_path)
    require(not posix.is_absolute() and ":" not in rel_path, f"Absolute path not allowed: {rel_path!r}")
    require(".." not in posix.parts and "." not in posix.parts, f"Unsafe path component in {rel_path!r}")
    root = Path(base_dir).resolve()
    resolved = (root / Path(*posix.parts)).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ContractError(f"Path escapes base directory: {rel_path!r}") from exc
    return resolved


def quantize_rgb_float_to_uint8(img_float: np.ndarray) -> np.ndarray:
    """Clip finite RGB float [0, 1] array (384, 384, 3) and round to uint8 per Section 3."""
    require(isinstance(img_float, np.ndarray), "Image must be a numpy.ndarray")
    expected_shape = (LOCKED_CROP_SIZE[1], LOCKED_CROP_SIZE[0], 3)
    require(img_float.ndim == 3 and img_float.shape == expected_shape, f"Expected shape {expected_shape}, got {img_float.shape}")
    require(np.issubdtype(img_float.dtype, np.floating), f"Expected floating dtype, got {img_float.dtype}")
    require(bool(np.isfinite(img_float).all()), "Image contains NaN or Inf")
    clipped = np.clip(img_float, 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8)


def save_prediction_png(img: np.ndarray, out_path: Path) -> str:
    """Save an RGB (384, 384, 3) prediction image as PNG uint8 and return its SHA-256."""
    require(isinstance(img, np.ndarray), "Image must be a numpy.ndarray")
    expected_shape = (LOCKED_CROP_SIZE[1], LOCKED_CROP_SIZE[0], 3)
    require(img.ndim == 3 and img.shape == expected_shape, f"Expected shape {expected_shape}, got {img.shape}")
    if img.dtype == np.uint8:
        arr_u8 = img
    elif np.issubdtype(img.dtype, np.floating):
        arr_u8 = quantize_rgb_float_to_uint8(img)
    else:
        raise ContractError(f"Unsupported image dtype {img.dtype}; expected uint8 or float32/float64")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8, mode="RGB").save(out_path, format="PNG")
    return sha256_file(out_path)


def load_prediction_png_float(path: Path) -> np.ndarray:
    """Load a prediction PNG, verify RGB mode and (384, 384) size, and return float32 in [0, 1]."""
    path = Path(path)
    require(path.is_file(), f"Missing prediction PNG: {path}")
    try:
        with Image.open(path) as im:
            require(im.format == "PNG", f"Expected PNG file, got {im.format!r}: {path}")
            require(im.mode == "RGB", f"Expected RGB mode, got {im.mode!r}: {path}")
            require(im.size == LOCKED_CROP_SIZE, f"Expected size {LOCKED_CROP_SIZE}, got {im.size}: {path}")
            arr = np.asarray(im, dtype=np.float32) / 255.0
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(f"Failed to read PNG {path}: {exc}") from exc
    return arr


def normalize_answer(text: str, group: str) -> str:
    """Normalize a human reading or ground-truth target string per Section 6.3."""
    require(group in VALID_GROUPS, f"Invalid group {group!r}; expected one of {VALID_GROUPS}")
    require(isinstance(text, str), f"Answer text must be str, got {type(text).__name__}")
    norm = unicodedata.normalize("NFC", text).strip()
    if norm.casefold() == UNREADABLE_LABEL:
        return UNREADABLE_LABEL
    if group == "operator":
        norm = norm.replace("\u2212", "-")
    elif group == "compare":
        norm = norm.replace("<=", "\u2264").replace(">=", "\u2265")
    return norm


def is_answer_correct(pred_raw: str, gt_target: str, group: str) -> bool:
    """Return True iff normalized prediction matches normalized target and is readable."""
    pred_norm = normalize_answer(pred_raw, group)
    if pred_norm == UNREADABLE_LABEL:
        return False
    gt_norm = normalize_answer(gt_target, group)
    return pred_norm == gt_norm


def normalize_cer_text(text: str) -> str:
    """Normalize text for CER per Section 5.3 (NFC, unified \\n, trimmed ends per line)."""
    require(isinstance(text, str), f"CER text must be str, got {type(text).__name__}")
    nfc = unicodedata.normalize("NFC", text)
    unified = nfc.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.strip() for line in unified.split("\n"))


def classify_transition(u_correct: bool | int, method_correct: bool | int) -> str:
    """Classify per-sample outcome relative to input U into VALID_TRANSITIONS."""
    u_ok = bool(u_correct)
    m_ok = bool(method_correct)
    if u_ok and m_ok:
        return "correct_to_correct"
    if u_ok and not m_ok:
        return "correct_to_wrong"
    if not u_ok and m_ok:
        return "wrong_to_correct"
    return "wrong_to_wrong"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContractError(f"Failed to parse JSON {path}: {exc}") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    require(path.is_file(), f"Missing JSONL file: {path}")
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError(f"Invalid JSON at {path}:{idx}: {exc}") from exc
        require(isinstance(obj, dict), f"JSONL line {path}:{idx} must be an object")
        rows.append(obj)
    return rows


def _validate_crop_xyxy(crop_xyxy: Any) -> list[int]:
    require(isinstance(crop_xyxy, list) and len(crop_xyxy) == 4, f"crop_xyxy must be 4-element list, got {crop_xyxy!r}")
    require(all(_is_int(v) for v in crop_xyxy), f"crop_xyxy elements must be integers: {crop_xyxy!r}")
    x0, y0, x1, y1 = crop_xyxy
    require(
        0 <= x0 < x1 <= CANVAS_SIZE[0]
        and 0 <= y0 < y1 <= CANVAS_SIZE[1]
        and (x1 - x0) == LOCKED_CROP_SIZE[0]
        and (y1 - y0) == LOCKED_CROP_SIZE[1],
        f"Invalid crop_xyxy bounds or size: {crop_xyxy!r}",
    )
    return list(crop_xyxy)


def load_dataset_index(dataset_root: Path) -> dict[str, Any]:
    """Load and validate root manifest.jsonl (never native/pilot) and index pairs and samples."""
    root = Path(dataset_root).resolve()
    manifest_path = root / "manifest.jsonl"
    rows = _read_jsonl(manifest_path)
    require(len(rows) > 0, f"Empty manifest: {manifest_path}")

    splits_seen = {row.get("split") for row in rows}
    require(len(splits_seen) == 1, f"Mixed split values in {manifest_path}: {splits_seen}")
    split = next(iter(splits_seen))
    require(split != "pilot", "Root manifest split must not be 'pilot'")
    require(split in VALID_SPLITS, f"Invalid split {split!r}; expected one of {VALID_SPLITS}")

    expected_pairs, expected_samples = EXPECTED_SPLIT_COUNTS[split]
    require(len(rows) == expected_pairs, f"Expected {expected_pairs} pairs for split={split}, found {len(rows)}")

    pairs_by_id: dict[str, dict[str, Any]] = {}
    samples_by_id: dict[str, dict[str, Any]] = {}

    for row in rows:
        pair_id = row.get("pair_id")
        require(_is_nonempty_str(pair_id), f"Missing pair_id in {manifest_path}")
        require(pair_id not in pairs_by_id, f"Duplicate pair_id {pair_id!r} in {manifest_path}")

        source_family_id = row.get("source_family_id")
        require(_is_nonempty_str(source_family_id), f"Missing source_family_id for {pair_id}")
        group = row.get("group")
        require(group in VALID_GROUPS, f"Invalid group {group!r} for {pair_id}")
        subtype = row.get("subtype")
        if group == "compare":
            require(subtype in VALID_COMPARE_SUBTYPES, f"Invalid compare subtype {subtype!r} for {pair_id}")
        else:
            require(subtype is None, f"Unexpected non-null subtype {subtype!r} for {pair_id}")

        capture_batch = row.get("capture_batch")
        require(_is_nonempty_str(capture_batch), f"Missing capture_batch for {pair_id}")
        require(_is_int(row.get("render_revision")), f"Missing/invalid render_revision for {pair_id}")
        require(_is_int(row.get("label_revision")), f"Missing/invalid label_revision for {pair_id}")

        crop_xyxy = _validate_crop_xyxy(row.get("crop_xyxy"))

        variants = row.get("variants")
        require(isinstance(variants, list) and [v.get("variant") for v in variants] == list(VALID_VARIANTS),
                f"Variants for {pair_id} must be ordered {VALID_VARIANTS}")

        pair_entry = {
            "split": split,
            "pair_id": pair_id,
            "source_family_id": source_family_id,
            "group": group,
            "subtype": subtype,
            "capture_batch": capture_batch,
            "render_revision": row["render_revision"],
            "label_revision": row["label_revision"],
            "crop_xyxy": crop_xyxy,
            "variants": {},
        }

        for var in variants:
            variant = var["variant"]
            sample_id = make_sample_id(pair_id, variant)
            require(sample_id not in samples_by_id, f"Duplicate sample_id {sample_id!r}")
            for req_key in ("item_id", "capture_id", "alignment_id", "target"):
                require(_is_nonempty_str(var.get(req_key)), f"Missing {req_key} in {sample_id}")
            require(isinstance(var.get("pixel_eligible"), bool), f"Missing bool pixel_eligible in {sample_id}")
            require(isinstance(var.get("reading_eligible"), bool), f"Missing bool reading_eligible in {sample_id}")

            transform = var.get("transform")
            marker_count: int | None = None
            if isinstance(transform, dict) and isinstance(transform.get("marker_ids"), list):
                marker_count = len(transform["marker_ids"])

            sample_entry = {
                "split": split,
                "pair_id": pair_id,
                "variant": variant,
                "sample_id": sample_id,
                "source_family_id": source_family_id,
                "group": group,
                "subtype": subtype,
                "capture_batch": capture_batch,
                "render_revision": row["render_revision"],
                "label_revision": row["label_revision"],
                "crop_xyxy": crop_xyxy,
                "item_id": var["item_id"],
                "capture_id": var["capture_id"],
                "alignment_id": var["alignment_id"],
                "target": var["target"],
                "pixel_eligible": var["pixel_eligible"],
                "reading_eligible": var["reading_eligible"],
                "marker_count": marker_count,
            }
            samples_by_id[sample_id] = sample_entry
            pair_entry["variants"][variant] = sample_entry

        pairs_by_id[pair_id] = pair_entry

    require(len(samples_by_id) == expected_samples,
            f"Expected {expected_samples} samples for split={split}, found {len(samples_by_id)}")

    return {
        "root": str(root),
        "split": split,
        "pair_count": len(pairs_by_id),
        "sample_count": len(samples_by_id),
        "pairs_by_id": pairs_by_id,
        "samples_by_id": samples_by_id,
    }


def build_prediction_record(
    eval_id: str,
    dataset_sample: dict[str, Any],
    method: str,
    pred_path: str,
    pred_sha256: str,
    inference_ms: float,
    run_id: str | None = None,
    checkpoint_path: str | None = None,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Construct a prediction_manifest.jsonl record compliant with Section 8.2."""
    require(_is_nonempty_str(eval_id), "eval_id must be non-empty")
    require(method in VALID_METHODS, f"Invalid method {method!r}")
    require(is_sha256_hex(pred_sha256), f"Invalid pred_sha256: {pred_sha256!r}")
    require(_is_finite_number(inference_ms) and float(inference_ms) >= 0.0, f"Invalid inference_ms: {inference_ms!r}")
    if method in MODEL_METHODS:
        require(_is_nonempty_str(run_id), f"run_id is required for model method {method}")
        require(_is_nonempty_str(checkpoint_path), f"checkpoint_path is required for model method {method}")
        require(is_sha256_hex(checkpoint_sha256), f"checkpoint_sha256 must be 64-hex for model method {method}")
    else:
        require(checkpoint_sha256 is None, f"checkpoint_sha256 must be None for baseline method {method}")

    return {
        "eval_id": eval_id,
        "split": dataset_sample["split"],
        "method": method,
        "run_id": run_id,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "pair_id": dataset_sample["pair_id"],
        "source_family_id": dataset_sample["source_family_id"],
        "variant": dataset_sample["variant"],
        "sample_id": dataset_sample["sample_id"],
        "frame": LOCKED_FRAME,
        "crop_xyxy": list(dataset_sample["crop_xyxy"]),
        "pred_path": pred_path,
        "pred_sha256": pred_sha256,
        "width": LOCKED_CROP_SIZE[0],
        "height": LOCKED_CROP_SIZE[1],
        "inference_ms": float(inference_ms),
    }


def validate_prediction_record(
    record: dict[str, Any],
    pred_dir: Path,
    dataset_index: dict[str, Any],
    expected_method: str | None = None,
    expected_eval_id: str | None = None,
    check_image_content: bool = True,
) -> str:
    """Validate one prediction_manifest.jsonl entry and its PNG asset, returning sample_id."""
    require(isinstance(record, dict), "Prediction record must be a JSON object")
    missing = [f for f in PREDICTION_MANIFEST_FIELDS if f not in record]
    require(not missing, f"Missing required fields in prediction record: {missing}")

    eval_id = record["eval_id"]
    require(_is_nonempty_str(eval_id), f"Invalid eval_id: {eval_id!r}")
    if expected_eval_id is not None:
        require(eval_id == expected_eval_id, f"eval_id mismatch: {eval_id!r} != {expected_eval_id!r}")

    split = record["split"]
    require(split == dataset_index["split"], f"split mismatch: {split!r} != {dataset_index['split']!r}")

    method = record["method"]
    require(method in VALID_METHODS, f"Invalid method {method!r}; expected one of {VALID_METHODS}")
    if expected_method is not None:
        require(method == expected_method, f"method mismatch: {method!r} != {expected_method!r}")

    if method in MODEL_METHODS:
        require(_is_nonempty_str(record["run_id"]), f"Missing run_id for model method {method}")
        require(_is_nonempty_str(record["checkpoint_path"]), f"Missing checkpoint_path for model method {method}")
        require(is_sha256_hex(record["checkpoint_sha256"]),
                f"Invalid checkpoint_sha256 for model method {method}: {record['checkpoint_sha256']!r}")
    else:
        require(record["checkpoint_sha256"] is None,
                f"Baseline method {method} must have checkpoint_sha256=null, got {record['checkpoint_sha256']!r}")
        for opt_key in ("run_id", "checkpoint_path"):
            val = record[opt_key]
            require(val is None or isinstance(val, str), f"Invalid {opt_key} for baseline {method}: {val!r}")

    pair_id = record["pair_id"]
    variant = record["variant"]
    sample_id = record["sample_id"]
    expected_sample_id = make_sample_id(pair_id, variant)
    require(sample_id == expected_sample_id, f"sample_id mismatch: {sample_id!r} != {expected_sample_id!r}")
    require(sample_id in dataset_index["samples_by_id"], f"Unknown sample_id {sample_id!r} for split={split}")

    ds = dataset_index["samples_by_id"][sample_id]
    require(record["source_family_id"] == ds["source_family_id"],
            f"source_family_id mismatch for {sample_id}: {record['source_family_id']!r} != {ds['source_family_id']!r}")
    require(record["frame"] == LOCKED_FRAME, f"frame must be {LOCKED_FRAME!r}, got {record['frame']!r}")
    require(record["crop_xyxy"] == ds["crop_xyxy"],
            f"crop_xyxy mismatch for {sample_id}: {record['crop_xyxy']!r} != {ds['crop_xyxy']!r}")
    require(_is_int(record["width"]) and record["width"] == LOCKED_CROP_SIZE[0],
            f"width must be {LOCKED_CROP_SIZE[0]}, got {record['width']!r}")
    require(_is_int(record["height"]) and record["height"] == LOCKED_CROP_SIZE[1],
            f"height must be {LOCKED_CROP_SIZE[1]}, got {record['height']!r}")
    require(_is_finite_number(record["inference_ms"]) and float(record["inference_ms"]) >= 0.0,
            f"inference_ms must be finite >= 0, got {record['inference_ms']!r}")

    require(is_sha256_hex(record["pred_sha256"]), f"Invalid pred_sha256 for {sample_id}: {record['pred_sha256']!r}")
    png_path = checked_relative_path(pred_dir, record["pred_path"])
    require(png_path.is_file(), f"Missing prediction PNG for {sample_id}: {png_path}")
    actual_sha = sha256_file(png_path)
    require(actual_sha == record["pred_sha256"],
            f"pred_sha256 mismatch for {sample_id}: {actual_sha} != {record['pred_sha256']}")

    if check_image_content:
        load_prediction_png_float(png_path)

    return sample_id


def validate_predictions_dir(
    pred_dir: Path,
    dataset_root: Path,
    expected_method: str | None = None,
    expected_eval_id: str | None = None,
    subset_sample_ids: Iterable[str] | None = None,
    check_image_content: bool = True,
) -> dict[str, Any]:
    """Validate a predictions/<method>/ directory against dataset_root and EVAL_PROTOCOL_V1."""
    pred_dir = Path(pred_dir).resolve()
    manifest_path = pred_dir / PREDICTION_MANIFEST_FILENAME
    rows = _read_jsonl(manifest_path)
    require(len(rows) > 0, f"Empty prediction manifest: {manifest_path}")

    dataset_index = load_dataset_index(dataset_root)
    eval_ids = {r.get("eval_id") for r in rows}
    methods = {r.get("method") for r in rows}
    require(len(eval_ids) == 1, f"Inconsistent eval_id values in {manifest_path}: {eval_ids}")
    require(len(methods) == 1, f"Inconsistent method values in {manifest_path}: {methods}")

    seen_ids: set[str] = set()
    for row in rows:
        sid = validate_prediction_record(
            row,
            pred_dir=pred_dir,
            dataset_index=dataset_index,
            expected_method=expected_method,
            expected_eval_id=expected_eval_id,
            check_image_content=check_image_content,
        )
        require(sid not in seen_ids, f"Duplicate sample_id in {manifest_path}: {sid}")
        seen_ids.add(sid)

    expected_ids = set(dataset_index["samples_by_id"].keys()) if subset_sample_ids is None else set(subset_sample_ids)
    require(expected_ids <= set(dataset_index["samples_by_id"].keys()), "subset_sample_ids contains unknown sample_id")
    missing_ids = sorted(expected_ids - seen_ids)
    extra_ids = sorted(seen_ids - expected_ids)
    require(not missing_ids and not extra_ids,
            f"Prediction coverage mismatch (missing={missing_ids[:5]}, extra={extra_ids[:5]})")

    return {
        "eval_id": next(iter(eval_ids)),
        "split": dataset_index["split"],
        "method": next(iter(methods)),
        "sample_count": len(seen_ids),
        "pred_dir": str(pred_dir),
    }


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    csv_path = Path(csv_path)
    require(csv_path.is_file(), f"Missing CSV file: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames is not None, f"Empty CSV or missing header: {csv_path}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    return fieldnames, rows


def validate_csv_schema(
    csv_path: Path,
    expected_columns: tuple[str, ...],
    forbidden_columns: tuple[str, ...] = (),
    exact_order: bool = True,
) -> list[dict[str, str]]:
    """Verify CSV header matches expected_columns and contains no forbidden_columns."""
    fieldnames, rows = _read_csv_rows(csv_path)
    if forbidden_columns:
        leaked = [c for c in fieldnames if c in forbidden_columns]
        require(not leaked, f"Forbidden columns in {csv_path}: {leaked}")
    if exact_order:
        require(tuple(fieldnames) == expected_columns,
                f"CSV columns mismatch in {csv_path}: {fieldnames} != {list(expected_columns)}")
    else:
        require(set(expected_columns) <= set(fieldnames),
                f"Missing CSV columns in {csv_path}: {sorted(set(expected_columns) - set(fieldnames))}")
    return rows


def validate_per_sample_metrics(csv_path: Path) -> int:
    """Validate metrics/per_sample_metrics.csv schema and row values."""
    rows = validate_csv_schema(csv_path, PER_SAMPLE_METRICS_COLUMNS)
    require(len(rows) > 0, f"Empty per_sample_metrics.csv: {csv_path}")
    for i, row in enumerate(rows, start=1):
        require(row["split"] in VALID_SPLITS, f"Row {i}: invalid split {row['split']!r}")
        require(row["method"] in VALID_METHODS, f"Row {i}: invalid method {row['method']!r}")
        require(row["variant"] in VALID_VARIANTS, f"Row {i}: invalid variant {row['variant']!r}")
        require(row["sample_id"] == make_sample_id(row["pair_id"], row["variant"]),
                f"Row {i}: sample_id mismatch {row['sample_id']!r}")
        require(row["group"] in VALID_GROUPS, f"Row {i}: invalid group {row['group']!r}")
        trans = row["transition_from_u"].strip()
        if trans != "":
            require(trans in VALID_TRANSITIONS, f"Row {i}: invalid transition_from_u {trans!r}")
    return len(rows)


def validate_per_pair_metrics(csv_path: Path) -> int:
    """Validate metrics/per_pair_metrics.csv schema and row values."""
    rows = validate_csv_schema(csv_path, PER_PAIR_METRICS_COLUMNS)
    require(len(rows) > 0, f"Empty per_pair_metrics.csv: {csv_path}")
    for i, row in enumerate(rows, start=1):
        require(row["split"] in VALID_SPLITS, f"Row {i}: invalid split {row['split']!r}")
        require(row["method"] in VALID_METHODS, f"Row {i}: invalid method {row['method']!r}")
        require(row["group"] in VALID_GROUPS, f"Row {i}: invalid group {row['group']!r}")
    return len(rows)


def validate_summary_table(csv_path: Path) -> int:
    """Validate metrics/summary_table.csv schema and method names."""
    rows = validate_csv_schema(csv_path, SUMMARY_TABLE_COLUMNS)
    require(len(rows) > 0, f"Empty summary_table.csv: {csv_path}")
    for i, row in enumerate(rows, start=1):
        require(row["method"] in VALID_METHODS, f"Row {i}: invalid method {row['method']!r}")
    return len(rows)


def validate_summary_metrics_json(json_path: Path) -> dict[str, Any]:
    """Validate metrics/summary_metrics.json required top-level structure."""
    data = _read_json(json_path)
    require(isinstance(data, dict), f"summary_metrics.json must be a JSON object: {json_path}")
    missing = [k for k in SUMMARY_METRICS_REQUIRED_KEYS if k not in data]
    require(not missing, f"Missing keys in {json_path}: {missing}")
    require(data["split"] in VALID_SPLITS, f"Invalid split in {json_path}: {data['split']!r}")
    require(isinstance(data["methods"], dict) and len(data["methods"]) > 0,
            f"methods must be a non-empty object in {json_path}")
    for method in data["methods"]:
        require(method in VALID_METHODS, f"Invalid method key {method!r} in {json_path}")
    return data


def _check_blind_path_no_leak(path_str: str, context: str) -> None:
    require(_is_nonempty_str(path_str), f"Empty blind image path in {context}")
    normalized = path_str.replace("\\", "/")
    require(not _LEAK_PATH_RE.search(normalized),
            f"Potential blinding leak in {context} path: {path_str!r}")


def validate_blind_reading_sheet(
    csv_path: Path,
    require_filled: bool = False,
    single_reader_val: bool = False,
) -> int:
    """Validate metrics/blind_reading_sheet.csv has no identity/method leaks."""
    rows = validate_csv_schema(
        csv_path,
        BLIND_READING_SHEET_COLUMNS,
        forbidden_columns=BLIND_READING_FORBIDDEN_COLUMNS,
    )
    require(len(rows) > 0, f"Empty blind_reading_sheet.csv: {csv_path}")
    seen: set[str] = set()
    for i, row in enumerate(rows, start=1):
        bid = row["blind_id"]
        require(_is_nonempty_str(bid) and bid not in seen, f"Duplicate or empty blind_id at row {i}: {bid!r}")
        seen.add(bid)
        _check_blind_path_no_leak(row["crop_image_path"], f"blind_reading_sheet row {i}")
        if require_filled:
            if single_reader_val:
                require(
                    _is_nonempty_str(row["reader_1_text"]),
                    f"Missing reader_1_text response at row {i} ({bid})",
                )
            else:
                require(
                    _is_nonempty_str(row["reader_1_text"]) and _is_nonempty_str(row["reader_2_text"]),
                    f"Missing reader response at row {i} ({bid})",
                )
    return len(rows)


def validate_blind_reading_key(json_path: Path, require_pred_sha256: bool = False) -> int:
    """Validate metrics/blind_reading_key.json mapping."""
    data = _read_json(json_path)
    require(isinstance(data, dict) and len(data) > 0, f"blind_reading_key.json must be non-empty dict: {json_path}")
    for bid, entry in data.items():
        require(_is_nonempty_str(bid) and isinstance(entry, dict), f"Invalid entry for {bid!r}")
        missing = [k for k in BLIND_READING_KEY_FIELDS if k not in entry]
        require(not missing, f"Missing keys for {bid}: {missing}")
        require(entry["split"] in VALID_SPLITS, f"Invalid split for {bid}: {entry['split']!r}")
        require(entry["method"] in VALID_METHODS, f"Invalid method for {bid}: {entry['method']!r}")
        require(entry["sample_id"] == make_sample_id(entry["pair_id"], entry["variant"]),
                f"sample_id mismatch for {bid}")
        if require_pred_sha256 or "pred_sha256" in entry:
            require(
                is_sha256_hex(entry.get("pred_sha256")),
                f"Invalid pred_sha256 for {bid}: {entry.get('pred_sha256')!r}",
            )
    return len(data)


def validate_blind_moire_sheet(csv_path: Path, require_filled: bool = False) -> int:
    """Validate metrics/blind_moire_sheet.csv schema, blinding, and choice values."""
    rows = validate_csv_schema(
        csv_path,
        BLIND_MOIRE_SHEET_COLUMNS,
        forbidden_columns=BLIND_READING_FORBIDDEN_COLUMNS + ("left_method", "right_method"),
    )
    require(len(rows) > 0, f"Empty blind_moire_sheet.csv: {csv_path}")
    seen: set[str] = set()
    for i, row in enumerate(rows, start=1):
        bid = row["moire_blind_id"]
        require(_is_nonempty_str(bid) and bid not in seen, f"Duplicate or empty moire_blind_id at row {i}: {bid!r}")
        seen.add(bid)
        _check_blind_path_no_leak(row["left_image_path"], f"blind_moire_sheet left row {i}")
        _check_blind_path_no_leak(row["right_image_path"], f"blind_moire_sheet right row {i}")
        choice = row["choice"].strip()
        if require_filled or choice != "":
            require(choice in VALID_MOIRE_CHOICES, f"Invalid moire choice at row {i}: {choice!r}")
    return len(rows)


def validate_blind_moire_key(json_path: Path) -> int:
    """Validate metrics/blind_moire_key.json mapping."""
    data = _read_json(json_path)
    require(isinstance(data, dict) and len(data) > 0, f"blind_moire_key.json must be non-empty dict: {json_path}")
    for bid, entry in data.items():
        require(_is_nonempty_str(bid) and isinstance(entry, dict), f"Invalid entry for {bid!r}")
        missing = [k for k in BLIND_MOIRE_KEY_FIELDS if k not in entry]
        require(not missing, f"Missing keys for {bid}: {missing}")
        require(entry["split"] in VALID_SPLITS, f"Invalid split for {bid}: {entry['split']!r}")
        require(entry["left_method"] in VALID_METHODS and entry["right_method"] in VALID_METHODS,
                f"Invalid methods for {bid}")
        require(entry["left_method"] != entry["right_method"], f"left_method equals right_method for {bid}")
        require(entry["sample_id"] == make_sample_id(entry["pair_id"], entry["variant"]),
                f"sample_id mismatch for {bid}")
        for sha_key in ("left_pred_sha256", "right_pred_sha256"):
            if sha_key in entry:
                require(
                    is_sha256_hex(entry[sha_key]),
                    f"Invalid {sha_key} for {bid}: {entry[sha_key]!r}",
                )
    return len(data)


def validate_adjudication_log(csv_path: Path) -> int:
    """Validate metrics/adjudication_log.csv schema."""
    rows = validate_csv_schema(csv_path, ADJUDICATION_LOG_COLUMNS)
    for i, row in enumerate(rows, start=1):
        require(_is_nonempty_str(row["blind_id"]), f"Empty blind_id at adjudication row {i}")
        require(_is_nonempty_str(row["sample_id"]), f"Empty sample_id at adjudication row {i}")
        require(row["method"] in VALID_METHODS, f"Invalid method at adjudication row {i}: {row['method']!r}")
        require(_is_nonempty_str(row["final_text"]), f"Empty final_text at adjudication row {i}")
        require(_is_nonempty_str(row["adjudicator"]), f"Empty adjudicator at adjudication row {i}")
        require(_is_nonempty_str(row["reason"]), f"Empty reason at adjudication row {i}")
    return len(rows)


def validate_metrics_dir(
    metrics_dir: Path,
    require_filled_blind: bool = False,
    require_filled_reading: bool | None = None,
    require_filled_moire: bool | None = None,
    single_reader_val: bool = False,
) -> dict[str, int]:
    """Validate all present EVAL_PROTOCOL_V1 files inside a metrics/ directory."""
    metrics_dir = Path(metrics_dir).resolve()
    require(metrics_dir.is_dir(), f"Missing metrics directory: {metrics_dir}")
    req_read = require_filled_blind if require_filled_reading is None else require_filled_reading
    req_moire = require_filled_blind if require_filled_moire is None else require_filled_moire

    if single_reader_val:
        splits_checked: set[str] = set()
        key_path = metrics_dir / "blind_reading_key.json"
        if key_path.exists():
            key_data = _read_json(key_path)
            if isinstance(key_data, dict):
                for entry in key_data.values():
                    if isinstance(entry, dict) and "split" in entry:
                        splits_checked.add(str(entry["split"]))
        summary_path = metrics_dir / "summary_metrics.json"
        if summary_path.exists():
            summary_data = _read_json(summary_path)
            if isinstance(summary_data, dict) and "split" in summary_data:
                splits_checked.add(str(summary_data["split"]))
        require(
            len(splits_checked) > 0 and splits_checked == {"val"},
            "single_reader_val is only allowed on split='val'",
        )

    checked: dict[str, int] = {}
    validators = {
        "per_sample_metrics.csv": validate_per_sample_metrics,
        "per_pair_metrics.csv": validate_per_pair_metrics,
        "summary_table.csv": validate_summary_table,
        "summary_metrics.json": lambda p: len(validate_summary_metrics_json(p)["methods"]),
        "blind_reading_sheet.csv": lambda p: validate_blind_reading_sheet(
            p,
            require_filled=req_read,
            single_reader_val=single_reader_val,
        ),
        "blind_reading_key.json": validate_blind_reading_key,
        "blind_moire_sheet.csv": lambda p: validate_blind_moire_sheet(p, require_filled=req_moire),
        "blind_moire_key.json": validate_blind_moire_key,
        "adjudication_log.csv": validate_adjudication_log,
    }
    for filename, fn in validators.items():
        path = metrics_dir / filename
        if path.exists():
            checked[filename] = fn(path)
    require(len(checked) > 0, f"No standard metrics files found in {metrics_dir}")
    return checked


def _expect_contract_error(name: str, fn: Any, substring: str) -> None:
    try:
        fn()
    except ContractError as exc:
        require(substring in str(exc), f"Negative test {name!r} raised unexpected message: {exc}")
    else:
        raise AssertionError(f"Negative test {name!r} unexpectedly succeeded")


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def run_self_test(val_root: Path | None = None, test_root: Path | None = None) -> None:
    """Run unit tests, positive/negative I/O contract tests, and real dataset index checks."""
    # 1. Unit tests: IDs, answer normalization, CER normalization, quantization, transitions
    assert make_sample_id("VAL-001", "v0") == "VAL-001_v0"
    assert parse_sample_id("TEST-100_v1") == ("TEST-100", "v1")
    assert make_composite_key("val", "VAL-001", "v0") == ("val", "VAL-001", "v0", "VAL-001_v0")
    assert normalize_answer(" ca\u0309nh ", "vi_tone") == "cảnh"
    assert is_answer_correct("ca\u0309nh", "cảnh", "vi_tone") is True
    assert is_answer_correct("canh", "cảnh", "vi_tone") is False
    assert is_answer_correct("57", "5.7", "decimal") is False
    assert is_answer_correct("5.7", "5.7", "decimal") is True
    assert normalize_answer("\u2212", "operator") == "-"
    assert is_answer_correct("\u2212", "-", "operator") is True
    assert is_answer_correct("=", "-", "operator") is False
    assert normalize_answer("<=", "compare") == "≤"
    assert normalize_answer(">=", "compare") == "≥"
    assert is_answer_correct("<=", "≤", "compare") is True
    assert is_answer_correct("<", "≤", "compare") is False
    assert is_answer_correct(UNREADABLE_LABEL, "canh", "vi_tone") is False
    assert normalize_cer_text("  a\u0301  b \r\n  c  ") == "á  b\nc"
    assert classify_transition(1, 0) == "correct_to_wrong"
    assert classify_transition(0, 1) == "wrong_to_correct"

    arr_f = np.array([[[-0.5, 0.5, 1.5]]], dtype=np.float32)
    padded = np.broadcast_to(arr_f, (384, 384, 3)).copy()
    arr_u8 = quantize_rgb_float_to_uint8(padded)
    assert arr_u8.dtype == np.uint8 and tuple(arr_u8[0, 0]) == (0, 128, 255)
    print("PASS unit tests (IDs, NFC/operator/compare/decimal normalization, CER, quantization, transitions)")

    # 2. Synthetic fixture positive + negative tests for predictions/ and metrics/
    with tempfile.TemporaryDirectory(prefix="io_contract_test_") as tmp:
        tmp_path = Path(tmp)
        ds_root = tmp_path / "mini_val"
        ds_root.mkdir()

        manifest_rows = []
        for idx in range(1, 41):
            pid = f"VAL-{idx:03d}"
            manifest_rows.append(
                {
                    "pair_id": pid,
                    "source_family_id": f"cs406-val40-v1:F{idx:03d}",
                    "split": "val",
                    "capture_batch": "B01" if idx <= 20 else "B02",
                    "group": "vi_tone",
                    "subtype": None,
                    "crop_xyxy": [124, 32, 508, 416],
                    "render_revision": 1,
                    "label_revision": 1,
                    "variants": [
                        {
                            "variant": "v0",
                            "target": "canh",
                            "item_id": f"IT0_{idx:03d}",
                            "capture_id": f"CAP0_{idx:03d}",
                            "alignment_id": f"AL0_{idx:03d}",
                            "pixel_eligible": True,
                            "reading_eligible": True,
                        },
                        {
                            "variant": "v1",
                            "target": "cảnh",
                            "item_id": f"IT1_{idx:03d}",
                            "capture_id": f"CAP1_{idx:03d}",
                            "alignment_id": f"AL1_{idx:03d}",
                            "pixel_eligible": True,
                            "reading_eligible": True,
                        },
                    ],
                }
            )
        (ds_root / "manifest.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
            encoding="utf-8",
        )
        ds_index = load_dataset_index(ds_root)
        assert ds_index["pair_count"] == 40 and ds_index["sample_count"] == 80

        # Positive predictions dir for model C and baseline U
        for method in ("C", "U"):
            pdir = tmp_path / f"pred_{method}"
            pdir.mkdir()
            dummy = np.full((384, 384, 3), 128, dtype=np.uint8)
            records = []
            for sid, sample in ds_index["samples_by_id"].items():
                png_name = f"{sid}.png"
                sha = save_prediction_png(dummy, pdir / png_name)
                records.append(
                    build_prediction_record(
                        eval_id="val40_test_eval",
                        dataset_sample=sample,
                        method=method,
                        pred_path=png_name,
                        pred_sha256=sha,
                        inference_ms=12.5,
                        run_id="C_seed42_run01" if method == "C" else None,
                        checkpoint_path="runs/train/C/best.pth" if method == "C" else None,
                        checkpoint_sha256=("a" * 64) if method == "C" else None,
                    )
                )
            (pdir / PREDICTION_MANIFEST_FILENAME).write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            res = validate_predictions_dir(pdir, ds_root, expected_method=method, expected_eval_id="val40_test_eval")
            assert res["sample_count"] == 80

        # Negative prediction tests
        c_dir = tmp_path / "pred_C"
        base_records = _read_jsonl(c_dir / PREDICTION_MANIFEST_FILENAME)

        def _write_mutated(mut_records: list[dict[str, Any]], target_dir: Path) -> None:
            (target_dir / PREDICTION_MANIFEST_FILENAME).write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in mut_records) + "\n",
                encoding="utf-8",
            )

        _expect_contract_error(
            "missing_sample",
            lambda: (_write_mutated(base_records[:-1], c_dir), validate_predictions_dir(c_dir, ds_root)),
            "coverage mismatch",
        )
        dup_records = list(base_records)
        dup_records[1] = dict(base_records[0])
        _expect_contract_error(
            "duplicate_sample",
            lambda: (_write_mutated(dup_records, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "Duplicate sample_id",
        )
        bad_split = [dict(r) for r in base_records]
        bad_split[0]["split"] = "pilot"
        _expect_contract_error(
            "pilot_split",
            lambda: (_write_mutated(bad_split, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "split mismatch",
        )
        bad_ckpt = [dict(r) for r in base_records]
        bad_ckpt[0]["checkpoint_sha256"] = None
        _expect_contract_error(
            "missing_ckpt_sha_for_C",
            lambda: (_write_mutated(bad_ckpt, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "checkpoint_sha256",
        )
        bad_sha = [dict(r) for r in base_records]
        bad_sha[0]["pred_sha256"] = "0" * 64
        _expect_contract_error(
            "pred_sha_mismatch",
            lambda: (_write_mutated(bad_sha, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "pred_sha256 mismatch",
        )
        bad_escape = [dict(r) for r in base_records]
        bad_escape[0]["pred_path"] = "../pred_U/VAL-001_v0.png"
        _expect_contract_error(
            "path_escape",
            lambda: (_write_mutated(bad_escape, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "Unsafe path",
        )
        bad_ms = [dict(r) for r in base_records]
        bad_ms[0]["inference_ms"] = True
        _expect_contract_error(
            "bool_inference_ms",
            lambda: (_write_mutated(bad_ms, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "inference_ms",
        )
        bad_crop = [dict(r) for r in base_records]
        bad_crop[0]["crop_xyxy"] = [0, 0, 384, 384]
        _expect_contract_error(
            "crop_mismatch",
            lambda: (_write_mutated(bad_crop, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "crop_xyxy mismatch",
        )

        # Baseline with non-null checkpoint_sha256 must fail
        u_dir = tmp_path / "pred_U"
        u_records = _read_jsonl(u_dir / PREDICTION_MANIFEST_FILENAME)
        u_bad = [dict(r) for r in u_records]
        u_bad[0]["checkpoint_sha256"] = "b" * 64
        _expect_contract_error(
            "baseline_with_ckpt_sha",
            lambda: (_write_mutated(u_bad, u_dir), validate_predictions_dir(u_dir, ds_root)),
            "checkpoint_sha256=null",
        )

        # Wrong PNG dimensions and non-RGB mode must fail
        _write_mutated(base_records, c_dir)
        Image.new("L", (384, 384), 128).save(c_dir / "VAL-001_v0.png")
        bad_sha_gray = [dict(r) for r in base_records]
        bad_sha_gray[0]["pred_sha256"] = sha256_file(c_dir / "VAL-001_v0.png")
        _expect_contract_error(
            "grayscale_png",
            lambda: (_write_mutated(bad_sha_gray, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "Expected RGB mode",
        )
        Image.new("RGB", (256, 256), (128, 128, 128)).save(c_dir / "VAL-001_v0.png")
        bad_sha_size = [dict(r) for r in base_records]
        bad_sha_size[0]["pred_sha256"] = sha256_file(c_dir / "VAL-001_v0.png")
        _expect_contract_error(
            "wrong_png_size",
            lambda: (_write_mutated(bad_sha_size, c_dir), validate_predictions_dir(c_dir, ds_root)),
            "Expected size (384, 384)",
        )

        # Metrics dir positive & negative tests
        mdir = tmp_path / "metrics"
        mdir.mkdir()
        _write_csv(
            mdir / "per_sample_metrics.csv",
            PER_SAMPLE_METRICS_COLUMNS,
            [
                {
                    "eval_id": "val40_test_eval",
                    "split": "val",
                    "method": "C",
                    "sample_id": "VAL-001_v0",
                    "pair_id": "VAL-001",
                    "source_family_id": "cs406-val40-v1:F001",
                    "variant": "v0",
                    "group": "vi_tone",
                    "subtype": "",
                    "capture_batch": "B01",
                    "marker_count": "",
                    "pixel_eligible": "True",
                    "reading_eligible": "True",
                    "valid_px_count": "147456",
                    "mse": "0.005",
                    "psnr": "23.01",
                    "ssim": "0.92",
                    "gt_target": "canh",
                    "pred_target_raw": "canh",
                    "pred_target_norm": "canh",
                    "is_correct": "1",
                    "u_correct": "1",
                    "transition_from_u": "correct_to_correct",
                }
            ],
        )
        _write_csv(
            mdir / "per_pair_metrics.csv",
            PER_PAIR_METRICS_COLUMNS,
            [
                {
                    "eval_id": "val40_test_eval",
                    "split": "val",
                    "method": "C",
                    "pair_id": "VAL-001",
                    "source_family_id": "cs406-val40-v1:F001",
                    "group": "vi_tone",
                    "subtype": "",
                    "capture_batch": "B01",
                    "pair_reading_eligible": "True",
                    "v0_correct": "1",
                    "v1_correct": "1",
                    "pair_correct": "1",
                }
            ],
        )
        _write_csv(
            mdir / "summary_table.csv",
            SUMMARY_TABLE_COLUMNS,
            [
                {
                    "method": "C",
                    "n_pixel": "80",
                    "n_read": "80",
                    "n_pair": "40",
                    "n_harm": "75",
                    "psnr_mean": "23.5",
                    "psnr_inf_count": "0",
                    "ssim_mean": "0.91",
                    "acc_target_pct": "95.0",
                    "pair_acc_pct": "92.5",
                    "harm_rate_pct": "1.33",
                    "harm_num": "1",
                    "harm_den": "75",
                }
            ],
        )
        (mdir / "summary_metrics.json").write_text(
            json.dumps(
                {
                    "eval_id": "val40_test_eval",
                    "split": "val",
                    "methods": {"C": {"acc_target_pct": 95.0}},
                    "rq1_delta_c_minus_b": {},
                    "rq2_summary": {},
                    "rq3_subgroups": {},
                }
            ),
            encoding="utf-8",
        )
        _write_csv(
            mdir / "blind_reading_sheet.csv",
            BLIND_READING_SHEET_COLUMNS,
            [
                {
                    "blind_id": "BL-0001",
                    "crop_image_path": "crops/BL-0001.png",
                    "reader_1_text": "canh",
                    "reader_2_text": "canh",
                    "notes": "",
                }
            ],
        )
        (mdir / "blind_reading_key.json").write_text(
            json.dumps(
                {
                    "BL-0001": {
                        "eval_id": "val40_test_eval",
                        "split": "val",
                        "method": "C",
                        "sample_id": "VAL-001_v0",
                        "pair_id": "VAL-001",
                        "source_family_id": "cs406-val40-v1:F001",
                        "variant": "v0",
                        "gt_target": "canh",
                    }
                }
            ),
            encoding="utf-8",
        )
        _write_csv(
            mdir / "blind_moire_sheet.csv",
            BLIND_MOIRE_SHEET_COLUMNS,
            [
                {
                    "moire_blind_id": "MB-0001",
                    "left_image_path": "moire_crops/MB-0001_L.png",
                    "right_image_path": "moire_crops/MB-0001_R.png",
                    "choice": "left_cleaner",
                }
            ],
        )
        (mdir / "blind_moire_key.json").write_text(
            json.dumps(
                {
                    "MB-0001": {
                        "eval_id": "val40_test_eval",
                        "split": "val",
                        "sample_id": "VAL-001_v0",
                        "pair_id": "VAL-001",
                        "source_family_id": "cs406-val40-v1:F001",
                        "variant": "v0",
                        "left_method": "C",
                        "right_method": "B",
                    }
                }
            ),
            encoding="utf-8",
        )
        _write_csv(
            mdir / "adjudication_log.csv",
            ADJUDICATION_LOG_COLUMNS,
            [
                {
                    "blind_id": "BL-0002",
                    "sample_id": "VAL-001_v1",
                    "method": "B",
                    "reader_1_text": "canh",
                    "reader_2_text": "cảnh",
                    "final_text": "cảnh",
                    "adjudicator": "Sơn",
                    "reason": "Dấu hỏi rõ ở góc phóng đại",
                }
            ],
        )
        checked_metrics = validate_metrics_dir(mdir, require_filled_blind=True)
        assert len(checked_metrics) == 9

        # Additional positive & negative checks: single_reader_val, allow_unfilled_moire, pred_sha256, adjudication fields
        _write_csv(
            mdir / "blind_reading_sheet.csv",
            BLIND_READING_SHEET_COLUMNS,
            [
                {
                    "blind_id": "BL-0001",
                    "crop_image_path": "crops/BL-0001.png",
                    "reader_1_text": "canh",
                    "reader_2_text": "",
                    "notes": "",
                }
            ],
        )
        _write_csv(
            mdir / "blind_moire_sheet.csv",
            BLIND_MOIRE_SHEET_COLUMNS,
            [
                {
                    "moire_blind_id": "MB-0001",
                    "left_image_path": "moire_crops/MB-0001_L.png",
                    "right_image_path": "moire_crops/MB-0001_R.png",
                    "choice": "",
                }
            ],
        )
        checked_sr = validate_metrics_dir(
            mdir,
            require_filled_reading=True,
            require_filled_moire=False,
            single_reader_val=True,
        )
        assert checked_sr["blind_reading_sheet.csv"] == 1 and checked_sr["blind_moire_sheet.csv"] == 1

        _expect_contract_error(
            "single_reader_requires_r1",
            lambda: validate_blind_reading_sheet(mdir / "blind_reading_sheet.csv", require_filled=True, single_reader_val=False),
            "Missing reader response",
        )
        _expect_contract_error(
            "unfilled_moire_rejected_when_required",
            lambda: validate_metrics_dir(
                mdir,
                require_filled_reading=True,
                require_filled_moire=True,
                single_reader_val=True,
            ),
            "Invalid moire choice",
        )

        # Reject single_reader_val when split == 'test'
        (mdir / "summary_metrics.json").write_text(
            json.dumps(
                {
                    "eval_id": "test100_eval",
                    "split": "test",
                    "methods": {"C": {"acc_target_pct": 95.0}},
                    "rq1_delta_c_minus_b": {},
                    "rq2_summary": {},
                    "rq3_subgroups": {},
                }
            ),
            encoding="utf-8",
        )
        _expect_contract_error(
            "single_reader_on_test",
            lambda: validate_metrics_dir(mdir, require_filled_reading=True, require_filled_moire=False, single_reader_val=True),
            "single_reader_val is only allowed on split='val'",
        )

        # Reject invalid pred_sha256 in blind_reading_key.json
        bad_key_path = mdir / "bad_reading_key.json"
        bad_key_path.write_text(
            json.dumps(
                {
                    "BL-0001": {
                        "eval_id": "val40_test_eval",
                        "split": "val",
                        "method": "C",
                        "sample_id": "VAL-001_v0",
                        "pair_id": "VAL-001",
                        "source_family_id": "cs406-val40-v1:F001",
                        "variant": "v0",
                        "gt_target": "canh",
                        "pred_sha256": "not-a-sha256",
                    }
                }
            ),
            encoding="utf-8",
        )
        _expect_contract_error("bad_key_pred_sha", lambda: validate_blind_reading_key(bad_key_path), "Invalid pred_sha256")

        # Reject missing adjudicator/reason in adjudication_log.csv
        bad_adj = mdir / "bad_adj.csv"
        _write_csv(
            bad_adj,
            ADJUDICATION_LOG_COLUMNS,
            [
                {
                    "blind_id": "BL-0002",
                    "sample_id": "VAL-001_v1",
                    "method": "B",
                    "reader_1_text": "canh",
                    "reader_2_text": "cảnh",
                    "final_text": "cảnh",
                    "adjudicator": "",
                    "reason": "Rõ dấu",
                }
            ],
        )
        _expect_contract_error("adj_missing_adjudicator", lambda: validate_adjudication_log(bad_adj), "Empty adjudicator")

        # Restore valid dual-reader sheets on mdir before running leak tests
        _write_csv(
            mdir / "blind_reading_sheet.csv",
            BLIND_READING_SHEET_COLUMNS,
            [
                {
                    "blind_id": "BL-0001",
                    "crop_image_path": "crops/BL-0001.png",
                    "reader_1_text": "canh",
                    "reader_2_text": "canh",
                    "notes": "",
                }
            ],
        )

        # Negative blinding tests
        leak_col = mdir / "leak_col.csv"
        _write_csv(
            leak_col,
            BLIND_READING_SHEET_COLUMNS + ("method",),
            [
                {
                    "blind_id": "BL-0001",
                    "crop_image_path": "crops/BL-0001.png",
                    "reader_1_text": "canh",
                    "reader_2_text": "canh",
                    "notes": "",
                    "method": "C",
                }
            ],
        )
        _expect_contract_error("blind_forbidden_col", lambda: validate_blind_reading_sheet(leak_col), "Forbidden columns")

        leak_path = mdir / "leak_path.csv"
        _write_csv(
            leak_path,
            BLIND_READING_SHEET_COLUMNS,
            [
                {
                    "blind_id": "BL-0001",
                    "crop_image_path": "crops/C/VAL-001_v0.png",
                    "reader_1_text": "canh",
                    "reader_2_text": "canh",
                    "notes": "",
                }
            ],
        )
        _expect_contract_error("blind_path_leak", lambda: validate_blind_reading_sheet(leak_path), "Potential blinding leak")
        print("PASS synthetic fixture contract + 13 negative tests")

    # 3. Validate real repository datasets when provided
    for label, root in (("Val40", val_root), ("Test100", test_root)):
        if root is not None and Path(root).exists():
            info = load_dataset_index(Path(root))
            print(f"PASS dataset index {label}: split={info['split']}, {info['pair_count']} pairs / {info['sample_count']} samples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run unit, fixture, and dataset index self-tests")
    parser.add_argument("--val-root", type=Path, default=None, help="Path to Val40_v1 root for --self-test")
    parser.add_argument("--test-root", type=Path, default=None, help="Path to Test100_v1 root for --self-test")
    parser.add_argument("--validate-predictions", type=Path, default=None, help="Path to predictions/<method>/ directory")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Path to Val40_v1 or Test100_v1 root")
    parser.add_argument("--method", type=str, default=None, help="Expected method code (U/G/Med/P/A/B/C/B_m)")
    parser.add_argument("--eval-id", type=str, default=None, help="Expected eval_id")
    parser.add_argument("--validate-metrics", type=Path, default=None, help="Path to metrics/ directory")
    parser.add_argument("--require-filled-blind", action="store_true", help="Require non-empty blind sheet responses")
    parser.add_argument(
        "--single-reader-val",
        action="store_true",
        help="Validate Val40 single-reader blind sheet (only allowed when split='val')",
    )
    parser.add_argument(
        "--allow-unfilled-moire",
        action="store_true",
        help="Allow empty choice cells in blind_moire_sheet.csv when --require-filled-blind is set",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test(val_root=args.val_root, test_root=args.test_root)
    elif args.validate_predictions is not None:
        require(args.dataset_root is not None, "--dataset-root is required with --validate-predictions")
        res = validate_predictions_dir(
            args.validate_predictions,
            args.dataset_root,
            expected_method=args.method,
            expected_eval_id=args.eval_id,
        )
        print(f"PASS predictions: eval_id={res['eval_id']}, split={res['split']}, "
              f"method={res['method']}, samples={res['sample_count']}")
    elif args.validate_metrics is not None:
        req_read = args.require_filled_blind
        req_moire = args.require_filled_blind and not args.allow_unfilled_moire
        checked = validate_metrics_dir(
            args.validate_metrics,
            require_filled_blind=args.require_filled_blind,
            require_filled_reading=req_read,
            require_filled_moire=req_moire,
            single_reader_val=args.single_reader_val,
        )
        print(f"PASS metrics: {checked}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
