import json, csv 
from pathlib import Path
from .io_contract import load_dataset_index, checked_relative_path, make_sample_id, save_prediction_png, CANVAS_SIZE
from PIL import Image
import numpy as np 
from .io_contract import LOCKED_CROP_SIZE as CROP_SIZE

def _as_dict(value):
    return value if isinstance(value, dict) else {}


def load_manifest(dataset_root, check_exists=False, load_native_meta=True): 
    root = Path(dataset_root).resolve()
    manifest_path = root / "manifest.jsonl"
    ds_index = load_dataset_index(root)

    def resolve_path(obj, key):
        rel_path = obj[key]["path"]
        full_path = checked_relative_path(root, rel_path)
        if check_exists and not full_path.is_file(): 
            raise FileNotFoundError(f"Không tìm thấy file ({key}): {full_path}")

        return full_path

    with manifest_path.open("r", encoding="utf-8") as f: 
        for num_line, line in enumerate(f, start=1): 
            line = line.strip()
            if not line: 
                continue 

            row = json.loads(line)
            pair_id = row["pair_id"]
            roi_xyxy_in_crop = list(row["roi_xyxy_in_crop"])
            roi_bbox = list(row["roi_bbox"])
            r_path = resolve_path(row, "R")
            m_path = resolve_path(row, "M")
            native_metadata_path = (
                resolve_path(row, "native_metadata") if "native_metadata" in row else None 
            )

            scene = {}
            alignments_by_id = {}
            if load_native_meta and native_metadata_path is not None and native_metadata_path.is_file(): 
                nm = json.loads(native_metadata_path.read_text(encoding="utf-8"))

                scene = _as_dict(_as_dict(_as_dict(nm.get("render")).get("info")).get("scene"))
                alignments_by_id = {
                    a["id"]: a for a in (nm.get("alignments") or []) if isinstance(a, dict) and "id" in a
                }

            for v in row["variants"]: 
                variant = v["variant"] 
                sample_id = make_sample_id(pair_id, variant)

                qc_raw = v.get("qc")
                if qc_raw is None: 
                    qc_data = {}
                elif not isinstance(qc_raw, dict): 
                    raise ValueError(f"Trường qc của {sample_id} không phải là dict, nhận được {type(qc_raw).__name__}")
                else: 
                    qc_data = qc_raw.copy()
                    qc_data["issues"] = list(qc_raw.get("issues") or [])

                al_meta = _as_dict(_as_dict(alignments_by_id.get(v["alignment_id"])).get("meta"))
                marker_ids = al_meta.get("marker_ids")
                existing_mc = ds_index["samples_by_id"][sample_id].get("marker_count")
                marker_count = len(marker_ids) if isinstance(marker_ids, list) else existing_mc
                footprint_px = _as_dict(_as_dict(al_meta.get("local")).get("footprint")).get("footprint_px")

                ds_index["samples_by_id"][sample_id].update({
                    "roi_xyxy_in_crop": roi_xyxy_in_crop, 
                    "roi_bbox": roi_bbox, 
                    "transcript_path": resolve_path(v, "transcript") if v.get("transcript") is not None else None, 
                    "native_metadata_path": native_metadata_path, 
                    "R_path": r_path, 
                    "M_path": m_path, 
                    "camera_path": resolve_path(v, "camera"), 
                    "clean_path": resolve_path(v, "clean"), 
                    "clean_crop_path": resolve_path(v, "clean_crop"), 
                    "V_path": resolve_path(v, "V"),
                    "qc": qc_data, 
                    "marker_count": marker_count,
                    "reprojection_fit_mean": al_meta.get("reprojection_fit_mean"),
                    "footprint_px": list(footprint_px) if isinstance(footprint_px, list) else None,
                    "font": scene.get("font"),
                    "font_px": scene.get("font_px"),
                    "style_id": scene.get("style_id"),
                })

    return ds_index

def crop_array(arr, crop_xyxy): 
    if len(crop_xyxy) != 4: 
        raise ValueError(f"crop_xyxy phải có đúng 4 phần tử [x0, y0, x1, y1], nhận được: {crop_xyxy}")
    
    x0, y0, x1, y1 = crop_xyxy
    h, w = arr.shape[:2]

    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h): 
        raise ValueError(f"crop_xyxy={crop_xyxy} nằm ngoài biên ảnh (width={w}, height={h})")

    return arr[y0:y1, x0:x1].copy()

def load_rgb_crop(path, crop_xyxy): 
    with Image.open(path) as img: 
        if img.mode != "RGB": 
            raise ValueError(f"Ảnh {path} phải ở mode 'RGB', nhận được '{img.mode}'")

        if img.size != CANVAS_SIZE: 
            raise ValueError(f"Ảnh {path} phải có kích thước {CANVAS_SIZE}, nhận được {img.size}")

        arr = np.asarray(img, dtype=np.float32) / 255.0 

    cropped = crop_array(arr, crop_xyxy)

    expected_shape = (CROP_SIZE[1], CROP_SIZE[0], 3)
    if cropped.shape != expected_shape: 
        raise ValueError(f"Crop từ {path} có shape {cropped.shape}, kỳ vọng {expected_shape}")
    
    return cropped

def load_mask_crop(path, crop_xyxy): 
    with Image.open(path) as img: 
        if img.mode != "L": 
            raise ValueError(f"Ảnh {path} phải ở mode 'L', nhận được '{img.mode}'")

        if img.size != CANVAS_SIZE: 
            raise ValueError(f"Ảnh {path} phải có kích thước {CANVAS_SIZE}, nhận được {img.size}")

        arr = np.asarray(img)

    if not np.isin(arr, (0, 255)).all(): 
        bad_vals = np.unique(arr[~np.isin(arr, (0, 255))])
        raise ValueError(f"Mask {path} không phải nhị phân 0/255, phát hiện giá trị lạ: {bad_vals.tolist()}")

    mask = arr > 0 
    cropped = crop_array(mask, crop_xyxy)

    if cropped.shape != (CROP_SIZE[1], CROP_SIZE[0]): 
        raise ValueError(f"Mask crop từ {path} có shape {cropped.shape}, kỳ vọng {CROP_SIZE}")
    
    return cropped

def load_sample_tensors(sample_record, load_clean=True, load_mask=True): 
    crop_xyxy = sample_record["crop_xyxy"]

    tensors = {}

    tensors["camera"] = load_rgb_crop(sample_record["camera_path"], crop_xyxy)

    if load_clean: 
        tensors["clean"] = load_rgb_crop(sample_record["clean_path"], crop_xyxy)

    if load_mask: 
        tensors["R"] = load_mask_crop(sample_record["R_path"], crop_xyxy)
        tensors["M"] = load_mask_crop(sample_record["M_path"], crop_xyxy)
        tensors["V"] = load_mask_crop(sample_record["V_path"], crop_xyxy)

    return tensors

def audit_dataset_integrity(ds_index, subset_pair_ids=None, check_qc_csv=True):
    pairs_by_id = ds_index["pairs_by_id"]
    samples_by_id = ds_index["samples_by_id"]

    if subset_pair_ids is None:
        pair_ids = list(pairs_by_id.keys())
    else:
        pair_ids = list(dict.fromkeys(subset_pair_ids))
        if not pair_ids:
            raise ValueError("subset_pair_ids không được rỗng")

    errors = []
    warnings = []
    v_full_valid_count = 0
    min_valid_ratio = None
    pixel_eligible_count = 0
    reading_eligible_count = 0
    per_sample_valid_px = {}

    qc_csv_path = None
    qc_csv_by_sid = None
    qc_mismatches = 0

    def _parse_bool(raw_val, col_name, sid_csv, csv_name):
        low = raw_val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        errors.append(f"{csv_name} ({sid_csv}): {col_name} không hợp lệ: {raw_val!r}")
        return None

    if check_qc_csv:
        qc_candidates = sorted(Path(ds_index["root"]).glob("QC_*.csv"))
        if not qc_candidates:
            warnings.append("Không tìm thấy file QC_*.csv để đối chiếu chéo")
        else:
            qc_csv_path = qc_candidates[0]
            qc_csv_by_sid = {}
            with qc_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row_idx, csv_row in enumerate(csv.DictReader(f), start=2):
                    sid_csv = make_sample_id(csv_row["pair_id"].strip(), csv_row["variant"].strip())
                    if sid_csv in qc_csv_by_sid:
                        errors.append(f"{qc_csv_path.name} dòng {row_idx}: trùng sample_id {sid_csv}")
                        continue

                    qc_csv_by_sid[sid_csv] = {
                        "batch": csv_row["batch"].strip(),
                        "group": csv_row["group"].strip(),
                        "pixel_eligible": _parse_bool(csv_row["pixel_eligible"], "pixel_eligible", sid_csv, qc_csv_path.name),
                        "reading_eligible": _parse_bool(csv_row["reading_eligible"], "reading_eligible", sid_csv, qc_csv_path.name),
                        "moire": csv_row["moire"].strip(),
                        "readability": csv_row["readability"].strip(),
                        "target_affected": csv_row["target_affected"].strip(),
                    }

    for pair_id in pair_ids:
        # 1. Kiểm pair_id có tồn tại trong ds_index["pairs_by_id"] không
        if pair_id not in pairs_by_id:
            errors.append(f"Không tìm thấy pair_id trong dataset: {pair_id!r}")
            continue

        pair_entry = pairs_by_id[pair_id]
        variants = pair_entry.get("variants")

        # 2. Kiểm variants có đủ cả "v0" và "v1" (và không dư biến thể lạ)
        if not isinstance(variants, dict):
            errors.append(f"{pair_id}: trường variants không phải dict")
            continue

        missing_vars = [v for v in ("v0", "v1") if v not in variants]
        extra_vars = [v for v in variants if v not in ("v0", "v1")]

        if missing_vars or extra_vars:
            errors.append(f"{pair_id}: biến thể không hợp lệ (thiếu={missing_vars}, thừa={extra_vars})")
            continue

        s0, s1 = variants["v0"], variants["v1"]

        # 3. Kiểm đồng bộ thông tin dùng chung giữa v0 và v1 trong cùng cặp
        for shared_key in ("source_family_id", "crop_xyxy", "R_path", "M_path", "roi_bbox", "roi_xyxy_in_crop"):
            if s0.get(shared_key) != s1.get(shared_key):
                errors.append(
                    f"{pair_id}: v0 và v1 không khớp {shared_key} "
                    f"({s0.get(shared_key)!r} != {s1.get(shared_key)!r})"
                )

        # 4. Kiểm tọa độ roi_xyxy_in_crop khớp với roi_bbox - crop_xyxy[:2]
        if s0.get("roi_bbox") is not None and s0.get("roi_xyxy_in_crop") is not None:
            x0, y0, _, _ = s0["crop_xyxy"]
            rx0, ry0, rx1, ry1 = s0["roi_bbox"]

            expected_roi_in_crop = [rx0 - x0, ry0 - y0, rx1 - x0, ry1 - y0]
            if s0["roi_xyxy_in_crop"] != expected_roi_in_crop:
                errors.append(
                    f"{pair_id}: roi_xyxy_in_crop={s0['roi_xyxy_in_crop']} "
                    f"không khớp expected={expected_roi_in_crop}"
                )

        pair_tensors = {}
        for var_name, sample in (("v0", s0), ("v1", s1)):
            expected_sid = make_sample_id(pair_id, var_name)
            sid = sample.get("sample_id") or expected_sid
            if sample.get("sample_id") != expected_sid or expected_sid not in samples_by_id:
                errors.append(f"{pair_id}_{var_name}: lệch sample_id ({sample.get('sample_id')!r} != {expected_sid!r})")

            tensors = load_sample_tensors(sample, load_clean=True, load_mask=True)
            pair_tensors[var_name] = tensors

            R, M, V = tensors["R"], tensors["M"], tensors["V"]

            # 5. Kiểm tra V
            valid_px = int(V.sum())
            valid_ratio = float(valid_px / V.size)
            per_sample_valid_px[sid] = valid_px
            min_valid_ratio = valid_ratio if min_valid_ratio is None else min(min_valid_ratio, valid_ratio)

            if sample.get("pixel_eligible"):
                pixel_eligible_count += 1
            if sample.get("reading_eligible"):
                reading_eligible_count += 1

            if valid_px == 0:
                errors.append(f"{sid}: V không có pixel hợp lệ nào")
            elif valid_ratio < 1.0:
                warnings.append(f"{sid}: V chỉ hợp lệ {valid_ratio:.2%}")
            else:
                v_full_valid_count += 1

            # 6. Kiểm tra quan hệ R, M, V
            if not R.any():
                errors.append(f"{sid}: mask R bị rỗng")
            if (R & ~V).any():
                errors.append(f"{sid}: R lọt ra ngoài vùng hợp lệ V")
            if not M.any():
                errors.append(f"{sid}: mask M bị rỗng")
            if (M & ~R).any():
                errors.append(f"{sid}: M lọt ra ngoài R")
            rx0, ry0, rx1, ry1 = [int(v) for v in sample["roi_xyxy_in_crop"]]
            expected_r = np.zeros_like(R)
            expected_r[ry0:ry1, rx0:rx1] = True
            if not np.array_equal(R, expected_r):
                errors.append(f"{sid}: mask R không khớp hộp roi_xyxy_in_crop={sample['roi_xyxy_in_crop']}")

            # 7. Kiểm clean crop khớp labels/.../clean_crop_v{0|1}.png
            with Image.open(sample["clean_crop_path"]) as im:
                if im.mode != "RGB":
                    errors.append(f"{sid}: clean_crop_path phải ở mode 'RGB', nhận được {im.mode!r}")
                elif im.size != CROP_SIZE:
                    errors.append(f"{sid}: clean_crop_path phải có kích thước {CROP_SIZE}, nhận được {im.size}")
                else:
                    ref_clean = np.asarray(im, dtype=np.float32) / 255.0
                    if not np.array_equal(tensors["clean"], ref_clean):
                        errors.append(f"{sid}: clean cắt từ full không khớp clean_crop_path")

            # 8. Kiểm tra target trong transcript
            t_path = sample.get("transcript_path")
            if t_path is not None:
                t_path = Path(t_path)
                if not t_path.is_file():
                    errors.append(f"{sid}: không tìm thấy file transcript: {t_path}")
                else:
                    transcript_text = t_path.read_text(encoding="utf-8")
                    if sample["target"] not in transcript_text:
                        errors.append(f"{sid}: target {sample['target']!r} không xuất hiện trong {t_path.name}")

            # 9. Đối chiếu chéo QC_*.csv với manifest.jsonl
            if qc_csv_by_sid is not None:
                csv_row = qc_csv_by_sid.get(sid)
                if csv_row is None:
                    qc_mismatches += 1
                    errors.append(f"{sid}: thiếu dòng tương ứng trong {qc_csv_path.name}")
                else:
                    qc_manifest = sample.get("qc") or {}
                    comparisons = (
                        ("batch", sample.get("capture_batch"), csv_row["batch"]),
                        ("group", sample.get("group"), csv_row["group"]),
                        ("pixel_eligible", sample.get("pixel_eligible"), csv_row["pixel_eligible"]),
                        ("reading_eligible", sample.get("reading_eligible"), csv_row["reading_eligible"]),
                        ("moire", qc_manifest.get("moire"), csv_row["moire"]),
                        ("readability", qc_manifest.get("readability"), csv_row["readability"]),
                        ("target_affected", qc_manifest.get("target_affected"), csv_row["target_affected"]),
                    )
                    for field_name, manifest_val, csv_val in comparisons:
                        if manifest_val != csv_val:
                            qc_mismatches += 1
                            errors.append(
                                f"{sid}: lệch {field_name} giữa manifest ({manifest_val!r}) "
                                f"và {qc_csv_path.name} ({csv_val!r})"
                            )

        # 10. Kiểm cấp cặp: khác biệt clean_v0 vs clean_v1 khớp mask M
        actual_diff = (pair_tensors["v0"]["clean"] != pair_tensors["v1"]["clean"]).any(axis=2)
        if not np.array_equal(actual_diff, pair_tensors["v0"]["M"]):
            errors.append(f"{pair_id}: khác biệt (clean_v0 != clean_v1) không khớp mask M")

    return {
        "passed": len(errors) == 0,
        "split": ds_index["split"],
        "checked_pairs": len(pair_ids),
        "checked_samples": len(per_sample_valid_px),
        "v_full_valid_count": v_full_valid_count,
        "min_valid_ratio": min_valid_ratio,
        "pixel_eligible_count": pixel_eligible_count,
        "reading_eligible_count": reading_eligible_count,
        "qc_csv_checked": qc_csv_path is not None,
        "qc_csv_mismatches": qc_mismatches,
        "per_sample_valid_px": per_sample_valid_px,
        "warnings": warnings,
        "errors": errors,
    }

if __name__ == "__main__": 
    ds = load_manifest("data/val/Val40_v1", check_exists=True)
    print(len(ds["samples_by_id"]))
    print(ds["samples_by_id"]["VAL-001_v0"])

    sample = ds["samples_by_id"]["VAL-001_v0"]
    tensors = load_sample_tensors(sample)

    print("-"*50)
    for name, arr in tensors.items():
        print(f"{name:6s}: shape={arr.shape}, dtype={arr.dtype}")

    with Image.open(sample["clean_crop_path"]) as img: 
        ref_clean_crop = np.asarray(img, dtype=np.float32) / 255.0 

    assert np.array_equal(tensors["clean"], ref_clean_crop), f"Tọa độ cắt không khớp"

    R, M, V = tensors["R"], tensors["M"], tensors["V"]
    assert M.any(), "Mask M bị rỗng!"
    assert not (M & ~R).any(), "Có pixel của M lọt ra ngoài R!"
    assert not (R & ~V).any(), "Có pixel của R lọt ra ngoài vùng hợp lệ V!"
    print("PASS: clean crop khớp 100% và quan hệ R/M/V hợp lệ!")

    out_path = Path("runs/eval/val/val40_step1_test/predictions/U/VAL-001_v0.png")
    file_sha256 = save_prediction_png(tensors["camera"], out_path)

    print(f"Đã lưu {out_path} | sha256={file_sha256}")
