import json
from pathlib import Path
from .io_contract import load_dataset_index, checked_relative_path, make_sample_id, save_prediction_png, CANVAS_SIZE
from PIL import Image
import numpy as np 
from .io_contract import LOCKED_CROP_SIZE as CROP_SIZE

def load_manifest(dataset_root, check_exists=False): 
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
            r_path = resolve_path(row, "R")
            m_path = resolve_path(row, "M")

            for v in row["variants"]: 
                variant = v["variant"] 
                sample_id = make_sample_id(pair_id, variant)
                ds_index["samples_by_id"][sample_id].update({
                    "roi_xyxy_in_crop": roi_xyxy_in_crop, 
                    "R_path": r_path, 
                    "M_path": m_path, 
                    "camera_path": resolve_path(v, "camera"), 
                    "clean_path": resolve_path(v, "clean"), 
                    "clean_crop_path": resolve_path(v, "clean_crop"), 
                    "V_path": resolve_path(v, "V"),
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
