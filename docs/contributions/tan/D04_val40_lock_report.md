# Báo cáo Nghiệm thu D04 — Chốt Bộ chấm và Bộ lọc trên `Val40_v1`

- **Hạng mục công việc:** `D04` (*Stage 9 · Tuần 3*)
- **Người thực hiện:** Phạm Duy Tân
- **Bàn giao cho:** Phan Vũ Quốc Thắng (`T05`, `T07`) và làm cấu hình khóa cho `D05` (`Test100`)
- **Giao thức áp dụng:** `EVAL_PROTOCOL_V1` — [eval_protocol_locked.json](../../../configs/eval/eval_protocol_locked.json)
- **Nguyên tắc chống rò rỉ (Data Leakage):** Toàn bộ quá trình quét tham số, chấm đọc mù và xếp hạng trong `D04` chỉ thực hiện trên `data/val/Val40_v1` (`split="val"`). Tuyệt đối chưa mở, chưa suy luận và chưa chạy đánh giá trên `data/test/Test100_v1` (`runs/eval/test/` vẫn chỉ có thư mục giữ chỗ `eval_id_mau`).

---

## 1. Môi trường & Thông số Bộ chấm đã khóa (`eval_protocol_locked.json`)

Trích từ `runs/eval/val/val40_d04_locked/metrics/eval_run_log.json` và [eval_protocol_locked.json](../../../configs/eval/eval_protocol_locked.json):

| Hạng mục khóa | Giá trị chốt chính thức | Ghi chú kỹ thuật & Căn cứ |
|---|---|---|
| **Môi trường thực thi** | `Windows-10-10.0.26300-SP0` · Python `3.11.15` (conda env `cv`) | `numpy 2.4.6`, `PIL 12.3.0`, `cv2 5.0.0`, **`scikit-image 0.26.0`**, `scipy 1.17.1`, `pandas 3.0.5`, `matplotlib 3.11.0`, `torch 2.11.0+cu128` |
| **Vùng suy luận & đánh giá** | `frame="crop"` (`384×384` RGB, canvas `1280×720`) | Chia hết cho `32`, khớp patch `Train160`; tính metric sau khi lượng tử hóa `round(clip(x,0,1)*255)` về PNG `uint8` rồi chia `255.0` |
| **Độ đo pixel (`PSNR` / `SSIM`)** | `PSNR` trên vùng hợp lệ `V`; `SSIM` (`data_range=1.0`, `win_size=7`, `channel_axis=-1`) | Thực hiện kiểm định `audit_dataset_integrity` trên `Val40_v1`: **PASS** (`40` cặp / `80` ảnh, `V` hợp lệ `100%`, `pixel_eligible=80`, `reading_eligible=80`, `qc_csv_mismatches=0`) |
| **Crop chấm mù (`blind_eval`)** | `box_wh=[224, 112]`, `zoom_scale=3` (`NEAREST`), xuất `672×336 px`, `seed=42` | Kiểm tra toàn bộ `80/80` ảnh `Val40_v1`: ROI thực tế rộng `30–95 px`, cao `26–50 px` → **0 ca tràn biên** |
| **Khung định vị ngoài `R`** | `draw_roi_guide=True`, `guide_pad_px=6`, màu cam `(255, 80, 0)`, nét `2 px` | Vẽ hoàn toàn **bên ngoài hộp `R`** (chỉ vẽ cạnh nào đủ khoảng trống ngoài `R` và tự kiểm 0 pixel trong `R` bị sửa; không gây rò rỉ vì `R` giống nhau ở `v0/v1` và mọi phương pháp) |
| **Chế độ người đọc & toàn vẹn phiếu** | `Val40` (`D04`, `T05`): `single_reader_val_self_check` (`--single-reader`) <br> `Test100` (`D05`): **2 người đọc độc lập + người thứ 3 phân xử** | Cả [val_selection.py](../../../src/evaluation/val_selection.py), [evaluator.py](../../../src/evaluation/evaluator.py) và [io_contract.py](../../../src/evaluation/io_contract.py) đều **chặn cứng** `--single-reader` nếu `split="test"`; khóa khớp `pred_sha256` trong blind key, tách liền kề cùng `pair_id` khi xáo trộn, cân bằng 50/50 Trái–Phải chấm vân |
| **Bootstrap CI (`RQ1`)** | `unit="source_family_id"`, `resamples=10000`, `seed=42`, `ci=0.95` | Sẵn sàng dùng cho so sánh `C` vs `B` ở `D06` |

> **Ghi nhận minh bạch cải tiến QC trong `D04` (khung định vị ngoài `R`):**
> Ở vòng đọc đầu tiên (khi crop chưa vẽ khung định vị), ở 3 câu nhóm `decimal` dạng biểu thức chứa nhiều ký tự toán học sát nhau (`x = 22 mm + 1.8 mm`, `S_A = 25 × 3.8 điểm`, `V = 8.4 mL/h × 6 h`), người đọc đã gõ nhầm ký tự toán tử bên cạnh (`x`, `=`, `+`) ở `12/400` dòng thay vì con số mục tiêu trong `R`. Để loại bỏ triệt để lỗi nhầm mục tiêu (đặc biệt khi 2 người đọc độc lập chấm `Test100` ở `D05`), nhóm đã:
> 1. Sao lưu nguyên vẹn bản gốc vòng 1 (`blind_reading_sheet_raw_v1.csv`, `candidate_blind_key_v1.json`, `12` ảnh gốc) kèm checksum SHA-256 tại `runs/eval/val/val40_d04_sweep/blind_shortlist/backup_pre_roi_guide/BACKUP_MANIFEST.json`.
> 2. Bổ sung tùy chọn `draw_roi_guide=True` (`guide_pad_px=6`) vào [blind_eval.py](../../../src/evaluation/blind_eval.py), [evaluator.py](../../../src/evaluation/evaluator.py) và [val_selection.py](../../../src/evaluation/val_selection.py).
> 3. Xuất lại đúng 12 ảnh có khung cam định vị ở chế độ ẩn danh hoàn toàn và cập nhật lại 12 dòng đó, lưu vết đầy đủ tại `runs/eval/val/val40_d04_sweep/blind_shortlist/recheck_roi_guide/recheck_audit_log.csv`.

---

## 2. Khảo sát Lưới 14 cấu hình (`1 U + 10 G + 3 Med`) trên đủ `80/80` ảnh `Val40_v1`

Cấu hình quét: [d04_filter_sweep_val40.json](../../../configs/eval/d04_filter_sweep_val40.json). Bảng kết quả trích từ `runs/eval/val/val40_d04_sweep/sweep_pixel_summary.csv` (mọi cấu hình đều dùng cùng `N_pixel = 80`, `psnr_inf_count = 0`):

| `candidate_id` | `method` | Tham số | `N_pixel` | `PSNR` (dB) | `SSIM` | $\Delta$PSNR vs `U` | $\Delta$SSIM vs `U` | Median filter (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `U_identity` | `U` | `{}` | 80 | 16.5136 | 0.7105 | +0.0000 | +0.0000 | 0.89 |
| `G_k3_s0.5` | `G` | `ksize=3, sigma=0.5` | 80 | 16.6184 | 0.7189 | +0.1048 | +0.0084 | 2.20 |
| **`G_k3_s0.7`** | **`G`** | **`ksize=3, sigma=0.7`** | **80** | **16.6496** | **0.7224** | **+0.1360** | **+0.0119** | **2.18** |
| `G_k3_s0.8` | `G` | `ksize=3, sigma=0.8` | 80 | 16.6467 | 0.7221 | +0.1331 | +0.0116 | 2.19 |
| `G_k3_s0.9` | `G` | `ksize=3, sigma=0.9` | 80 | 16.6420 | 0.7220 | +0.1284 | +0.0115 | 2.17 |
| `G_k3_s1.2` | `G` | `ksize=3, sigma=1.2` | 80 | 16.6291 | 0.7207 | +0.1155 | +0.0102 | 2.24 |
| `G_k5_s0.8` | `G` | `ksize=5, sigma=0.8` | 80 | 16.6391 | 0.7222 | +0.1255 | +0.0117 | 2.60 |
| `G_k5_s1.0` | `G` | `ksize=5, sigma=1.0` | 80 | 16.5843 | 0.7189 | +0.0707 | +0.0084 | 2.71 |
| `G_k5_s1.5` | `G` | `ksize=5, sigma=1.5` | 80 | 16.4170 | 0.7080 | -0.0966 | -0.0025 | 2.41 |
| `G_k7_s1.5` | `G` | `ksize=7, sigma=1.5` | 80 | 16.3094 | 0.7026 | -0.2042 | -0.0079 | 2.34 |
| `G_k7_s2.0` | `G` | `ksize=7, sigma=2.0` | 80 | 16.0790 | 0.6877 | -0.4346 | -0.0228 | 2.22 |
| **`Med_k3`** | **`Med`** | **`ksize=3`** | **80** | **16.5997** | **0.7259** | **+0.0861** | **+0.0154** | **2.42** |
| `Med_k5` | `Med` | `ksize=5` | 80 | 16.3622 | 0.7125 | -0.1514 | +0.0020 | 2.94 |
| `Med_k7` | `Med` | `ksize=7` | 80 | 15.7994 | 0.6839 | -0.7142 | -0.0266 | 12.22 |

**Nhận xét Thị giác máy tính từ đường cong quét lưới:**
- Cả hai họ bộ lọc kinh điển đều đạt đỉnh rất hẹp ở cửa sổ `3×3` (`G_k3_s0.7` dẫn đầu nhóm `G` ở cả PSNR và SSIM; `Med_k3` dẫn đầu tuyệt đối nhóm `Med` ở cả PSNR và SSIM).
- Khi mở rộng cửa sổ lên `k=5, σ≥1.5` hoặc `k=7`, PSNR và SSIM tụt nhanh xuống **thấp hơn cả ảnh gốc `U`** vì vân moiré trong `Val40_v1` có bước sóng trung bình–rộng (`~10–30 px`), nằm ngoài khả năng khử của lọc cục bộ bán kính `1–3 px`, trong khi lọc mạnh làm mờ cạnh chữ và xóa mất nét mảnh (`1–3 px`).

---

## 3. Chấm đọc mù Shortlist (`400` crop) & Kết quả chốt `G*`, `Med*`

Cấu hình shortlist: [d04_blind_shortlist_val40.json](../../../configs/eval/d04_blind_shortlist_val40.json) gồm 5 ứng viên (`U_identity`, `G_k3_s0.7`, `G_k5_s1.5`, `Med_k3`, `Med_k5`) × `80` ảnh = `400` crop chấm mù (`Common Support`: `all_equal=True` trên cả 4 mẫu số `N_pixel=80`, `N_read=80`, `N_pair=40`, `N_harm=80`).

### 3.1. Bảng xếp hạng chính thức (`val_selection_table.csv`)

| Hạng chung | Hạng trong họ | `candidate_id` | `method` | `Acc target` ↑ | `PSNR` (dB) ↑ | `PairAcc` ↑ | `HarmRate` (`tử/mẫu`) ↓ | `SSIM` ↑ | Tiêu chí phân thắng bại vs kế tiếp |
|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `G#1` | **`G_k3_s0.7`** | `G` | **100.00%** (80/80) | **16.6496** | **100.00%** (40/40) | **0.00%** (0/80) | 0.7224 | `psnr_mean (tie-breaker 1)` |
| 2 | `Med#1` | **`Med_k3`** | `Med` | **100.00%** (80/80) | **16.5997** | **100.00%** (40/40) | **0.00%** (0/80) | **0.7259** | `psnr_mean (tie-breaker 1)` |
| 3 | `U#1` | `U_identity` | `U` | 100.00% (80/80) | 16.5136 | 100.00% (40/40) | 0.00% (0/80) | 0.7105 | `psnr_mean (tie-breaker 1)` |
| 4 | `G#2` | `G_k5_s1.5` | `G` | 100.00% (80/80) | 16.4170 | 100.00% (40/40) | 0.00% (0/80) | 0.7080 | `acc_target_pct` |
| 5 | `Med#2` | `Med_k5` | `Med` | 82.50% (66/80) | 16.3622 | 67.50% (27/40) | **17.50% (14/80)** | 0.7125 | — |

### 3.2. Quyết định khóa tham số lọc cho `Val40` và `Test100`
- **Chốt `G*` = `G_k3_s0.7`** (`ksize=3, sigma=0.7`, `BORDER_REFLECT_101`): cùng đạt `Acc target = 100.00%` với `G_k5_s1.5`, thắng rõ ở **Tie-breaker 1 (`PSNR`: `16.6496` vs `16.4170 dB`, `+0.2326 dB`)** đồng thời đạt `SSIM` cao nhất họ `G` (`0.7224`).
- **Chốt `Med*` = `Med_k3`** (`ksize=3`, median từng kênh RGB trên `uint8`): thắng tuyệt đối `Med_k5` ngay tại **Ưu tiên 1 (`Acc target`: `100.00%` vs `82.50%`, `PairAcc`: `100.00%` vs `67.50%`, `HarmRate`: `0.00%` vs `17.50%`)**.

### 3.3. Phân tích định tính 14 ca phá hủy ký hiệu thật của `Med_k5` (Bằng chứng nền cho `RQ2`)
Dù `Med_k5` có `SSIM = 0.7125` vẫn cao hơn nhẹ so với ảnh gốc `U` (`0.7105`), kết quả chấm mù đã phơi bày **14/80 ca vốn đọc đúng ở `U` bị `Med_k5` làm sai (`HarmRate = 17.50%`)**:
- **Nhóm `operator` (8 ca lỗi):** **7/10 dấu `=` bị làm biến mất 1 gạch thành `-`** (`VAL-031_v1`, `VAL-032_v1`, `VAL-034_v1`, `VAL-035_v1`, `VAL-036_v1`, `VAL-038_v1`, `VAL-039_v1`), và **1 dấu `-`** (`VAL-036_v0`) mờ mất hẳn thành `"không đọc được"`. Nguyên nhân cơ học: với cửa sổ `5×5` (`25` pixel), các nét mảnh `1–2 px` chiếm dưới `50%` diện tích cửa sổ nên bị bộ lọc trung vị thay thế bằng giá trị nền.
- **Nhóm `vi_tone` (4 ca lỗi):** Mất dấu thanh ở **`cảnh → canh`** (`VAL-001_v1`), **`bờ → bo`** (`VAL-004_v1`), **`đóng → dong`** (`VAL-007_v1`), và biến đổi thanh ở **`rẽ → rẻ`** (`VAL-009_v1`).
- **Nhóm `decimal` (2 ca lỗi):** Xóa sạch dấu chấm thập phân **`2.7 → 27`** (`VAL-012_v0`) và **`8.4 → 84`** (`VAL-019_v0`).
- **Nhóm `compare` (0 ca lỗi):** Không có ca sai trên `Val40`.

---

## 4. Bảng nền tảng `Val40_v1` đã khóa (`val40_d04_locked`)

Sau khi khóa `G*` (`k3, s0.7`) và `Med*` (`k3`), toàn bộ pipeline chuẩn [baselines.py](../../../src/evaluation/baselines.py) → [evaluator.py](../../../src/evaluation/evaluator.py) đã được chạy trên đủ `80/80` ảnh `Val40_v1` tại `runs/eval/val/val40_d04_locked/` (khớp bit-for-bit `240/240` ảnh PNG với lô sweep; kèm `40` ảnh đối chứng `figures/VAL-*_compare.png`; đã PASS toàn bộ `io_contract --validate-predictions` và `--validate-metrics --require-filled-blind`).

### 4.1. Tổng hợp toàn tập (`N_pixel=80`, `N_read=80`, `N_pair=40`, `N_harm=80`, `all_equal=True`)

| Phương pháp | `N_pixel` | `PSNR` (dB) | `inf` | `SSIM` | `N_read` | `Acc target` | `N_pair` | `PairAcc` | `HarmRate` (`tử/mẫu`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `U` (`U_identity`) | 80 | 16.5136 | 0 | 0.7105 | 80 | 100.00% (80/80) | 40 | 100.00% (40/40) | 0.00% (0/80) |
| `G` (`G_k3_s0.7`) | 80 | **16.6496** | 0 | 0.7224 | 80 | 100.00% (80/80) | 40 | 100.00% (40/40) | 0.00% (0/80) |
| `Med` (`Med_k3`) | 80 | 16.5997 | 0 | **0.7259** | 80 | 100.00% (80/80) | 40 | 100.00% (40/40) | 0.00% (0/80) |

### 4.2. Phân tách theo phân nhóm (`RQ3` trên `Val40_v1`)

Trích từ `runs/eval/val/val40_d04_locked/metrics/summary_metrics.json`:

| Phân nhóm | Số họ / ảnh | `U` PSNR / SSIM | `G*` (`k3,s0.7`) PSNR / SSIM | `Med*` (`k3`) PSNR / SSIM | `Acc target` (`U` / `G*` / `Med*`) |
|---|---:|---:|---:|---:|---:|
| `vi_tone` | 10 / 20 | 16.7360 / 0.7222 | **16.8619** / 0.7343 | 16.8099 / **0.7377** | 100% / 100% / 100% |
| `decimal` | 10 / 20 | 16.3433 / 0.7012 | **16.4831** / 0.7141 | 16.4395 / **0.7178** | 100% / 100% / 100% |
| `compare` (tổng) | 10 / 20 | 16.8637 / 0.7229 | **16.9801** / 0.7332 | 16.9261 / **0.7367** | 100% / 100% / 100% |
| — `compare (lt_le)` | 5 / 10 | 16.7500 / 0.7113 | **16.7997** / 0.7224 | 16.7696 / **0.7264** | 100% / 100% / 100% |
| — `compare (gt_ge)` | 5 / 10 | 16.9773 / 0.7345 | **17.1606** / 0.7440 | 17.0827 / **0.7469** | 100% / 100% / 100% |
| `operator` | 10 / 20 | 16.1115 / 0.6957 | **16.2735** / 0.7079 | 16.2232 / **0.7115** | 100% / 100% / 100% |
| Đợt `B01` | 20 / 40 | 16.9806 / 0.7187 | **17.1328** / 0.7298 | 17.0579 / **0.7341** | 100% / 100% / 100% |
| Đợt `B02` | 20 / 40 | 16.0466 / 0.7023 | **16.1664** / 0.7149 | 16.1414 / **0.7178** | 100% / 100% / 100% |
| Font `sans` | 25 / 50 | 16.6269 / 0.7167 | **16.7311** / 0.7271 | 16.6867 / **0.7307** | 100% / 100% / 100% |
| Font `mono` | 15 / 30 | 16.3248 / 0.7001 | **16.5138** / 0.7145 | 16.4547 / **0.7179** | 100% / 100% / 100% |
| Cỡ chữ `20` / `26` / `32 px` | 14/28 · 13/26 · 13/26 | 16.4264 · 16.3839 · 16.7371 | **16.5494 · 16.5604 · 16.8469** | 16.5112 · 16.4938 · 16.8008 | 100% / 100% / 100% |
| Nền `light` / `dark` | 28/56 · 12/24 | 16.2591 / 0.6659 · 17.1074 / 0.8145 | **16.3232** / 0.6822 · **17.4114** / 0.8163 | 16.3124 / **0.6844** · 17.2701 / **0.8228** | 100% / 100% / 100% |
| `footprint_min_bin` (`<15` / `15–25` / `>=25 px`) | 12/24 · 14/23 · 19/33 | 16.3439 · 16.5823 · 16.5891 | **16.5109 · 16.6671 · 16.7384** | 16.4529 · 16.6385 · 16.6794 | 100% / 100% / 100% |

---

## 5. Quy tắc xếp hạng & Hướng dẫn 3 bước bàn giao cho Thắng (`T05` và `T07`)

### 5.1. Quy tắc chọn checkpoint đã khóa trên `Val40_v1`
Mọi ứng viên checkpoint của `P`, `A`, `B`, `C` (và `B_m` nếu chạy) phải cùng đạt **Common Support** (`all_equal=True` trên `pixel`, `reading`, `pair`, `harm`) và được xếp hạng bởi [rank_methods_val40](../../../src/evaluation/metrics.py#L831-L870) / [val_selection.py](../../../src/evaluation/val_selection.py) theo đúng 6 tầng ưu tiên:
1. **`Acc target (%)`** cao nhất *(chỉ tiêu chính)*.
2. **`PSNR` trung bình trên `V` (dB)** cao nhất *(Tie-breaker 1; ca `MSE = 0` tính `+inf` xếp trên giá trị hữu hạn và đếm riêng vào `psnr_inf_count`)*.
3. **`PairAcc (%)`** cao nhất *(Tie-breaker 2a)*.
4. **`HarmRate (%)`** thấp nhất *(Tie-breaker 2b; nếu $N_{\text{harm}} = 0$ ghi `"N/A"`)*.
5. **`SSIM` trung bình** cao nhất *(Tie-breaker 3)*.
6. **`candidate_id`** tăng dần *(phân xử tất định cuối)*.

*(Chú ý: Không được dùng chế độ `pixel_only_screening_not_final` để chốt checkpoint cuối cùng của `A`/`B`/`C`.)*

### 5.2. Hướng dẫn 3 bước chạy `T05` (chọn checkpoint trên `Val40_v1`)
Thắng xuất dự đoán từng checkpoint ứng viên theo chuẩn `384×384` RGB PNG `uint8` + `prediction_manifest.jsonl` (kiểm bằng `io_contract --validate-predictions`), điền đường dẫn các ứng viên vào bản sao của [t05_checkpoint_selection_template.json](../../../configs/eval/t05_checkpoint_selection_template.json), rồi chạy 3 bước:

1. **Xuất gói chấm mù chung cho mọi checkpoint ứng viên** *(đã cấu hình `--reuse-u-blind-dir runs/eval/val/val40_d04_locked/metrics` nên không cần đọc lại 80 ảnh `U`)*:
   ```powershell
   python -m src.evaluation.val_selection export-candidate-blind --config configs/eval/t05_checkpoint_selection_template.json
   ```
2. **Đọc phiếu mù (`blind_reading_sheet.csv`):** Mở các ảnh trong `crops/` (đã có khung cam định vị ngoài `R`), điền cột `reader_1_text` (không mở `candidate_blind_key.json` trước khi điền xong).
3. **Chạy xếp hạng và xuất checkpoint thắng cuộc cho từng cấu hình (`A*`, `B*`, `C*`):**
   ```powershell
   python -m src.evaluation.val_selection rank-candidates --config configs/eval/t05_checkpoint_selection_template.json --blind-dir runs/eval/val/val40_t05_checkpoint_selection --single-reader --group-by-method
   ```

### 5.3. Lưu ý tích hợp cho `T07` (suy luận trên `Test100_v1`)
- Chỉ chạy `T07` sau khi đã khóa xong `T05` và `T06`.
- Toàn bộ cấu hình `P`, `A*`, `B*`, `C*` chạy suy luận trên cùng `frame="crop"` (`384×384`), cùng tiền/hậu xử lý và `clip([0, 1])` trước khi lưu PNG `uint8`, xuất đủ 200 ảnh + `prediction_manifest.jsonl` vào `runs/eval/test/<eval_id>/predictions/<method>/` và tự kiểm qua:
  ```powershell
  python -m src.evaluation.io_contract --validate-predictions runs/eval/test/<eval_id>/predictions/<method> --dataset-root data/test/Test100_v1 --method <P|A|B|C>
  ```

---

## 6. Danh mục tệp bàn giao & Lệnh tái lập 100%

### Mã nguồn & Cấu hình đã khóa
- Module đánh giá & chọn lọc: [val_selection.py](../../../src/evaluation/val_selection.py), [blind_eval.py](../../../src/evaluation/blind_eval.py), [evaluator.py](../../../src/evaluation/evaluator.py), [__init__.py](../../../src/evaluation/__init__.py)
- Hồ sơ khóa trung tâm: [eval_protocol_locked.json](../../../configs/eval/eval_protocol_locked.json)
- Cấu hình quét lưới & shortlist `D04`: [d04_filter_sweep_val40.json](../../../configs/eval/d04_filter_sweep_val40.json), [d04_blind_shortlist_val40.json](../../../configs/eval/d04_blind_shortlist_val40.json)
- Cấu hình baseline khóa cho `Val40` & `Test100`: [baselines_val40_locked.json](../../../configs/eval/baselines_val40_locked.json), [baselines_test100_locked.json](../../../configs/eval/baselines_test100_locked.json) *(chỉ chạy ở `D05`)*, [eval_val40_d04_locked.json](../../../configs/eval/eval_val40_d04_locked.json)
- Template bàn giao Thắng (`T05`): [t05_checkpoint_selection_template.json](../../../configs/eval/t05_checkpoint_selection_template.json)

### Lệnh tái lập toàn bộ kiểm thử & kết quả `D04`
```powershell
python -m src.evaluation.io_contract --self-test --val-root data/val/Val40_v1
python -m src.evaluation.blind_eval --self-test
python -m src.evaluation.evaluator --self-test
python -m src.evaluation.val_selection --self-test

python -m src.evaluation.val_selection sweep-baselines --config configs/eval/d04_filter_sweep_val40.json
python -m src.evaluation.val_selection rank-candidates --config configs/eval/d04_blind_shortlist_val40.json --blind-dir runs/eval/val/val40_d04_sweep/blind_shortlist --single-reader --group-by-method

python -m src.evaluation.baselines --config configs/eval/baselines_val40_locked.json
python -m src.evaluation.evaluator evaluate --config configs/eval/eval_val40_d04_locked.json --blind-dir runs/eval/val/val40_d04_locked/metrics --single-reader
python -m src.evaluation.io_contract --validate-predictions runs/eval/val/val40_d04_locked/predictions/U --dataset-root data/val/Val40_v1 --method U
python -m src.evaluation.io_contract --validate-predictions runs/eval/val/val40_d04_locked/predictions/G --dataset-root data/val/Val40_v1 --method G
python -m src.evaluation.io_contract --validate-predictions runs/eval/val/val40_d04_locked/predictions/Med --dataset-root data/val/Val40_v1 --method Med
python -m src.evaluation.io_contract --validate-metrics runs/eval/val/val40_d04_locked/metrics --require-filled-blind --single-reader-val
```
