# Báo cáo Nghiệm thu D03 — Thử Evaluator trên lô Validation đầu (`Val40_v1`)

- **Hạng mục công việc:** `D03` 
- **Người thực hiện:** Phạm Duy Tân
- **Bàn giao cho:** Đỗ Thành Sơn, Phan Vũ Quốc Thắng 
- **Giao thức áp dụng:** `EVAL_PROTOCOL_V1` 
- **Nguyên tắc chống rò rỉ:** Toàn bộ thử nghiệm trong D03 chỉ thực hiện trên `data/val/Val40_v1`, tuyệt đối chưa mở/tính điểm trên `Test100_v1`.

---

## 1. Môi trường thực thi & Cấu hình lô thử nghiệm

Trích từ `runs/eval/val/val40_d03_pilot/metrics/eval_run_log.json` (thời gian chạy: `4.72 s` cho lô pilot 8 cặp; `20.53 s` cho toàn bộ 40 cặp `Val40_v1`):

| Thành phần | Giá trị khóa thực chạy |
|---|---|
| Hệ điều hành / Python | `Windows-10-10.0.26300-SP0` · Python `3.11.15` (conda env `cv`) |
| Thư viện xử lý ảnh & độ đo | `numpy 2.4.6`, `PIL 12.3.0`, `cv2 5.0.0`, **`scikit-image 0.26.0`**, `scipy 1.17.1`, `pandas 3.0.5`, `matplotlib 3.11.0`, `torch 2.11.0+cu128` |
| Tham số SSIM cố định | `data_range=1.0`, `win_size=7`, `channel_axis=-1` |
| Cấu hình Bootstrap (chuẩn bị cho RQ1) | `unit="source_family_id"`, `resamples=10000`, `seed=42`, `ci=0.95` |
| Cấu hình lô nhỏ D03 | [eval_val_d03_pilot.json](../../../configs/eval/eval_val_d03_pilot.json) — **8 cặp / 16 ảnh** cân đối 4 nhóm × 2 đợt (`B01`: `VAL-001`, `VAL-011`, `VAL-021`, `VAL-031`; `B02`: `VAL-006`, `VAL-016`, `VAL-028`, `VAL-036`) |
| Quy cách crop phóng to quanh `R` | Khung ngữ cảnh `224×112 px` quanh tâm `R` (kẹp trong `384×384`), phóng `3×` bằng `NEAREST` (`672×336 px`), `seed=42` |

---

## 2. Kết quả kiểm định dữ liệu (`audit_dataset_integrity`) & Liên kết `v0/v1`

Kết quả kiểm định từ `dataset_adapter.audit_dataset_integrity()` trên cả lô nhỏ D03 (`8 cặp / 16 ảnh`) và toàn bộ `Val40_v1` (`40 cặp / 80 ảnh`):

- **Trạng thái kiểm định:** **PASS** (`errors = 0`, `warnings = 0`).
- **Liên kết cặp `v0/v1`:** Đủ 100% biến thể `v0` và `v1` cho mọi `pair_id`, khớp tuyệt đối `source_family_id`, `crop_xyxy`, `roi_bbox` và `roi_xyxy_in_crop`.
- **Kiểm tra mặt nạ `V`, `R`, `M` trên vùng `crop 384×384`:**
  - `V`: hợp lệ **100%** (`147,456 / 147,456` pixel trên 16/16 ảnh lô nhỏ và 80/80 ảnh `Val40_v1`, `min_valid_ratio = 1.0`).
  - `R ⊆ V`: đạt 100%; `M` khác rỗng và `M ⊆ R`: đạt 100%.
  - Ảnh `clean` cắt từ full `1280×720` khớp bit-for-bit với `labels/VAL-xxx/clean_crop_v{0,1}.png`; khác biệt `(clean_v0 != clean_v1)` khớp 100% mặt nạ `M`.
  - Đáp án `target` xuất hiện đầy đủ trong `transcript_v{0,1}.txt`.
- **Đối chiếu [QC_VAL40.csv](../../../data/val/Val40_v1/QC_VAL40.csv) vs `manifest.jsonl`:** Khớp **0 sai lệch** (`qc_csv_mismatches = 0`).
- **Hậu kiểm dự đoán đầu vào (`U`, `G`, `Med`):** Cả 3 thư mục trong `runs/eval/val/val40_d02_baselines/predictions/` đều PASS `io_contract.validate_predictions_dir` (đủ 80/80 ảnh RGB `384×384`, khớp SHA-256).

---

## 3. Kết quả thử Evaluator & Đối chiếu kiểm tay

### 3.1. Kiểm chứng các ca biên & tách biệt 4 mẫu số (`--self-test`)
Vì 80/80 ảnh thật `Val40_v1` đều có `pixel_eligible=True`, `reading_eligible=True` và `V` hợp lệ 100%, evaluator đã được kiểm chứng bổ sung bằng bộ test tự động (`python -m src.evaluation.evaluator --self-test`, **PASS 100%**) phủ đủ các ca biên:
- PSNR giải tích khớp sai số `< 1e-9`; ca `MSE = 0` trả `PSNR = +inf`, tăng `psnr_inf_count` và loại khỏi trung bình hữu hạn.
- Mặt nạ `V` khuyết biên chứa nhiễu cực đại ngoài `V`: MSE/PSNR và SSIM bất biến `< 1e-12`; ca `V` cắt vào `R` bị loại khỏi `N_pixel`.
- Tách độc lập 4 mẫu số `N_pixel`, `N_read`, `N_pair`, `N_harm` (gồm cả ca `N_harm = 0 → "N/A"`), bảng chuyển trạng thái `2×2`, chuẩn hóa 4 nhóm + `"không đọc được"`, phát hiện bất đồng + phân xử qua `adjudication_log.csv`, từ chối cặp thiếu `v1`, và hậu kiểm chống rò rỉ trên phiếu chấm mù.

### 3.2. Đối chiếu kiểm tay độc lập trên dữ liệu thật (`VAL-001_v0`, `VAL-011_v0`)
Tính độc lập trực tiếp từ file PNG `uint8` bằng `PIL` + `numpy` (`float64`) + `skimage.metrics.structural_similarity` và đối chiếu với `runs/eval/val/val40_d03_pilot/metrics/per_sample_metrics.csv`:

| Mẫu | Phương pháp | MSE (kiểm tay / evaluator) | PSNR dB (kiểm tay / evaluator) | SSIM (kiểm tay / evaluator) | Độ lệch |
|---|---|---|---|---|---|
| `VAL-001_v0` | `U` | `0.019469` / `0.019469` | `17.1065` / `17.1065` | `0.686519` / `0.686519` | `< 1e-12` (Khớp) |
| `VAL-001_v0` | `G` (`k3, s0.8`) | `0.020603` / `0.020603` | `16.8607` / `16.8607` | `0.699778` / `0.699778` | `< 1e-12` (Khớp) |
| `VAL-001_v0` | `Med` (`k3`) | `0.020161` / `0.020161` | `16.9548` / `16.9548` | `0.707111` / `0.707111` | `< 1e-12` (Khớp) |
| `VAL-011_v0` | `U` | `0.024249` / `0.024249` | `16.1530` / `16.1530` | `0.751901` / `0.751901` | `< 1e-12` (Khớp) |

### 3.3. Tổng hợp kết quả chạy lô nhỏ D03 (8 cặp / 16 ảnh) và toàn bộ `Val40_v1` (40 cặp / 80 ảnh)

**A. Lô pilot D03 (`val40_d03_pilot` — 16 ảnh / 8 cặp, cùng mẫu số chung `all_equal=True`):**

| Phương pháp | `N_pixel` | `PSNR` (dB) | `inf` | `SSIM` | `N_read` | `Acc target` | `N_pair` | `PairAcc` | `HarmRate` (`tử/mẫu`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `U` (ảnh mốc) | 16 | 16.29 | 0 | 0.6802 | 16 | 100.0% (16/16) | 8 | 100.0% (8/8) | 0.0% (0/16) |
| `G` (`k3, s0.8`) | 16 | 16.35 | 0 | 0.6964 | 16 | 100.0% (16/16) | 8 | 100.0% (8/8) | 0.0% (0/16) |
| `Med` (`k3`) | 16 | 16.33 | 0 | 0.6997 | 16 | 100.0% (16/16) | 8 | 100.0% (8/8) | 0.0% (0/16) |

> *Ghi chú minh bạch chấm đọc thử:* Gói chấm mù `48` ảnh (`BL-0001`–`BL-0048`) do 1 thành viên (Tân) chấm thử cả hai cột để kiểm tra thực tế quy trình ẩn danh, chuẩn hóa đáp án (`<= → ≤`, `>= → ≥`, cắt khoảng trắng thừa cuối chuỗi như `"dạo "`, `"canh "`), ghép cặp `v0/v1` và tính `HarmRate` (`disagreement = 0/48`). Lượt chấm mù chính thức với 2 người đọc độc lập và người thứ 3 phân xử sẽ thực hiện theo giao thức ở `D05`.

**B. Kiểm chứng toàn bộ `Val40_v1` (`val40_d02_baselines` — 80/80 ảnh, pixel-only):**

| Phương pháp | `N_pixel` | `PSNR` trung bình (dB) | `psnr_inf_count` | `SSIM` trung bình |
|---|---:|---:|---:|---:|
| `U` | 80 | 16.5136 | 0 | 0.7105 |
| `G` (`k3, s0.8`) | 80 | 16.6467 | 0 | 0.7221 |
| `Med` (`k3`) | 80 | 16.5997 | 0 | 0.7259 |

---

## 4. Nhận xét định tính sau khi soi lưới ảnh `figures/`

Qua đối chiếu trực quan các dải ảnh ghép cặp `v0/v1` tại `runs/eval/val/val40_d03_pilot/figures/VAL-*_compare.png`:
1. **Độ khớp nhãn `R` và `M`:** Hộp `R` và vùng khác biệt `M` (tô đỏ) khớp sát pixel phân biệt của từng nhóm — tiêu biểu như dấu hỏi trên chữ `a` ở `runs/eval/val/val40_d03_pilot/figures/VAL-001_compare.png` (`"canh"`/`"cảnh"`), nét gạch dưới ở `runs/eval/val/val40_d03_pilot/figures/VAL-028_compare.png` (`">"`/`"≥"`), dấu chấm thập phân kèm dịch ngang chữ số `2` bên trong `R` ở `runs/eval/val/val40_d03_pilot/figures/VAL-011_compare.png` (`"7.2"`/`"72"`), và nét ngang mảnh ở `runs/eval/val/val40_d03_pilot/figures/VAL-031_compare.png` (`"-"`/`"="`).
2. **Nguyên nhân PSNR ở mức 14–17 dB dù ký hiệu đọc rõ:** So sánh giữa `Clean` và `U` cho thấy ảnh chụp thật có độ lệch độ sáng/cân bằng trắng toàn cục (nền sáng hơi ngả xám-xanh, nền tối `dark_navy` ở `VAL-011` có quầng sáng nhẹ quanh chữ trắng) kèm dải vân moiré chéo. Bằng chứng rõ nhất là `VAL-028_v1` có sai số khớp hình học tốt nhất trong các mẫu kiểm tra (`reprojection_fit_mean = 0.341 px`) nhưng PSNR lại thấp nhất lô (`14.36 dB`), xác nhận sai số đến từ màu/ánh sáng và moiré chứ không phải do lệch căn chỉnh.
3. **Dấu hiệu suy giảm nét nhỏ ở bộ lọc kinh điển & định hướng cho D04:** Bộ lọc nhẹ `3×3` (`G_k3_s0.8`, `Med_k3`) chưa làm sai đáp án (`HarmRate = 0%`) nhưng gần như **chưa khử được vân moiré tần số trung bình–thấp** (PSNR chỉ tăng `+0.05` đến `+0.13 dB`), đồng thời trên ca nét ngắn và mảnh như dấu trừ `"-"` của `VAL-031_v0` (`ROI 35×26 px`), `Med_k3` đã có hiện tượng làm mảnh và mờ nhẹ hai đầu nét. Vì vậy ở `D04`, cần quét thêm cửa sổ lớn hơn (`k=5`, `sigma=1.5`...) để đo rõ sự đánh đổi giữa giảm vân và nguy cơ mất dấu/ký hiệu (`HarmRate`).
4. **Quy cách crop chấm mù:** Khung `224×112 px` phóng `3× NEAREST` hiển thị rõ nét dấu và giữ trung thực cấu trúc vân moiré trên cả nền sáng lẫn nền tối → đề xuất chốt dùng cho `D04` và `D05`.

---

## 5. Góp ý kỹ thuật & QC gửi Sơn (`S05`)

1. **Vị trí lưu `marker_ids` / `marker_count`:** Trong `manifest.jsonl` ở root của `Val40_v1` (và `Test100_v1`), từng biến thể chưa có key `transform.marker_ids`; thông tin này nằm trong `native/metadata/<native_record_id>.json` (`alignments[].meta.marker_ids`). Hiện [dataset_adapter.py](../../../src/evaluation/dataset_adapter.py) đã tự động đọc và trích xuất chuẩn (`4` marker trên 80/80 ảnh `Val40_v1`). Gợi ý Sơn ghi chú ngắn điểm này trong tài liệu schema dữ liệu để cả nhóm thống nhất khi phân nhóm RQ3 (đặc biệt khi đối chiếu đợt `B04` dùng 3 marker ở `Test100`).
2. **Phân bố `confidence` trong [QC_VAL40.csv](../../../data/val/Val40_v1/QC_VAL40.csv) và lưu ý `N_harm`:** Toàn bộ 80/80 ảnh có `moire="high"`, `blur="slight"`, `readability="clear"`, trong đó `25/80` có `confidence="high"` và `55/80` có `confidence="medium"`. Nhóm giữ đúng quy tắc `EVAL_PROTOCOL_V1`: `qc.readability="clear"` chỉ là thông tin QC đầu vào, **không** gán mặc định làm mẫu số `N_harm` (bắt buộc lấy `u_correct` từ chấm mù `U`).
3. **Chênh lệch PSNR theo đợt chụp (`B01` vs `B02`):** Trên lô pilot, `B01` có PSNR trung bình của `U` đạt `17.22 dB` trong khi `B02` là `15.35 dB` (thấp hơn `~1.87 dB`) dù `reprojection_fit_mean` cả hai đợt đều tốt (`< 0.7 px`). Nên tiếp tục báo cáo tách theo `capture_batch` trong bảng phân nhóm RQ3.

---

## 6. Xác nhận sẵn sàng tích hợp gửi Thắng (`T05` / `T07`)

Pipeline đánh giá ([evaluator.py](../../../src/evaluation/evaluator.py)) đã kiểm chứng thông suốt và **sẵn sàng chấm ngay** các đầu ra `P`, `A`, `B`, `C` (và `B_m` nếu có) trên `Val40_v1` khi Thắng hoàn thành `T04`. Để ghép mượt không lỗi hợp đồng, mỗi thư mục `predictions/<method>/` Thắng bàn giao cần:
- Ảnh dự đoán PNG `RGB uint8` kích thước **`384×384`** (`frame="crop"`), đặt tên `<sample_id>.png` (vd `VAL-001_v0.png`), đã chặn `clip([0, 1])` trước khi lượng tử hóa.
- File `prediction_manifest.jsonl` đủ 17 trường theo Mục 8.2 [EVAL_PROTOCOL_V1.md](../../protocol/EVAL_PROTOCOL_V1.md#L208-L231) (bắt buộc có `run_id`, `checkpoint_path`, `checkpoint_sha256` 64 ký tự hex và `pred_sha256` khớp từng PNG).
- Tự kiểm nhanh trước khi gửi bằng lệnh:
  ```powershell
  python -m src.evaluation.io_contract --validate-predictions <thu_muc_predictions/method> --dataset-root data/val/Val40_v1 --method <P|A|B|C>
  ```

---

## 7. Lệnh tái lập toàn bộ kết quả D03

```powershell
python -m src.evaluation.io_contract --self-test --val-root data/val/Val40_v1
python -m src.evaluation.evaluator --self-test
python -m src.evaluation.evaluator evaluate --config configs/eval/eval_val_d03_pilot.json --blind-dir runs/eval/val/val40_d03_pilot/metrics
python -m src.evaluation.io_contract --validate-metrics runs/eval/val/val40_d03_pilot/metrics --require-filled-blind
python -m src.evaluation.evaluator evaluate --dataset-root data/val/Val40_v1 --output-root runs/eval/val --eval-id val40_d02_baselines --predictions-eval-id val40_d02_baselines --methods U G Med
```
