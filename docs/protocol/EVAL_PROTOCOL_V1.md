# Giao thức đánh giá và Hợp đồng I/O - `EVAL_PROTOCOL_V1`

> **Mục tiêu:** Quy định thống nhất tên mẫu, vùng ảnh, công thức điểm, quy tắc chấm mù và cấu trúc thư mục nộp/chấm bài để mọi phương pháp (`U`, `G`, `Med`, `P`, `A`, `B`, `C`, và `B_m` nếu chạy) được so sánh công bằng và tái lập 100%.

---

## 1. Nguyên tắc làm việc 

### Danh sách cấu hình đối chứng
| Mã | Mô tả | Vai trò | 
|---|---|---| 
| `U` |	Ảnh thật sau chuẩn hóa hình học, trước phục hồi. | Mốc đầu vào và mẫu số HarmRate. | 
| `G` | Gaussian; chọn cửa sổ và sigma trên Validation. | Đối chứng lọc tuyến tính. |  
| `Med` |	Median từng kênh RGB; chọn cửa sổ lẻ trên Validation. | Đối chứng lọc phi tuyến. |
| `P` | ESDNet chuẩn với checkpoint UHDM gốc. | Đo điểm xuất phát trước tinh chỉnh. |
| `A` | Tinh chỉnh cùng ESDNet bằng loss pixel và Sobel. | Đối chứng mục tiêu phục hồi chung. |
| `B` | A cộng loss ROI. | Đo tác dụng ưu tiên vùng ký hiệu. | 
| `C` | B cộng loss sai khác cặp. | Kiểm chứng cải tiến khi so với B. | 
| `B_m` | B cộng loss từng ảnh trên cùng vùng thay đổi M, nếu đủ tài nguyên. | Phân biệt nhấn mạnh vùng M với liên kết sai số hai ảnh. |

### Nguyên tắc vàng chống rò rỉ (Data Leakage)
1. **Khóa trên `Val40` trước khi chạm `Test100`:** Toàn bộ tham số `G`/`Med`, checkpoint của `A/B/C`, quy tắc QC và ngưỡng chấm phải chốt trên `Val40` rồi mới chạy `Test100`.
2. **Không chỉnh ngược theo `Test100`:** Tuyệt đối không đổi checkpoint, siêu tham số lọc hoặc quy tắc chấm sau khi đã xem kết quả dự đoán trên `Test100`.

---

## 2. Quy ước ghép mẫu định danh (`sample_id`)

Trong `manifest.jsonl` của `Val40_v1` và `Test100_v1` hiện **chưa có trường `sample_id` có sẵn**, vì vậy nhóm thống nhất quy tắc sinh tất định như sau:

- **Quy tắc sinh `sample_id`:**
  ```text
  sample_id = f"{pair_id}_{variant}"
  ```
  *Ví dụ:* `VAL-001_v0`, `VAL-001_v1`, `TEST-001_v0`, `TEST-100_v1`.
- **Khóa ghép duy nhất trong toàn pipeline:**
  ```text
  (split, pair_id, variant, sample_id)
  ```
- **Các trường truy vết bắt buộc giữ theo từng mẫu (đọc từ `manifest.jsonl`):**
  - `source_family_id`, `group` (`vi_tone` | `decimal` | `compare` | `operator`), `subtype` (`lt_le` | `gt_ge` | `null`), `capture_batch` (`B01`–`B04`).
  - `render_revision`, `label_revision`.
  - `item_id`, `capture_id`, `alignment_id` (trong mảng `variants[]`).
- **Quy tắc chống nhầm `split`:**
  - `split` chính thức **chỉ lấy từ `manifest.jsonl` ở root** của gói dữ liệu (`val` cho `Val40_v1`, `test` cho `Test100_v1`).
  - **Không** dùng trường `split: "pilot"` bên trong thư mục `native/` làm nhãn đánh giá.

--- 

## 3. Chuẩn hóa miền ảnh, hệ tọa độ và vùng suy luận / vùng tính metric

| Hạng mục | Quy định bắt buộc |
|---|---|
| **Hệ màu & kiểu dữ liệu** | **RGB** (nếu đọc bằng OpenCV phải chuyển `BGR → RGB`), `float32` trong đoạn `[0.0, 1.0]` khi đưa vào xử lý. |
| **Chặn miền & lưu ảnh PNG** | Dự đoán thô của mô hình dùng lúc train để tính loss; khi **đánh giá & xuất ảnh**, bắt buộc chặn `clip(pred, 0.0, 1.0)` và lượng tử hóa về PNG `uint8` bằng `round(clip(x, 0.0, 1.0) * 255)`. |
| **Tính metric đồng nhất** | Mọi phương pháp (`U`, `G`, `Med`, `P`, `A`, `B`, `C`, `B_m`) được nạp lại từ file PNG `uint8` trong `predictions/<method>/` rồi chia `255.0` về `float32` để tính metric — đảm bảo cùng độ chính xác lưu trữ và tái lập được 100%. |
| **Quy ước tọa độ** | `xyxy_half_open` (`[x0, y0, x1, y1]`, tương ứng lát cắt mảng `img[y0:y1, x0:x1]`) trên hệ tọa độ `clean_canvas_px` (`1280×720`). |

### Vai trò của 3 mặt nạ
1. **`V` (Valid mask sau homography):** Chỉ những pixel có `V == True` mới được tham gia tính `PSNR`/`SSIM`. Vùng biên đen do warp hoặc vùng đệm (`padding`) bị loại hoàn toàn.
2. **`R` (ROI hộp mục tiêu):** Vùng `roi_bbox` / `roi_xyxy_in_crop` bao quanh từ, số hoặc toán tử mục tiêu — dùng để định vị cửa sổ phóng to khi chấm đọc và dựng hình minh họa trước–sau.
3. **`M` (Delta mask):** Tập pixel thực sự khác nhau giữa `clean_v0` và `clean_v1` ($M \subseteq R$) — dùng để phân tích lỗi định tính (xác định xem mô hình làm mất dấu hay thêm nét giả ngay tại vị trí phân biệt).

### Vùng suy luận & vùng đánh giá 
Tất cả các cấu hình (`U`, `G`, `Med`, `P`, `A`, `B`, `C`, và `B_m` nếu chạy) phải chạy theo **cùng 1 phương án duy nhất**:
- **Chạy trực tiếp trên `frame="crop"` (`384×384`):** Lấy đầu vào theo `crop_xyxy` từ `Val40Dataset(..., frame="crop")` / `Test100Dataset(..., frame="crop")`.
- **Ưu điểm:** `384` chia hết cho `32` (`384 = 12 × 32`) nên ESDNet không cần padding; khớp với kích thước patch của gói `Train160` (`384×384`).

---

## 4. Quy tắc QC & Mẫu số (Denominators)

Mỗi bảng kết quả bắt buộc công bố **tử số và mẫu số thực tế** theo 4 định nghĩa sau:

| Ký hiệu | Điều kiện đưa mẫu vào tính | Chỉ số sử dụng |
|---|---|---|
| **$N_{\text{pixel}}$** | Ảnh có `pixel_eligible == True` và toàn bộ vùng tính nằm trong `V == True` (hoặc có tập pixel `V` khác rỗng) | `PSNR`, `SSIM` |
| **$N_{\text{read}}$** | Ảnh có `reading_eligible == True` | `Acc target`, bảng chuyển trạng thái |
| **$N_{\text{pair}}$** | Cặp (`pair_id`) mà **cả hai biến thể `v0` và `v1`** đều có `reading_eligible == True` | `PairAcc` |
| **$N_{\text{harm}}$** | Ảnh có `reading_eligible == True` **VÀ** ảnh đầu vào `U` được chấm mù đọc **đúng** ($c_{i,U} = 1$) | `HarmRate` *(ghi `N/A` nếu $N_{\text{harm}} = 0$)* |

### Lưu ý quan trọng trên dữ liệu hiện có
- **Hiện trạng `Val40_v1`:** 40 cặp / 80 ảnh (`vi_tone`: 10, `decimal`: 10, `compare`: 10 [5 `lt_le`, 5 `gt_ge`], `operator`: 10; đợt `B01`: 20 cặp, `B02`: 20 cặp). Cả 80/80 ảnh đều có `pixel_eligible = True`, `reading_eligible = True` và `V` hợp lệ 100%.
- **Hiện trạng `Test100_v1`:** 100 cặp / 200 ảnh (`vi_tone`: 25, `decimal`: 25, `compare`: 25 [12 `lt_le`, 13 `gt_ge`], `operator`: 25; đợt `B01`–`B04`: 25 cặp/đợt). Cả 200/200 ảnh đều có `pixel_eligible = True`, `reading_eligible = True` và `V` hợp lệ 100%.
- **Phân biệt `qc.readability` với $N_{\text{harm}}$:** Trong `QC_VAL40.csv` và `QC_TEST100.csv`, `readability = "clear"` là đánh giá QC của người thu ảnh (có biết ngữ cảnh nguồn). Giá trị $N_{\text{harm}}$ khi tính `HarmRate` **bắt buộc lấy từ kết quả chấm mù của `U`**, không mặc định gán bằng 80 hay 200.
- **Nguyên tắc cùng mẫu số (Common Support):** Khi so sánh bất kỳ cặp/nhóm phương pháp nào (ví dụ `C` vs `B` hay Bảng 5.2 trong Báo cáo V3), chỉ tính trên **tập giao hợp lệ chung** của các phương pháp đang so sánh; không xếp hạng trực tiếp trên các mẫu số khác nhau.

---

## 5. Độ đo tự động (Máy chấm)

### 5.1 PSNR (Peak Signal-to-Noise Ratio)
- Tính trên không gian RGB chuẩn hóa `[0.0, 1.0]` trong vùng hợp lệ $\Omega_i = \{p \text{ trong crop đánh giá} : V_i(p) = \text{True}\}$:
  $$\text{MSE}_i = \frac{1}{3|\Omega_i|} \sum_{p \in \Omega_i} \sum_{c \in \{R,G,B\}} \left(\operatorname{clip}(\hat{Y}_{i,c}(p), 0, 1) - Y_{i,c}(p)\right)^2$$
  $$\text{PSNR}_i = 10 \log_{10}\!\left(\frac{1}{\text{MSE}_i}\right) \quad (\text{đơn vị: dB})$$
- Nếu có ảnh đạt `MSE_i == 0` (`PSNR = +inf`): đếm riêng số ca vô hạn và tính trung bình trên các mẫu hữu hạn.

### 5.2 SSIM (Structural Similarity Index)
- Dùng thư viện `scikit-image` (ghi cố định phiên bản thực chạy trong log môi trường):
  ```python
  from skimage.metrics import structural_similarity as ssim
  score = ssim(clean_crop, pred_crop, data_range=1.0, win_size=7, channel_axis=-1)
  ```
- Tính trên vùng crop chữ nhật hợp lệ (`V == True` toàn bộ crop). Nếu có mẫu nào khuyết biên `V == False` bên trong crop, phải ghi rõ quy tắc cắt hình chữ nhật hợp lệ lớn nhất chứa `R` hoặc loại khỏi $N_{\text{pixel}}$.

### 5.3 CER — Tỷ lệ lỗi ký tự *(chỉ số phụ nếu dùng OCR)*
- Với từng dòng có nhãn $i$, gọi $S_i, D_i, I_i$ lần lượt là số lần **thay thế (Substitution)**, **xóa (Deletion)** và **chèn (Insertion)** theo khoảng cách chỉnh sửa giữa chuỗi OCR và transcript sạch, còn $N_i$ là số ký tự của dòng tham chiếu:
  $$\text{CER} = \frac{\sum_i (S_i + D_i + I_i)}{\sum_i N_i}$$
  *(CER càng thấp càng tốt; có thể vượt `1.0` / `100%` khi có nhiều lỗi chèn.)*
- Chuẩn hóa **Unicode NFC** cho cả chuỗi dự đoán OCR và transcript sạch; thống nhất ký tự xuống dòng `\n`; cắt khoảng trắng thừa ở đầu/cuối dòng; **giữ nguyên** khoảng trắng bên trong, dấu tiếng Việt, dấu chấm, toán tử và chữ hoa/thường.
- Đếm độ dài theo *Unicode code point*; chỉ tính trên các dòng có transcript tham chiếu khác rỗng ($N_i > 0$).
- Bắt buộc chạy kiểm định OCR trước trên ảnh `clean` (ở `Train`/`Val40`) để tách lỗi do chính OCR engine khỏi lỗi do ảnh phục hồi.

---

## 6. Giao thức chấm mù (Người chấm) & Chuẩn hóa đáp án

### 6.1 Định nghĩa 3 chỉ số độ đúng nội dung
Với mỗi ảnh $i$ (hoặc cặp $k$ gồm $v0, v1$), gọi $a_i$ là đáp án đúng trong manifest, $\hat{a}_{i,m}$ là đáp án người chấm đọc được trên đầu ra của phương pháp $m$, và $c_{i,m} = \mathbb{I}(\text{norm}(\hat{a}_{i,m}) = \text{norm}(a_i)) \in \{0, 1\}$:

1. **Độ đúng mục tiêu (`Acc target`, chỉ số chính của `RQ1`):**
   $$\text{Acc target}(m) = \frac{1}{N_{\text{read}}} \sum_{i=1}^{N_{\text{read}}} c_{i,m}$$
2. **Độ đúng cả cặp (`PairAcc`):** Yêu cầu đúng đồng thời cả `v0` và `v1` của cùng họ:
   $$\text{PairAcc}(m) = \frac{1}{N_{\text{pair}}} \sum_{k=1}^{N_{\text{pair}}} \mathbb{I}(c_{k,v0,m} = 1 \wedge c_{k,v1,m} = 1)$$
3. **Tỷ lệ làm sai (`HarmRate`, chỉ số chính của `RQ2`):** Trong số ảnh vốn đọc đúng ở đầu vào `U`, có bao nhiêu phần trăm bị đọc sai hoặc mất khả năng đọc sau khi xử lý:
   $$\text{HarmRate}(m) = \frac{\sum_{i=1}^{N_{\text{read}}} \mathbb{I}(c_{i,U} = 1 \wedge c_{i,m} = 0)}{\sum_{i=1}^{N_{\text{read}}} \mathbb{I}(c_{i,U} = 1)}$$

Kèm theo **bảng chuyển trạng thái 2×2** so với `U`: `Đúng → Đúng`, `Đúng → Sai (Harm)`, `Sai → Đúng (Fix)`, `Sai → Sai`.

### 6.2 Quy trình chấm mù độ đúng ký hiệu
1. **Chuẩn bị crop chấm:** Dùng **cùng một khung crop cố định** quanh `R` (đủ ngữ cảnh xung quanh để đọc tự nhiên như một từ/số/biểu thức trong câu) với cùng mức phóng đại cho `U` và mọi phương pháp.
2. **Tách biến thể & ẩn danh:** Tách `v0` và `v1` thành hai mục chấm độc lập; ẩn tên phương pháp bằng `blind_id` ngẫu nhiên (tạo từ `seed` cố định). Lưu bảng ánh xạ `blind_reading_key.json` tách riêng khỏi phiếu chấm.
3. **Hai người đọc độc lập:** Mỗi người đọc tự mở phiếu `blind_reading_sheet.csv`, nhìn ảnh crop và gõ chính xác ký tự/từ nhìn thấy vào cột đáp án; nếu không thể đọc chắc chắn, ghi đúng chuỗi `"không đọc được"`.
4. **Mở khóa & phân xử:** Chỉ mở `blind_reading_key.json` sau khi cả hai người đọc hoàn thành 100% phiếu. Nếu hai người đọc ra kết quả khác nhau, **thành viên thứ 3** đối chiếu crop tương ứng và phân xử theo quy tắc đã khóa, ghi lại vào `adjudication_log.csv`.
5. **Công bố minh bạch:** Báo cáo rõ số đơn vị đã chấm, tỷ lệ bất đồng giữa 2 người đọc, và ghi nhận việc người chấm có tham gia tạo dữ liệu hay không (nguy cơ nhớ đáp án).
6. **Phạm vi chấm giữa các cấu hình:** Ưu tiên chấm mù đầy đủ trên cùng tập đối với `U`, `B` và `C`. Với các đối chứng khác (`G`, `Med`, `P`, `A`, `B_m`), nếu chấm trên tập con thì phải ghi rõ tập con được chấm và áp dụng cùng giao thức cho mọi phương pháp được so sánh trên tập con đó.

### 6.3 Quy tắc chuẩn hóa đáp án (`norm`) trước khi so khớp tự động
| Nhóm | Quy tắc chuẩn hóa (`norm`) | Điều cấm (không được gộp) |
|---|---|---|
| **Chung** | Chuẩn hóa **Unicode NFC**; bỏ khoảng trắng thừa đầu/cuối | Không đổi hoa/thường nếu làm sai bản chất ký hiệu |
| **`vi_tone`** | Giữ nguyên toàn bộ chữ cái và dấu thanh (`a`, `á`, `à`, `ả`, `ã`, `ạ`, `ă`, `â`...) | Tuyệt đối không bỏ dấu tiếng Việt |
| **`decimal`** | Giữ nguyên dấu chấm thập phân (`.` trong `3.14`, `5.7` vs `57`) | Không xóa dấu `.` hoặc tự động đổi `,` sang `.` nếu đề gốc là `.` |
| **`operator`** | Ánh xạ dấu trừ Unicode `−` (`U+2212`) về gạch nối `-` (`U+002D`) | Tuyệt đối không gộp `-` với `=` |
| **`compare`** | Nếu người chấm gõ tổ hợp bàn phím `<=` hoặc `>=` thì quy ước chuẩn hóa trước thành `≤` (`U+2264`) hoặc `≥` (`U+2265`) | Tuyệt đối không gộp `<` với `≤`, hoặc `>` với `≥` |

### 6.4 Quy trình chấm vân moiré còn lại (tách riêng khỏi chấm đọc)
- Chọn trước một **tập con đại diện** (ví dụ 20–40 cặp cân bằng đủ 4 nhóm `vi_tone`, `decimal`, `compare`, `operator` và đủ các đợt chụp `B01`–`B04`).
- Hiển thị **hai ảnh cạnh nhau** (ví dụ `C` vs `B`, hoặc `C` vs `U`) ở cùng vị trí crop và cùng mức zoom; hoán đổi Trái–Phải ngẫu nhiên và ẩn tên phương pháp.
- Người chấm chỉ chọn 1 trong 3 nhãn: `Trái ít vân hơn` / `Phải ít vân hơn` / `Khó phân biệt`.
- Tách hoàn toàn lượt chấm vân khỏi lượt chấm ký hiệu để phát hiện hiện tượng *"ảnh nhìn rất mịn/sạch nhưng dấu đã bị xóa mất"*.

---

## 7. Quy tắc chọn cấu hình trên `Val40` & Tiêu chí trả lời `RQ1–RQ3`

### 7.1 Chọn tham số & checkpoint trên `Val40` (cho `D04` & `T05`)
- **Với `G` và `Med`:** Quét lưới tham số nhỏ trên `Val40` (ví dụ `G`: kernel 3×3, 5×5, `sigma`; `Med`: kernel 3×3, 5×5).
- **Với `A`, `B`, `C` (và `B_m` nếu có):** Chấm các checkpoint ứng viên trên `Val40`.
- **Thứ tự ưu tiên chọn cấu hình/checkpoint tốt nhất:**
  1. **Ưu tiên 1:** `Acc target` cao nhất.
  2. **Phân xử khi hòa (Tie-breaker 1):** `PSNR` trung bình trên `V` cao hơn.
  3. **Phân xử dự phòng (Tie-breaker 2):** `PairAcc` cao hơn, rồi `HarmRate` thấp hơn.
- Chốt danh sách checkpoint & tham số `G`/`Med` vào file cấu hình trước khi mở/suy luận trên `Test100`.

### 7.2 Khung bằng chứng trả lời `RQ1–RQ3` trên `Test100`
| Câu hỏi | Phép so sánh chính | Chỉ số & Kiểm định bắt buộc |
|---|---|---|
| **RQ1** | `C` so với `B` | `Acc target`, `PairAcc`, chênh lệch điểm phần trăm ($\Delta\text{pp}$) và **Khoảng tin cậy 95% (95% CI) bằng Paired Bootstrap theo `source_family_id`** ($B = 10{,}000$ lần, `seed = 42`, giữ `v0/v1` và mọi phương pháp đi cùng mỗi họ). *(Ghi rõ nếu chỉ chạy 1 seed huấn luyện thì CI phản ánh biến thiên theo họ trên Test100, không thay cho biến thiên nhiều seed.)* |
| **RQ2** | `C` so với `U` và `B` | `HarmRate` (tử/mẫu & %), bảng chuyển trạng thái `Đúng/Sai` từ `U`, `PSNR`/`SSIM` trên `V`, tỷ lệ Thắng/Hòa/Thua chấm vân mù tên. |
| **RQ3** | `B` và `C` theo phân nhóm | Phân tách theo: **(1)** 4 nhóm (`vi_tone`, `decimal`, `compare` tách `lt_le`/`gt_ge`, `operator`); **(2)** kích thước nét / `footprint_px` trên camera; **(3)** phông chữ / kiểu nền; **(4)** đợt chụp `B01–B04` (lưu ý `B04` dùng 3 marker ArUco còn `B01–B03` dùng 4 marker). Báo số họ/đơn vị mỗi nhóm; nhóm ít mẫu chỉ diễn giải mô tả. |

### 7.3 Đo tốc độ & Phân tích lỗi (`D06`–`D08`)
- **Đo tốc độ suy luận:** Chạy trên cùng phần cứng, warm-up trước, đồng bộ CUDA (`torch.cuda.synchronize()`) nếu dùng GPU; báo **median thời gian model** tách riêng với **median thời gian toàn luồng** (đọc/tiền xử lý/ghi ảnh) và **peak VRAM** (nếu đo được).
- **Phân tích lỗi:** Trình bày hàng ảnh phóng to đồng bộ quanh `R` gồm `Clean`, `U`, `G/Med`, `P`, `A`, `B`, `C`; bắt buộc gồm cả **ca thành công** và **ca thất bại** theo 7 nhóm lỗi: *(1) mất dấu/chấm, (2) thêm nét giả, (3) nhầm toán tử, (4) còn vân moiré, (5) sai màu/tông, (6) lệch căn chỉnh hình học, (7) lỗi OCR (nếu dùng)*.

---

## 8. Hợp đồng I/O & Schema tệp (`runs/eval/{val|test}/<eval_id>/`)

### 8.1 Cấu trúc thư mục chuẩn cho mỗi lần đánh giá
```text
runs/eval/{val|test}/<eval_id>/
├── predictions/
│   ├── U/                       # Tân xuất
│   ├── G/                       # Tân xuất
│   ├── Med/                     # Tân xuất
│   ├── P/                       # Thắng xuất
│   ├── A/                       # Thắng xuất
│   ├── B/                       # Thắng xuất
│   └── C/                       # Thắng xuất (+ B_m/ nếu chạy)
│       ├── VAL-001_v0.png       # Tên file: <sample_id>.png (RGB uint8)
│       ├── ...
│       └── prediction_manifest.jsonl
├── metrics/                     # Tân xuất từ evaluator
│   ├── per_sample_metrics.csv
│   ├── per_pair_metrics.csv
│   ├── summary_table.csv
│   ├── summary_metrics.json
│   ├── blind_reading_sheet.csv
│   ├── blind_reading_key.json   # Tách riêng khỏi phiếu đọc!
│   ├── blind_moire_sheet.csv
│   ├── blind_moire_key.json
│   └── adjudication_log.csv
└── figures/                     # Tân xuất lưới ảnh so sánh & ca lỗi
```

### 8.2 Schema `prediction_manifest.jsonl` (Hợp đồng Thắng/Tân ghi → Evaluator đọc)
Mỗi dòng là một JSON cho 1 ảnh `<sample_id>.png`:
```json
{
  "eval_id": "val40_v1_eval01",
  "split": "val",
  "method": "C",
  "run_id": "C_seed42_run01",
  "checkpoint_path": "runs/train/C_seed42_run01/ckpt_best.pth",
  "checkpoint_sha256": "<sha256_or_null_for_U_G_Med>",
  "pair_id": "VAL-001",
  "source_family_id": "cs406-val40-v1:F001",
  "variant": "v0",
  "sample_id": "VAL-001_v0",
  "frame": "crop",
  "crop_xyxy": [124, 32, 508, 416],
  "pred_path": "VAL-001_v0.png",
  "pred_sha256": "<sha256_of_png>",
  "width": 384,
  "height": 384,
  "inference_ms": 18.4
}
```
> `pred_path` ghi đường dẫn tương đối tính từ thư mục `predictions/<method>/`. Evaluator sẽ kiểm tra đủ số lượng mẫu (`80` cho `Val40`, `200` cho `Test100`), khớp `pred_sha256`, đúng `width × height` (`384×384`, `frame="crop"`), đúng hệ màu RGB và không trùng/thiếu `sample_id`.

### 8.3 Schema các bảng xuất tại `metrics/`
- **`per_sample_metrics.csv`:**
  `eval_id, split, method, sample_id, pair_id, source_family_id, variant, group, subtype, capture_batch, marker_count, pixel_eligible, reading_eligible, valid_px_count, mse, psnr, ssim, gt_target, pred_target_raw, pred_target_norm, is_correct, u_correct, transition_from_u`
- **`per_pair_metrics.csv`:**
  `eval_id, split, method, pair_id, source_family_id, group, subtype, capture_batch, pair_reading_eligible, v0_correct, v1_correct, pair_correct`
- **`summary_table.csv` / `summary_metrics.json`:**
  Tổng hợp theo từng `method`: `n_pixel, n_read, n_pair, n_harm, psnr_mean, psnr_inf_count, ssim_mean, acc_target_pct, pair_acc_pct, harm_rate_pct, harm_num, harm_den`; kèm phần `rq1_delta_c_minus_b` (CI 95% theo họ), `rq2_summary`, và `rq3_subgroups`.
- **`blind_reading_sheet.csv`:**
  `blind_id, crop_image_path, reader_1_text, reader_2_text, notes` *(tuyệt đối không chứa `method`, `pair_id`, `variant`, hay `gt_target`)*.
- **`blind_reading_key.json`:**
  Ánh xạ `blind_id → {eval_id, split, method, sample_id, pair_id, source_family_id, variant, gt_target}`.
- **`blind_moire_sheet.csv` / `blind_moire_key.json`:**
  `moire_blind_id, left_image_path, right_image_path, choice` (`left_cleaner` | `right_cleaner` | `tie`); file key giữ cặp `(left_method, right_method)` và `sample_id`.
- **`adjudication_log.csv`:**
  `blind_id, sample_id, method, reader_1_text, reader_2_text, final_text, adjudicator, reason`.

---