# CS406 Train160 v2.0.0

Tập train gồm 160 họ nguồn, 320 ảnh sạch full RGB 1280×720, 320 crop sạch RGB 384×384 và 3.200 patch cuối sau UniDemoiré TRN. Mỗi họ có đủ R01–R10 với hai biến thể v0/v1, tổng cộng 1.600 cặp–lượt.

## Các tệp cần dùng

- `TRAIN160_PAIRED_MANIFEST.json` liệt kê các cặp–lượt được phép nạp. Mọi đường dẫn loader đọc đều tính từ thư mục giải nén.
- `TRAIN160_SOURCES.json` liên kết họ, bản render, transcript, target, revision, crop và nhãn. `TRAIN160_SPLIT_V2.json` giữ nguyên byte bản chia tập đầu vào. `TRAIN160_RELEASE_SPLIT_V2.json` mở trạng thái train cho đúng các họ đó.
- `assets/Pxxx/` có clean full, crop, R/M full và crop, transcript, metadata và ảnh cuối trong `final/`. Quy ước tọa độ `xyxy_half_open`. R là vùng target. M là mặt nạ mọi pixel khác nhau giữa hai clean.
- `generation/` mô tả recipe R01–R10, config và hash model/checkpoint. `provenance/` lưu manifest và fingerprint đầu vào, metadata render và bản ghi của runtime. Một số trường provenance giữ đường dẫn của máy sinh dữ liệu để truy vết.
- `INVENTORY.json` ghi kích thước và SHA-256 của mọi tệp khác trong ZIP. Báo cáo cạnh ZIP có SHA-256 của cả gói. 80 ảnh camera Dev40 lưu ở kho camera của dự án và có vai trò chứng cứ.

## Kiểm gói và đọc batch

Dùng Python 3.11 với NumPy, Pillow và PyTorch theo `requirements.txt`. Phép kiểm chạy CPU. Bản PyTorch 2.7.1 CPU dùng được cho loader. Phiên chạy nghiệm thu dùng 2.7.1+cu128 trên Windows.

Giải nén vào một thư mục mới, mở PowerShell ở thư mục đó rồi chạy.

~~~powershell
$env:PYTHONUTF8 = '1'
python -B .\validate_train160.py --root . --negative-tests
python -B .\paired_loader.py --root .
~~~

Dùng loader theo cặp khi cần giữ cả hai biến thể ở cùng lượt để tính loss theo R/M. Dùng loader từng ảnh cho đối chứng dùng một clean/noisy mỗi mẫu. Cả hai đều lấy ảnh từ cùng danh sách được nghiệm thu.

~~~python
from torch.utils.data import DataLoader
from paired_loader import IndependentTrain160, PairedTrain160

paired = PairedTrain160(".")
pair_batch = next(iter(DataLoader(paired, batch_size=8)))
independent = IndependentTrain160(paired)
image_batch = next(iter(DataLoader(independent, batch_size=8)))
~~~

Batch theo cặp trả `clean` và `noisy` dạng FP32 `[B,2,3,384,384]` trong `[0,1]`, `R` và `M` kiểu bool `[B,1,384,384]`, thứ tự v0/v1 và target. Batch từng ảnh trả `clean` và `noisy` dạng `[B,3,384,384]` cùng khóa họ, lượt và biến thể. Chạy Python từ ngoài thư mục gói vẫn được nếu truyền đường dẫn dataset root và import module từ thư mục gói.

Bản chia hiện có 40 suất Val40 và 100 suất Test100. Số họ đã đăng ký của mỗi tập là 0. Cần kiểm họ, alias và hash nội dung khi điền nguồn giữ riêng vào bản chia sau.
