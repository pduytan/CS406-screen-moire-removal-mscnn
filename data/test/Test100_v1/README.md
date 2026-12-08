# CS406 Test100 v1.0.0

Bộ ảnh điện thoại dùng cho đánh giá cuối, với 100 họ khác nhau (TEST-001–TEST-100), 200 ảnh chọn và 4 phiên B01–B04. Mỗi phiên có 25 cặp. Manifest phát hành khai báo split **test**, role **real_test**. Hồ sơ web giữ chế độ **pilot**.

## Tài sản và tọa độ

- manifest.jsonl có một dòng cho một cặp. Mỗi dòng có họ, alias, phiên, điều kiện, phiên bản nội dung/render và mảng theo thứ tự v0, v1.
- Mỗi biến thể có JPEG gốc, raster RGB sau EXIF, ảnh camera đã căn, PNG sạch, V, crop sạch, transcript, target, cờ chấm đọc, cờ đo pixel và hồ sơ QC. H đi từ pixel camera sau EXIF tới plate. Xem transform để lấy offset plate sang clean, phương pháp, các vùng kiểm và quy ước theo từng ảnh.
- R là ROI target theo bbox xyxy nửa mở và M là mask sai khác pixel giữa hai PNG sạch. R, M có kích thước 1280×720 và bản 384×384. V là vùng hợp lệ riêng cho từng biến thể trên hệ tọa độ clean, có thể dùng chung một tệp nếu raster giống nhau. Loader áp cùng crop 384×384 cho camera, clean, R, M và V.
- Tài sản loader tham chiếu bằng đường dẫn tương đối với thư mục chứa manifest. Các đường dẫn máy xây trong bằng chứng chỉ dùng để truy vết. native/ chứa bản giải nén nguyên trạng của export web.
- PACKAGE_TEST100.json và QC_TEST100.csv có số đếm và quyết định QC. evidence/ giữ checklist, registry, báo cáo rà nguồn, số liệu phân bổ và chỉ mục Train160/Val40. INVENTORY.json có kích thước và SHA-256 cho mọi tệp ngoại trừ inventory.

## Kiểm lại trên PowerShell

Dùng Python 3.12 trở lên và các gói trong requirements.txt. Để tự kiểm bản nhận được, đặt biến dưới đây từ thư mục có ZIP và tệp .sha256. Thư mục giải nén phải mới.

~~~powershell
$zip = (Resolve-Path '.\CS406_Test100_V1_0_0.zip').Path
$expected = ((Get-Content '.\CS406_Test100_V1_0_0.sha256' -Raw).Trim() -split '\s+')[0]
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $expected) { throw 'SHA-256 sai' }
$dst = Join-Path (Get-Location) 'Test100_kiem_lai'
if (Test-Path -LiteralPath $dst) { throw 'Hãy dùng một thư mục giải nén mới' }
Expand-Archive -LiteralPath $zip -DestinationPath $dst
Set-Location -LiteralPath $dst
python -m pip install -r requirements.txt
python -B verify_native.py --root .
python -B test100_dataset.py --root .
~~~

Nếu đã có check_zip.py từ một bản Test100 kiểm chứng, có thể dùng python -B check_zip.py <zip> <thu_muc_moi> để kiểm CRC và giải nén tệp thường với kiểm đường dẫn.

## Nạp dữ liệu

~~~python
from test100_dataset import Test100Dataset

dataset = Test100Dataset(".", mode="paired", frame="crop")
example = dataset[0]
camera = example["v0"]["camera"]
clean = example["v0"]["clean"]
R, M, V = example["v0"]["R"], example["M"], example["v0"]["V"]
assert camera.shape == clean.shape == (384, 384, 3)
~~~

RGB là NumPy float32 trong [0,1]. Mask là bool. frame nhận full hoặc crop. mode nhận paired (100 mẫu) hoặc independent (200 mẫu). Cả hai có metadata và nhãn để nhóm đánh giá tự động. Tách đáp án khỏi bản cấp cho người chấm mù. Trước khi đánh giá cuối, nhóm khóa checkpoint, baseline và quy tắc metric trên Val40.

