# CS406 Val40 v1.0.0

Val40 dùng để đánh giá trên ảnh điện thoại chụp màn hình. Tập có 40 họ độc lập với Train160 theo cuộc rà nguồn hiện hành, gồm B01 và B02, mỗi đợt 20 cặp và 40 ảnh camera được chọn. Điều kiện chụp là một cấu hình iPhone 13 Pro Max 1× và màn hình ASUS TUF A15 1920×1080, 144 Hz, SDR, độ sáng 100%, khoảng 40 cm, chính diện trên giá và đèn phòng bật. Kết quả mô hình trên tập này phản ánh điều kiện đã thu.

## Cấu trúc

- `manifest.jsonl` là manifest chính thức. Mỗi dòng là một cặp có `split=val`, vai trò `real_validation`, nhóm, batch, revision, khóa native, hai mục `v0`, `v1` và tham chiếu tài sản tương đối. `PACKAGE_VAL40.json` thống kê số mẫu.
- `native/` giữ hồ sơ xuất của web, gồm ảnh raw, oriented, camera đã căn, 80 clean full RGB 1280×720, nhãn full, transform, điều kiện, phiên, capture và QC. Nhãn `pilot` là vai trò trong hệ thống xuất kỹ thuật của web. Manifest ở root xác định vai trò đánh giá là `val`.
- `labels/` chứa 80 crop sạch RGB 384×384 và 80 transcript UTF-8. R là vùng target. M là pixel RGB khác nhau giữa hai clean. V là pixel còn hợp lệ sau warp. Mỗi ảnh có một tham chiếu V; nhiều ảnh có thể dùng cùng tệp V theo hash. `crop_xyxy` là tọa độ nguyên nửa mở trên clean full. Loader dùng cùng lát cắt cho camera, clean, R, M và V. H luôn giữ chiều từ camera sau EXIF tới plate theo bản ghi native.
- `QC_VAL40.csv` có 80 dòng theo cặp và biến thể, ghi khả năng đọc do Sơn rà, tư cách đo pixel, mức vân và lý do QC.
- `evidence/` lưu roster, checklist, registry, nguồn so Train160 và log kiểm native. Test100 có 100 suất dự trữ và 0 họ thực tế đăng ký tại thời điểm nghiệm thu.
- `INVENTORY.json` ghi SHA-256 và số byte của mọi tệp khác trong ZIP. Báo cáo cạnh ZIP có SHA-256 của toàn gói và log kiểm bản giải nén.

## Kiểm và dùng loader

Dùng Python 3.12.10 với môi trường trong `requirements.txt`. Loader chạy CPU và trả mảng NumPy. Sau khi giải nén vào thư mục mới, mở PowerShell tại thư mục đó.

~~~powershell
$env:PYTHONUTF8 = '1'
python -B .\verify_native.py --root .
python -B .\val40_dataset.py --root .
~~~

Dùng loader theo cặp để tính kết quả giữ đúng cả hai biến thể. Dùng loader từng ảnh để chạy một ảnh mỗi lần. Ghép lại theo họ và cặp khi tính điểm theo cặp.

~~~python
from val40_dataset import Val40Dataset

paired = Val40Dataset(".", mode="paired", frame="crop")
sample = paired[0]
image = sample["v0"]["camera"]
expected = sample["v0"]["target"]
valid = sample["v0"]["V"]

individual = Val40Dataset(".", mode="independent", frame="full")
second_variant = individual[1]
~~~

`camera` và `clean` là RGB HWC FP32 trong [0,1]. R/M/V là mask bool. `frame="full"` trả 720×1280, `frame="crop"` trả 384×384, theo chiều cao × rộng. Báo mẫu số thực tế cho chỉ số đọc và pixel theo cờ QC. Khi chấm pixel chỉ tính vùng V hợp lệ. Tập này dùng để chọn checkpoint/cấu hình trên ảnh thật. Giữ Test100 tách riêng cho đợt đánh giá cuối.
