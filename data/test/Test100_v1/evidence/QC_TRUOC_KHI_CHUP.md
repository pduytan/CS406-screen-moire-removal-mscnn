# Test100 · Chụp và kiểm chất lượng ảnh

Dùng điều kiện Val40 đã xác nhận cho B01–B04. Camera sau chính 1× của iPhone 13 Pro Max. Màn tích hợp ASUS TUF Gaming A15 (NE156FHM-NX6) ở 1920×1080, 144 Hz, RGB 8-bit SDR, sáng 100%. Đặt máy trên giá, khoảng 40 cm, chính diện, đèn phòng bật. Lấy nét và phơi sáng tự động. Cân bằng trắng chưa đo. Ghi lại nếu điều kiện thực tế thay đổi.

## Trước và trong lần chụp

- Mở đúng project, phiên, cặp native và biến thể theo checklist. Kiểm cả QR, bốn mốc ArUco và toàn bộ nội dung nằm trong ảnh. Giữ cùng khoảng cách, vị trí, zoom và ánh sáng trong mỗi cặp.
- Chụp bằng camera điện thoại. Giữ ảnh gốc, EXIF và phần mở rộng thật. Chuyển bản sao có ghi provenance nếu định dạng cần chuyển. Giữ bản gốc dù đã nhập bản chuyển. Không cắt ảnh, resize hoặc chụp màn hình thay ảnh điện thoại.
- Chụp lại nếu rung rõ, sai nguồn/biến thể, mất nét mạnh, lóa hoặc cháy che target, mất vùng nội dung hoặc marker làm không thể căn ổn định. Đặt tên take02, take03 theo đúng mã và biến thể. Ghi điều kiện và nguyên nhân.
- Moiré làm khó đọc không tự động loại ảnh. Chấm điều kiện thu và căn chỉnh độc lập trước khi xem bất kỳ đầu ra phục hồi nào.

## Xác minh, căn chỉnh và chọn take

- Dùng QR để gợi ý. Đối chiếu mã cặp, biến thể, clean/render đang khóa, điều kiện, nội dung ảnh và đợt chụp trước khi bấm xác minh. Nếu QR không tự gợi ý, tìm đúng item bằng mã trên plate và checklist.
- Thử ArUco. Web cần tối thiểu ba mốc hợp lệ cho căn tự động. Bản chụp dự kiến giữ đủ bốn. Nếu cần, dùng bốn góc plate theo thứ tự trên trái, trên phải, dưới phải, dưới trái và ghi lý do. H hướng camera sau EXIF sang plate, kèm offset plate → clean. Chỉ số lỗi fit trên chính điểm đã fit không đủ để kết luận căn chính xác.
- Xem target, vùng đối chứng gần giữa và gần rìa bằng ảnh nguồn, overlay hoặc điểm nhìn cục bộ. Rà nét, góc, lệch glyph và viền. Cần mặt nạ V nhị phân đúng frame, chiếu ROI không bị cắt và V hợp lệ 100% tại R để dùng chỉ số pixel. Ghi lệch target hoặc đối chứng nếu thấy. Trường hợp phân vân ưu tiên chụp lại cùng điều kiện.
- Ghi vân thấp/vừa/mạnh theo mức ảnh hưởng quan sát. Vân thấp ít thấy quanh target, vừa thấy rõ nhưng nét còn bám theo, mạnh lấn nét hoặc làm khó đọc. Ghi vân ở target có/không, độ đọc rõ/phân vân/không đọc được, độ chắc và tình trạng mờ. Tách nguyên nhân moiré khỏi lỗi chụp.
- Chọn một take cho mỗi khóa cặp–biến thể–điều kiện–revision. Ưu tiên đủ điều kiện đọc và pixel, rồi chất lượng căn và ảnh nguồn ổn định. Trong các take tương đương, chọn take hợp lệ đầu tiên và ghi lý do. Giữ các take bổ sung làm bằng chứng.

## Hai cờ đánh giá

| Cờ | Tiêu chí |
| --- | --- |
| Đủ chấm đọc | Đúng nguồn/biến thể/revision, nội dung và vùng target đủ để đánh giá từ ảnh thu. Vân có thể làm người đọc không đọc được dấu, vẫn ghi như một ca khó khi ảnh nguồn đạt tiêu chí thu. |
| Đủ đo pixel | Đủ chấm đọc, ảnh đã căn đúng frame, V phủ toàn R, target và cả hai đối chứng kiểm cục bộ khớp, web không còn lỗi pixel và có quyết định QC. |

Web có lựa chọn đạt pixel, chỉ đánh giá nội dung và cần sửa/chụp lại. Chỉ dùng mẫu chấm đọc riêng nếu giao thức và loader hỗ trợ khi đóng gói S07. Xuất native theo luồng đã kiểm Val40 ưu tiên đủ ảnh chọn đạt pixel.

