# CoSuRe · Phần D

Phần D đọc mã container từ video, kiểm tra mã theo ISO 6346 và ghép kết quả OCR với hư hại do AI phần B phát hiện. Báo cáo sau khi ghép có thể nhập vào bản app CoSuRe đã được tích hợp.

## Chạy demo

1. Cài Python 3.12 và đặt clip Unity gốc vào `part_d/input`.
2. Chạy OCR rồi ghép kết quả với các tệp JSONL từ phần B.
3. Mở **Nhập kết quả** trong bản app đã tích hợp và chọn `part_d/results/ocr_part_b.json`.

[Xem lệnh cài đặt, cách tải JSONL và kết quả mẫu đã kiểm thử](part_d/README.md)

[Xem cách đọc báo cáo trong app Qt](part_d/README.md#tích-hợp-vào-app)

## Thành phần bàn giao

| Tệp | Vai trò |
| --- | --- |
| [`read_container.py`](part_d/read_container.py) | Đọc mã, kiểm tra chữ số cuối và lưu vị trí chữ trong ảnh. |
| [`merge_part_b.py`](part_d/merge_part_b.py) | Ghép hư hại khi cùng video, cùng khung hình và vùng chữ thuộc đúng một container. |
| [`part_d/README.md`](part_d/README.md) | Hướng dẫn chạy lại demo và mô tả định dạng báo cáo JSON. |

Bản demo đã đưa bốn mã cùng kết quả hư hại lên app bằng dữ liệu từ góc trái và phải. Theo dõi từng lượt xe và đồng bộ đủ bốn camera vẫn là phần tiếp theo.
