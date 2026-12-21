# Phần D — OCR và ghép kết quả hư hại

`read_container.py` đọc mã ISO 6346 bằng RapidOCR trên CPU, kiểm tra chữ số cuối và ghi kết quả cùng tọa độ chữ trên khung hình gốc. `merge_part_b.py` ghép kết quả từ phần B khi cùng clip, cùng số khung hình và chữ OCR nằm trong đúng một vùng container của AI.

## Chạy thử trên Windows

Mở PowerShell trong thư mục `part_d`. Tạo thư mục `input` và chép video gốc vào. Cần Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force input
```

Ví dụ đã kiểm thử với `left_002.mp4` (1920 × 1080), ở ba khung có mã hiện rõ:

```powershell
.\.venv\Scripts\python.exe .\read_container.py .\input\left_002.mp4 --at 1.4 8.5 11.3 --roi 540 495 915 100 --scale 1.5
```

Tải thư mục `outputs_part_b` từ [nhánh part-b-ai](https://github.com/RevDra/CoSuRe/tree/part-b-ai/outputs_part_b) thành một thư mục con của `part_d`, rồi chạy:

```powershell
.\.venv\Scripts\python.exe .\merge_part_b.py --part-b .\outputs_part_b
```

File `results/ocr_results.json` chứa kết quả OCR. File `results/ocr_part_b.json` giữ dữ liệu OCR và bổ sung `part_b.by_code` cho các khung ghép thành công. Mỗi lần ghép lưu tên clip, khung hình, mặt container, loại hư hại, mức độ và tỷ lệ hư hại trên mặt ở khung đó. Các quan sát thiếu khung hoặc có vùng chồng lấn nằm trong `part_b.unmatched`.

Bản app Qt có nút **Nhập kết quả** đã tích hợp được thử với báo cáo này. Mã nguồn app của Nguyên cần được đồng bộ trong repo để chia sẻ phần giao diện đó. Dữ liệu demo ghép theo khung hình của từng clip. Việc theo dõi từng lượt xe và đồng bộ bốn camera vẫn còn.
