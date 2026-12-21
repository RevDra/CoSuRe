# CoSuRe · Phần D

Phần D đọc mã container từ video, kiểm tra mã theo ISO 6346 và ghép mã với kết quả nhận diện hư hại của phần B. Đầu ra là báo cáo JSON để nhập vào app CoSuRe.

## Luồng xử lý

1. OpenCV lấy khung hình từ video. RapidOCR chạy trên CPU để đọc mã và xác định vị trí chữ trên ảnh gốc.
2. Bộ kiểm tra ISO 6346 đối chiếu ký tự phân loại thiết bị và chữ số kiểm tra. Báo cáo giữ cả mã cần kiểm tra, kèm chữ OCR gốc và khung hình có bằng chứng tốt nhất.
3. Bộ ghép dùng tên video và số khung hình để tra kết quả phần B. Một vết hư hại chỉ được gắn với mã khi vùng chữ nằm trong đúng một vùng container do AI xác định ở khung đó.

## Chạy trên Windows

Ví dụ trên Windows cần Python 3.12, PowerShell và video Unity gốc `left_002.mp4` độ phân giải 1920 × 1080.

```powershell
git clone --branch part-d-ocr https://github.com/RevDra/CoSuRe.git
Set-Location .\CoSuRe\part_d
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force .\input, .\outputs_part_b
```

Chép `left_002.mp4` vào `input`. Các lệnh sau tải bốn JSONL từ [phiên bản phần B dùng trong demo](https://github.com/RevDra/CoSuRe/tree/0795c7453b8a9e8fed488d60fa891d0282d8f0f7/outputs_part_b).

```powershell
$partBUrl = 'https://raw.githubusercontent.com/RevDra/CoSuRe/0795c7453b8a9e8fed488d60fa891d0282d8f0f7/outputs_part_b'
foreach ($camera in 'left', 'right', 'rear', 'top') {
    $file = "cam_${camera}_results.jsonl"
    Invoke-WebRequest -Uri "$partBUrl/$file" -OutFile (Join-Path .\outputs_part_b $file)
}
```

Hai lệnh sau đọc mã tại ba mốc có chữ rõ và ghép với kết quả phần B.

```powershell
.\.venv\Scripts\python.exe .\read_container.py .\input\left_002.mp4 --at 1.4 8.5 11.3 --roi 540 495 915 100 --scale 1.5
.\.venv\Scripts\python.exe .\merge_part_b.py --part-b .\outputs_part_b
```

### Kết quả trên clip mẫu

| Mã đọc được | Khung | Nhãn phần B | Tỷ lệ trên mặt quan sát | Kiểm tra mã |
| --- | ---: | --- | ---: | --- |
| `MAEU7392045` | 42 | Móp, rỉ sét | 7,406% | Qua kiểm tra |
| `MSCU4829104` | 255 | Rỉ sét | 2,584% | Qua kiểm tra |
| `MSCX1234565` | 339 | Thủng, rỉ sét | 4,976% | Sai ký tự phân loại thiết bị |

## Dữ liệu bàn giao

| Tệp | Nội dung |
| --- | --- |
| `results/ocr_results.json` | Mỗi clip có một mục trong `sources`. Mỗi mã có chữ số kiểm tra đọc được và chữ số tính lại. `best_evidence` lưu số khung tính từ 0, thời điểm tính bằng giây, độ tin cậy và vùng chữ `[x1, y1, x2, y2]` theo pixel trên ảnh gốc. |
| `results/ocr_part_b.json` | Giữ dữ liệu OCR và bổ sung `part_b.by_code`. Mỗi lần ghép ghi tên clip, số khung, mặt container, nhãn, tỷ lệ và mức độ hư hại của phần B. `part_b.unmatched` ghi các quan sát chưa khớp cùng lý do. |

Bản app Qt đã tích hợp đọc `ocr_part_b.json` qua nút **Nhập kết quả**. Mã tích hợp ở phía app cần được ghép vào nhánh app cùng người phụ trách. Thư mục `part_d` cung cấp phần xử lý và định dạng bàn giao để hai bên tích hợp.

## Phạm vi demo

- Các tỷ lệ báo cáo áp dụng cho **mặt container ở khung đã ghép**. Mức độ và nhãn đến từ kết quả AI phần B.
- Bộ JSONL mẫu có 120 mốc cho mỗi camera, từ khung 0 đến 357. Các mốc camera sau đã đọc được mã nằm ngoài đoạn mẫu; camera nóc chưa có mã OCR ở các mốc thử.
- Nhận diện từng lượt xe và đồng bộ giữa bốn clip là bước tiếp theo.
