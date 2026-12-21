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

## Tích hợp vào app

Sau khi chạy hai script, app cần đọc `results/ocr_part_b.json` từ nút nhập file hoặc một đường dẫn do người dùng chọn. File `ocr_results.json` cũng đọc được nếu chỉ cần hiện mã OCR.

1. Kiểm tra `schema_version` bằng `1` và `sources` là một mảng.
2. Lấy các mã từ `sources[].candidates[]`. Dùng nguyên chuỗi `container_code` làm khóa ghép, ví dụ `MAEU7392045`. Chỉ thêm dấu gạch khi hiển thị nếu cần. Trường `sources[].container_code` có thể là `null` khi clip có nhiều mã.
3. Tra `part_b.by_code[container_code]` để lấy danh sách quan sát hư hại. Nếu danh sách rỗng, giao diện có thể hiện **Chưa đánh giá**. Hai cờ `check_digit_valid` và `equipment_category_valid` cho biết mã có cần cảnh báo hay không.
4. Đưa từng dòng vào bảng. Mỗi quan sát có `face`, `damage_types`, `damage_ratio_pct`, `severity`, `source` và `frame_index` để hiển thị hoặc truy lại khung. Ví dụ `damage_ratio_pct: 7.406` hiển thị thành `7,406%`. Các mức `LOW`, `MEDIUM`, `CRITICAL` tương ứng Nhẹ, Trung bình, Nghiêm trọng.

### Ví dụ đọc báo cáo bằng Qt 6

Hàm dưới đây trả về một dòng cho mỗi mã quan sát được. Trong sự kiện bấm **Nhập kết quả**, truyền đường dẫn người dùng chọn vào `readPartD()`, rồi đưa `code`, `valid` và `damage` vào bảng. Khi nhận lỗi đọc file, hiển thị thông báo và giữ bảng đang có.

```cpp
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QList>
#include <QMap>
#include <QString>
#include <stdexcept>

struct PartDRow {
    QString code;
    bool valid;
    QJsonArray damage;
};

QList<PartDRow> readPartD(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        throw std::runtime_error("Could not open Part D report.");

    QJsonParseError error;
    const auto report = QJsonDocument::fromJson(file.readAll(), &error).object();
    if (error.error != QJsonParseError::NoError ||
        report.value("schema_version").toInt() != 1 ||
        !report.value("sources").isArray())
        throw std::runtime_error("Unsupported Part D report.");

    const auto byCode = report.value("part_b").toObject().value("by_code").toObject();
    QMap<QString, PartDRow> rows;
    for (const auto &source : report.value("sources").toArray()) {
        for (const auto &entry : source.toObject().value("candidates").toArray()) {
            const auto candidate = entry.toObject();
            const auto code = candidate.value("container_code").toString();
            if (code.isEmpty())
                continue;
            const bool valid = candidate.value("check_digit_valid").toBool() &&
                               candidate.value("equipment_category_valid").toBool();
            rows.insert(code, PartDRow{code, valid, byCode.value(code).toArray()});
        }
    }
    return rows.values();
}
```

Với báo cáo demo, dòng `MAEU7392045` có `valid = true` và một quan sát trên vách trái gồm `dent` (móp), `rust` (rỉ sét) và tỷ lệ `7.406`. Dòng `MSCX1234565` vẫn có trong bảng với `valid = false`, dù chữ số kiểm tra khớp.

Ví dụ Qt nhóm đã chạy nằm trong bản app đã sửa riêng. Đoạn trên dùng được để thêm chức năng nhập báo cáo vào nhánh app của nhóm. Mỗi dòng đại diện cho một mã đã quan sát; nhiều lượt xe có cùng mã vẫn cần một ID lượt riêng.

## Phạm vi demo

- Các tỷ lệ báo cáo áp dụng cho **mặt container ở khung đã ghép**. Mức độ và nhãn đến từ kết quả AI phần B.
- Bộ JSONL mẫu có 120 mốc cho mỗi camera, từ khung 0 đến 357. Các mốc camera sau đã đọc được mã nằm ngoài đoạn mẫu; camera nóc chưa có mã OCR ở các mốc thử.
- Nhận diện từng lượt xe và đồng bộ giữa bốn clip là bước tiếp theo.
