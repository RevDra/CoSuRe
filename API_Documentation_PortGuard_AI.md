# PORTGUARD AI (CoSuRe) — DANH SÁCH API ĐẤU NỐI APP PC (CHUẨN POSTMAN)

- **Base URL (Local Backend):** `http://127.0.0.1:8088` *(có thể đổi port tùy ý khi chạy `uvicorn part_c.app:app --host 127.0.0.1 --port <PORT>`)*
- **Swagger UI / OpenAPI tự động (test trực tiếp như Postman):** `http://127.0.0.1:8088/docs`
- **File import trực tiếp vào Postman:** `PortGuard_AI_Postman_Collection.json`
- **Lệnh khởi động Backend:**
  ```powershell
  $env:PYTHONPATH = "E:\CoSuRe"
  python -m uvicorn part_c.app:app --host 127.0.0.1 --port 8088
  ```

---

## 1. Bảng ánh xạ nhanh: Giao diện App PC (`appdemo.jpg`) ↔ Backend API

| Thành phần trên App PC (`CoSuRe`) | API cần gọi | Công dụng |
| :--- | :--- | :--- |
| **4 khung Camera** (`CAM 1 LEFT`, `CAM 2 RIGHT`, `CAM 3 TOP`, `CAM 4 BEHIND`) | `GET /api/stream/{cam_id}` | Nhận luồng MJPEG thời gian thực đã phủ khung ROI + mặt nạ đa giác AI + nhãn `dent/hole/rust` + `R%` + `CRITICAL/MEDIUM/LOW`. |
| **Bảng `Danh sách container`** (`Mã cont \| Hư hỏng \| Mức`) & nút **`Nhập kết quả`** | `GET /api/db/inspections` hoặc `GET /api/overview` | Lấy danh sách mã container đọc từ OCR, cờ kiểm tra chuẩn ISO 6346, loại lỗi, tỷ lệ `R%` và mức độ. |
| **Nút `Chạy phân tích`** | `POST /api/run-pipeline` → `POST /api/db/sync` | Chạy lại RapidOCR + ghép kết quả AI Phần B + đồng bộ vào CSDL SQLite. |
| **Tab `BIỂU ĐỒ` & Thống kê tổng quan** | `GET /api/db/stats` + `GET /api/db/passes` | Lấy thống kê lượt xe duy nhất do ByteTrack gom (`13 lượt`, `10 CRITICAL`), vẽ biểu đồ tỷ lệ `dent/hole/rust`, `LOW/MEDIUM/CRITICAL`. |
| **Nút `Lưu báo cáo` / Tab `BÁO CÁO`** | `GET /api/report/{container_code}/pdf` | Tải trực tiếp file PDF biên bản kiểm định (ReportLab) kèm ảnh bằng chứng 4 góc để lưu về máy. |
| **Thông báo cảnh báo trực tiếp trong App & Log CSDL** | `GET /api/live-telemetry` & `GET /api/db/alerts` | Polling mỗi 500–1000ms để bật popup cảnh báo `CRITICAL` ngay trong App PC và hiển thị lịch sử log từ SQLite. |
| **Gửi cảnh báo Telegram / Webhook (tùy chọn)** | `POST /api/notify` | Đẩy cảnh báo sang Telegram hoặc Webhook doanh nghiệp (tự động ghi log vào `alert_logs`). |
| **Nút `Ngưỡng cảnh báo` trên thanh Ribbon** | `GET / POST /api/settings/thresholds` | Đọc và chỉnh động ngưỡng `CRITICAL / MEDIUM` & trọng số `hole/dent/rust` ngay từ App PC (đã bật sẵn CORS). |
| **Kiểm thử AI trên 1 ảnh bất kỳ** | `POST /api/predict-image` | Gửi ảnh JPG/PNG dạng Base64 lên chạy Two-Stage ONNX trực tiếp, nhận ảnh đã khoanh vùng + JSON kết quả. |

---

## 2. Chi tiết 15 API Endpoints (Định dạng Postman)

### Nhóm A — Luồng Camera & Media (4 Endpoints)

#### 1. `GET /api/stream/{cam_id}`
- **Công dụng:** Stream video **MJPEG thời gian thực** (`multipart/x-mixed-replace; boundary=frame`) đã chạy qua `ROI Trigger` + `Two-Stage ONNX` (`stage1_seg.onnx` + `stage2_cls.onnx`) và vẽ sẵn lớp phủ đồ họa AI.
- **Path Params:** `cam_id` ∈ `cam_left`, `cam_right`, `cam_top`, `cam_rear`
- **Response:** `200 OK` (`multipart/x-mixed-replace; boundary=frame` — chuỗi ảnh JPEG liên tục; App Qt 6 có thể đọc từng frame JPEG giữa boundary `--frame` để gán lên `QLabel`/`QPixmap` hoặc mở qua `QWebEngineView` / OpenCV `VideoCapture`).

#### 2. `GET /api/media/demo-video`
- **Công dụng:** Trả về video tổng hợp 4 góc camera 2×2 đã xử lý sẵn (`demo_4views_web.webm`, fallback `demo_4views_live.mp4`) dùng để phát lại mượt mà.
- **Response:** `200 OK` (`video/webm` hoặc `video/mp4`).

#### 3. `GET /api/media/snapshot/{cam_id}`
- **Công dụng:** Lấy ảnh chụp tĩnh chất lượng cao mới nhất có phủ lớp AI của từng góc camera (`cam_left`, `cam_right`, `cam_top`, `cam_rear`).
- **Response:** `200 OK` (`image/jpeg`).

#### 4. `GET /api/playback-timeline`
- **Công dụng:** Trả về dữ liệu thật của 120 bước khung hình trên cả 4 camera (độ trễ `ms`, `severity`, `damage_ratio_pct`, `damage_types`, `zones`) để đồng bộ HUD/Biểu đồ khi phát lại video demo.
- **Response mẫu (`200 OK`):**
  ```json
  {
    "steps": 120,
    "cameras": {
      "cam_left": [
        {
          "frame_index": 9,
          "latency_ms": 218.4,
          "ai_active": true,
          "severity": "CRITICAL",
          "damage_ratio_pct": 8.52,
          "damage_types": ["dent", "hole"],
          "zones": ["front"]
        }
      ]
    }
  }
  ```

---

### Nhóm B — Dữ liệu Tổng quan, OCR & Suy luận AI Trực tiếp (4 Endpoints)

#### 5. `GET /api/overview`
- **Công dụng:** Lấy gói dữ liệu tổng hợp toàn hệ thống (thông tin model AI, thống kê tổng hư hại 4 camera, danh sách container đã ghép OCR ISO 6346 + Phần B).
- **Response mẫu (`200 OK`):**
  ```json
  {
    "model_info": {
      "architecture": "Two-Stage ONNX Runtime (YOLO26n-seg + YOLO26n-cls)",
      "stage2_test_acc": 86.13
    },
    "containers_table": [
      {
        "container_code": "MAEU7392045",
        "source": "left_002.mp4",
        "frame_index": 42,
        "ocr_conf": 93.7,
        "check_digit_valid": true,
        "equipment_category_valid": true,
        "face": "left",
        "damage_types": ["hole"],
        "damage_ratio_pct": 2.576,
        "severity": "CRITICAL"
      }
    ],
    "unmatched_count": 1
  }
  ```

#### 6. `GET /api/live-telemetry`
- **Công dụng:** Lấy thông số suy luận AI **thời gian thực** từ 4 luồng camera đang chạy (số khung đã quét, số khung ROI Trigger bỏ qua, độ trễ `ms` hiện tại, trạng thái từng cam và 25 cảnh báo gần nhất) → **dùng để bắn thông báo trực tiếp trong App PC**.
- **Response mẫu (`200 OK`):**
  ```json
  {
    "frames_processed": 124,
    "roi_skipped": 18,
    "last_latency_ms": 209.5,
    "defect_counts": { "dent": 14, "hole": 5, "rust": 19 },
    "per_cam": {
      "cam_left": {
        "ai_active": true,
        "frame_index": 42,
        "latency_ms": 215.2,
        "severity": "CRITICAL",
        "damage_ratio_pct": 2.58,
        "damage_types": ["hole"]
      }
    },
    "live_feed": []
  }
  ```

#### 7. `POST /api/predict-image`
- **Công dụng:** Nhận 1 ảnh container bất kỳ (Base64) từ App PC → chạy trực tiếp Two-Stage ONNX → trả về ảnh đã khoanh vùng đa giác + kết quả JSON (`severity`, `R%`, danh sách vết lỗi, `inference_ms`).
- **Request Body (`application/json`):**
  ```json
  {
    "filename": "container_test.jpg",
    "image_b64": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
  }
  ```
- **Response mẫu (`200 OK`):**
  ```json
  {
    "ok": true,
    "filename": "container_test.jpg",
    "inference_ms": 187.1,
    "detections_count": 2,
    "severity": "CRITICAL",
    "total_damage_ratio_pct": 3.12,
    "weighted_damage_score_pct": 6.45,
    "damages": [
      { "type": "hole", "confidence": 0.89, "zone": "middle", "damage_ratio_pct": 1.15 }
    ],
    "annotated_image_b64": "data:image/jpeg;base64,..."
  }
  ```

#### 8. `POST /api/run-pipeline`
- **Công dụng:** Kích hoạt chạy lại toàn bộ pipeline **RapidOCR (Phần D) + Ghép dữ liệu Phần B** từ nút **`Chạy phân tích`** trên App PC.
- **Request Body:** Không cần (`{}`).
- **Response mẫu (`200 OK`):**
  ```json
  {
    "ok": true,
    "ocr_log": "Scanning left_002.mp4...\nSaved results/ocr_results.json",
    "merge_log": "Saved results/ocr_part_b.json"
  }
  ```

---

### Nhóm C — Cơ sở dữ liệu SQLite & Theo dõi ByteTrack (5 Endpoints)

#### 9. `GET /api/db/stats`
- **Công dụng:** Lấy thống kê tổng số bản ghi trong CSDL `data/portguard.db` (số hồ sơ container, số lượt xe ByteTrack, số lượt `CRITICAL`, số dòng log cảnh báo).
- **Response mẫu (`200 OK`):**
  ```json
  {
    "engine": "SQLite 3 (PostgreSQL-ready SQL schema)",
    "db_path": "data\\portguard.db",
    "inspections_count": 3,
    "tracked_passes_count": 13,
    "critical_passes_count": 10,
    "alert_logs_count": 2
  }
  ```

#### 10. `POST /api/db/sync`
- **Công dụng:** Đồng bộ (Upsert, không trùng lặp) dữ liệu mới nhất từ `ocr_part_b.json` và `tracked_sessions.json` vào CSDL SQLite.
- **Response mẫu (`200 OK`):**
  ```json
  { "ok": true, "inspections_synced": 3, "passes_synced": 13 }
  ```

#### 11. `GET /api/db/inspections`
- **Công dụng:** Truy vấn danh sách hồ sơ container từ bảng `inspections` để đổ trực tiếp vào bảng **`Danh sách container`** trên App PC.
- **Query Params (tùy chọn):**
  - `severity`: `CRITICAL` | `MEDIUM` | `LOW` | `UNMATCHED`
  - `q`: Chuỗi tìm kiếm theo mã container (ví dụ `?q=MAEU`)
- **Response mẫu (`200 OK`):**
  ```json
  {
    "count": 3,
    "items": [
      {
        "container_code": "MAEU7392045",
        "source_video": "left_002.mp4",
        "frame_index": 42,
        "face": "left",
        "ocr_confidence": 0.9367,
        "iso_valid": true,
        "severity": "CRITICAL",
        "damage_ratio_pct": 2.576,
        "damage_types": ["hole"],
        "status": "MATCHED"
      }
    ]
  }
  ```

#### 12. `GET /api/db/passes`
- **Công dụng:** Truy vấn danh sách **lượt xe duy nhất do ByteTrack gom** (`TRK-L01`, `TRK-R01`...) từ bảng `tracked_passes` (chống đếm trùng 174 khung → 13 lượt xe).
- **Query Params (tùy chọn):**
  - `camera_id`: `cam_left` | `cam_right` | `cam_top` | `cam_rear`
  - `severity`: `CRITICAL` | `MEDIUM` | `LOW`
- **Response mẫu (`200 OK`):**
  ```json
  {
    "count": 13,
    "items": [
      {
        "session_id": "TRK-L01",
        "camera_id": "cam_left",
        "face": "left",
        "first_frame": 9,
        "last_frame": 66,
        "active_frames": 20,
        "peak_severity": "CRITICAL",
        "max_damage_ratio_pct": 8.517,
        "damage_types": ["dent", "hole", "rust"],
        "zones": ["front", "middle", "rear"],
        "matched_ocr_codes": [{ "container_code": "MAEU7392045", "iso_valid": true }]
      }
    ]
  }
  ```

#### 13. `GET /api/db/alerts`
- **Công dụng:** Lấy nhật ký kiểm toán (`alert_logs`) gồm lịch sử xuất PDF, gửi cảnh báo Telegram/Webhook (và sẵn sàng mở rộng lưu log thông báo trong App).
- **Query Params (tùy chọn):** `limit` (mặc định `50`).
- **Response mẫu (`200 OK`):**
  ```json
  {
    "count": 2,
    "items": [
      {
        "id": 2,
        "container_code": "MAEU7392045",
        "channel": "PDF_EXPORT",
        "status": "OK",
        "detail": "Generated 221430 bytes",
        "sent_at": "2026-12-26T11:20:05+00:00"
      }
    ]
  }
  ```

---

### Nhóm D — Báo cáo PDF & Cảnh báo Tự động (2 Endpoints)

#### 14. `GET /api/report/{container_code}/pdf`
- **Công dụng:** Sinh biên bản kiểm định PDF bằng ReportLab (trong RAM `BytesIO`, kèm ảnh bằng chứng 4 góc) và trả về file tải xuống cho nút **`Lưu báo cáo`** trên App PC.
- **Path Params:** `container_code` (ví dụ `MAEU7392045`).
- **Response:** `200 OK` (`application/pdf`, header `Content-Disposition: attachment; filename="PortGuard_MAEU7392045.pdf"`).

#### 15. `POST /api/notify`
- **Công dụng:** Gửi cảnh báo container qua Telegram Bot API (tự dùng token/chat_id mặc định trong `.env` nếu để trống) hoặc Webhook doanh nghiệp, đồng thời ghi log vào `alert_logs`.
- **Request Body (`application/json`):**
  ```json
  {
    "container_code": "MAEU7392045",
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "webhook_url": ""
  }
  ```
- **Response mẫu (`200 OK`):**
  ```json
  {
    "channel": "telegram",
    "sent": true,
    "status_code": 200,
    "message": "[PortGuard AI - Smart Gate Alert]..."
  }
  ```

---

### Nhóm E — Cấu hình Ngưỡng cảnh báo động (2 Endpoints)

#### 16. `GET /api/settings/thresholds`
- **Công dụng:** Đọc ngưỡng phân mức `CRITICAL / MEDIUM` và trọng số `hole / dent / rust` hiện tại để hiển thị trong hộp thoại **`Ngưỡng cảnh báo`** trên App PC.
- **Response mẫu (`200 OK`):**
  ```json
  {
    "severity_thresholds": {
      "critical_weighted_pct": 5.0,
      "medium_weighted_pct": 1.5,
      "hole_critical_pct": 0.25
    },
    "damage_weights": { "hole": 3.0, "dent": 1.5, "rust": 1.0 }
  }
  ```

#### 17. `POST /api/settings/thresholds`
- **Công dụng:** Cập nhật động ngưỡng cảnh báo & trọng số ngay từ App PC (không cần restart server hay train lại AI).
- **Request Body (`application/json`):**
  ```json
  {
    "hole_critical_pct": 0.25,
    "critical_weighted_pct": 5.0,
    "medium_weighted_pct": 1.5,
    "weight_hole": 3.0,
    "weight_dent": 1.5,
    "weight_rust": 1.0
  }
  ```

---

## 3. Ghi chú kỹ thuật đấu nối nhanh vào App PC Qt 6 (C++)
1. **Không cần sửa backend AI/OCR:** Chỉ cần chạy sẵn server FastAPI cục bộ ở `http://127.0.0.1:8088` (App Qt 6 thậm chí có thể tự khởi chạy ngầm bằng `QProcess` khi mở app!).
2. **Gọi REST API trong Qt 6:** Dùng `QNetworkAccessManager` (có sẵn trong module `Qt6::Network`) để gọi `GET /api/db/inspections`, `GET /api/db/passes`, `GET /api/report/{code}/pdf` và `POST /api/run-pipeline`.
3. **Nâng cấp CSDL sau này (SQLite → PostgreSQL):** Toàn bộ bảng `inspections`, `tracked_passes`, `alert_logs` trong `part_c/database.py` đã viết chuẩn SQL; khi nhóm chốt chuyển sang PostgreSQL/SQL Server chỉ cần thay driver kết nối ở đúng 1 file `database.py`, **toàn bộ 15 API giữ nguyên 100% không cần sửa code trên App PC**.
