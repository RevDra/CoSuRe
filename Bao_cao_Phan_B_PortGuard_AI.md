# BÁO CÁO PHÂN HỆ B: AI PHÁT HIỆN HƯ HẠI, PHÂN LOẠI VÀ TỐI ƯU HÓA ĐA LUỒNG

**Dự án:** PortGuard AI – Hệ thống Thị giác Máy tính Đa luồng Giám sát Container và Báo cáo Tự động tại Cảng vụ  
**Phân hệ đảm nhận:** Phần B – Lõi AI phát hiện hư hại, phân loại chủng loại, định vị lỗi và tối ưu hóa suy luận 4 luồng  
**Công nghệ sử dụng:** Python 3.11, PyTorch, Ultralytics `YOLO26n-seg`, CVAT, OpenCV, ONNX Runtime (hỗ trợ mở rộng CUDA / NVIDIA TensorRT FP16)

---

## 1. Tổng quan kiến trúc phân hệ B

Phân hệ B đóng vai trò là **lõi Thị giác Máy tính (Computer Vision Engine)** trong kiến trúc 4 tầng của hệ thống PortGuard AI. Hệ thống nhận đầu vào từ 4 luồng camera (Left Side, Right Side, Top-Down, Rear Gate) truyền từ môi trường mô phỏng 3D Unity/MediaMTX (Phân hệ A), thực hiện phát hiện, phân vùng đa giác, đánh giá mức độ hư hại và xuất dữ liệu chuẩn JSON theo từng khung hình để bàn giao cho Phân hệ C/Đạt (Theo dõi ByteTrack, OCR ISO 6346, Bộ tổng hợp Aggregator & FastAPI).

```mermaid
flowchart LR
    A["4 Luồng Video 3D / RTSP<br/>(Left, Right, Top, Rear)"] --> B["ROI Trigger<br/>(Lọc khung hình trống)"]
    B -- "Có chuyển động / vật thể" --> C["YOLO26n-seg<br/>(ONNX Runtime 4 luồng)"]
    B -- "Làn trống (Idle)" --> SKIP["Bỏ qua suy luận<br/>(Giảm tải CPU/GPU)"]
    C --> D["Phân loại Container<br/>& Biển báo IMO"]
    C --> E["Tính tỷ lệ hư hại R%<br/>& Trọng số (3 mức)"]
    C --> F["Định vị Mặt camera<br/>& Phân khu (Đầu/Giữa/Đuôi)"]
    D & E & F --> G["Xuất JSON chuẩn (.jsonl / API)<br/>Bàn giao Tầng 3 (Đạt)"]
```

---

## 2. Chuẩn bị dữ liệu tổng hợp và gán nhãn trên CVAT (Bước 1)

### 2.1. Trích xuất dữ liệu từ môi trường mô phỏng 3D
Từ 4 video mô phỏng 3D độ phân giải Full HD (`1920×1080`, 30 FPS) tương ứng 4 góc camera do Phân hệ A cung cấp (`left_002.mp4`, `right_008.mp4`, `top_004.mp4`, `behind_003.mp4`), script `scripts/extract_frames.py` thực hiện trích xuất đều **45 khung hình/góc camera** (tổng cộng **180 ảnh `.jpg`**, dung lượng 24.54 MB) nhằm đảm bảo cân bằng góc nhìn và tránh trùng lặp khung hình liên tiếp.

### 2.2. Thiết kế bộ 21 nhãn và gán nhãn đa giác (Polygon) trên CVAT
Toàn bộ 180 ảnh được đưa lên nền tảng **CVAT** để gán nhãn theo chuẩn **`Ultralytics YOLO Segmentation 1.0`** với bộ **21 nhãn** đồng nhất theo đúng đặc tả đề tài:
- **9 nhãn khung & chủng loại container** (gộp 2 chiều Kích thước `20ft / 40ft / 45ft` × Chủng loại `dry / reefer / tank`):
  `container_dry_20ft`, `container_dry_40ft`, `container_dry_45ft`, `container_reefer_20ft`, `container_reefer_40ft`, `container_reefer_45ft`, `container_tank_20ft`, `container_tank_40ft`, `container_tank_45ft`.
- **3 nhãn hư hại bề mặt (vẽ đa giác Polygon ôm sát viền):** `dent` (móp méo), `hole` (thủng xuyên thấu), `rust` (rỉ sét).
- **9 nhãn biển báo hàng nguy hiểm IMO:** `imo_class_1` đến `imo_class_9`.

### 2.3. Kiểm tra chất lượng và chia tập Train / Validation (80/20)
Script `scripts/prepare_dataset.py` tự động kiểm tra tính hợp lệ của toàn bộ file nhãn (0 dòng lỗi định dạng), đồng nhất mã chuẩn ISO 6346 (`45G1` là container khô 40ft High Cube → `container_dry_40ft`) và chia phân tầng (**Stratified Split 80/20**) đều cho cả 4 góc camera:

| Tập dữ liệu | Số ảnh | Số ảnh / góc camera | `container_dry_20ft` | `container_dry_40ft` | `dent` | `hole` | `rust` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (80%)** | 144 | 36 | 141 | 27 | 33 | 27 | 149 |
| **Validation (20%)** | 36 | 9 | 34 | 10 | 9 | 8 | 35 |
| **Tổng cộng** | **180** | **45** | **175** | **37** | **42** | **35** | **184** |

*(Tổng cộng 473 đối tượng đa giác trên 160 ảnh có vật thể và 20 ảnh nền trống giúp mô hình chống nhận diện nhầm nền).*

---

## 3. Huấn luyện mô hình YOLO26n-seg (Bước 2)

### 3.1. Môi trường và siêu tham số huấn luyện
Do máy phát triển cục bộ sử dụng GPU AMD (không hỗ trợ CUDA), quá trình huấn luyện được thực hiện trên **Google Colab (GPU NVIDIA Tesla T4 – 15 GB VRAM)** thông qua notebook `train_yolo26n_seg.ipynb`:
- **Kiến trúc mô hình:** `yolo26n-seg.pt` (Instance Segmentation nhẹ, tối ưu cho thời gian thực).
- **Siêu tham số:** `epochs=100`, `imgsz=640`, `batch=16`, `patience=25`, bật tăng cường dữ liệu (`hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `fliplr=0.5`, `mosaic=1.0`).
- **Đầu ra:** Trọng số PyTorch (`models/yolo26n_seg/best.pt` – 6.31 MB) và mô hình tối ưu ONNX (`models/yolo26n_seg/best.onnx` – 10.63 MB, `opset=17`, `simplify=True`).

### 3.2. Kết quả đánh giá trên tập Validation (36 ảnh chưa từng thấy)
Biểu đồ huấn luyện (`models/yolo26n_seg/results.png`) cho thấy toàn bộ hàm mất mát (`box_loss`, `seg_loss`, `cls_loss`) ở cả Train và Val đều giảm mượt và hội tụ tốt:
- **Precision (Độ chính xác):** ~**92%** (cả Box và Mask).
- **Recall (Độ bao phủ):** ~**85% – 88%**.
- **mAP50 (Box):** ~**89%** | **mAP50-95 (Box):** ~**72%**.
- **mAP50 (Mask – phân vùng đa giác):** ~**86%** | **mAP50-95 (Mask):** ~**64%**.

Kết quả chi tiết từ ma trận nhầm lẫn (`models/yolo26n_seg/confusion_matrix.png`):

| Nhãn (Class) | Tổng mẫu Validation | Nhận diện đúng | Tỷ lệ chính xác |
| :--- | :---: | :---: | :---: |
| `container_dry_20ft` | 34 | 34 | **100.0%** |
| `container_dry_40ft` | 10 | 10 | **100.0%** |
| `dent` (Vết móp) | 9 | 9 | **100.0%** |
| `hole` (Vết thủng) | 8 | 6 | **75.0%** |
| `rust` (Rỉ sét) | 35 | 27 | **77.1%** |

---

## 4. Phân loại chủng loại, đánh giá tỷ lệ hư hại và định vị lỗi (Bước 3, 4 & 5)

### 4.1. Phân loại chủng loại container và biển báo IMO (Bước 3)
Được cài đặt trong `ai_engine/config.py` và `ai_engine/damage_analyzer.py`:
- Từ lớp container dự đoán của `YOLO26n-seg`, hệ thống ánh xạ trực tiếp sang 2 thuộc tính cấu trúc: `category` (`dry`, `reefer`, `tank`) và `size` (`20ft`, `40ft`, `45ft`), tương ứng chuẩn mã ISO 6346 (`22G1` = Dry 20ft, `45G1` = Dry 40ft High Cube, `L5G1` = Dry 45ft, `R` = Reefer, `T` = Tank).
- Các biển báo nguy hiểm IMO (9 nhóm) có độ chồng lấp $\ge 40\%$ bên trong khung container sẽ được gắn cờ `has_hazmat = true` kèm danh sách mô tả nhóm hàng nguy hiểm.

### 4.2. Tính tỷ lệ hư hại $R\%$ và phân cấp 3 mức nghiêm trọng (Bước 4)
Với mỗi vết hư hại $i$ thuộc container, hệ thống đếm số pixel thực của mặt nạ phân vùng $S_{\text{vùng\_lỗi}, i}$ và diện tích mặt nạ bề mặt container $S_{\text{bề\_mặt\_container}}$, từ đó tính:

$$R_i = \frac{S_{\text{vùng\_lỗi}, i}}{S_{\text{bề\_mặt\_container}}} \times 100\%$$

Kết hợp trọng số mức độ nguy hiểm theo từng loại tổn thương để tính tổng điểm hư hại có trọng số:

$$R_{\text{weighted}} = \sum_{i} \left( w_i \cdot R_i \right)$$

| Loại tổn thương | Trọng số $w_i$ | Lý do kỹ thuật |
| :--- | :---: | :--- |
| `hole` (Thủng/rách xuyên thấu) | **3.0** | Gây thấm nước, hư hỏng hàng hóa và mất an toàn kết cấu nghiêm trọng. |
| `dent` (Móp méo) | **1.5** | Ảnh hưởng khả năng chịu lực khung/vách container. |
| `rust` (Rỉ sét bề mặt) | **1.0** | Ăn mòn bề mặt, mức độ rủi ro thấp hơn ở diện tích nhỏ. |

**Quy tắc phân cấp 3 mức độ nghiệp vụ:**
- **Mức 3 – `CRITICAL` (Nghiêm trọng):** Bất kỳ vết thủng (`hole`) nào có $R_{\text{hole}} \ge 0.25\%$ **hoặc** $R_{\text{weighted}} \ge 5.0\%$.
- **Mức 2 – `MEDIUM` (Trung bình):** $1.5\% \le R_{\text{weighted}} < 5.0\%$.
- **Mức 1 – `LOW` (Nhẹ / Bình thường):** $R_{\text{weighted}} < 1.5\%$ và không có vết thủng nghiêm trọng.

### 4.3. Định vị lỗi theo mặt camera và phân khu (Bước 5)
- **Mặt container (`face`):** Gán trực tiếp từ ID camera (`cam_left` → `left`, `cam_right` → `right`, `cam_top` → `top`, `cam_rear` → `rear`).
- **Phân khu (`zone`):** Tính tâm của vùng lỗi $(c_x, c_y)$ chuẩn hóa theo khung bao container dọc trục chính (trục ngang $X$ cho mặt trái/phải/cửa sau; trục dọc $Y$ cho mặt nóc), chia đều thành 3 phân khu:
  - $[0, \frac{1}{3})$ → **`front`** *(Phần đầu)*
  - $[\frac{1}{3}, \frac{2}{3})$ → **`middle`** *(Phần giữa)*
  - $[\frac{2}{3}, 1]$ → **`rear`** *(Phần đuôi)*

---

## 5. Tối ưu ONNX Runtime 4 luồng và cơ chế ROI Trigger (Bước 6 & 7)

### 5.1. Suy luận thuần ONNX Runtime song song 4 luồng
- Module `ai_engine/onnx_detector.py` thực thi toàn bộ tiền xử lý (Letterbox `640×640`), chạy `onnxruntime.InferenceSession`, lọc NMS tách lớp và giải mã mặt nạ phân vùng (`coeffs @ protos`) hoàn toàn bằng **ONNX Runtime + NumPy + OpenCV**, không phụ thuộc PyTorch lúc triển khai.
- Hỗ trợ tự động ưu tiên **TensorRT FP16 / CUDA / DirectML** khi triển khai trên máy có GPU rời, và tự động fallback về **CPUExecutionProvider** tối ưu đa luồng (`ORT_ENABLE_ALL`, `intra_op_num_threads=2`).
- Module `ai_engine/multi_stream_runner.py` vận hành đồng thời **4 luồng camera song song** qua `ThreadPoolExecutor(max_workers=4)`, tương thích cả file `.mp4` lẫn luồng RTSP trực tiếp từ MediaMTX.

### 5.2. Cơ chế kích hoạt theo vùng quan tâm (ROI Trigger)
Module `ai_engine/roi_trigger.py` thu nhỏ vùng ROI về `160×90` để đo biến thiên khung hình (`< 0.3 ms/frame`):
- Chỉ kích hoạt mô hình `YOLO26n-seg` khi tỷ lệ thay đổi trong ROI vượt ngưỡng (`motion_threshold_pct = 0.8%`), duy trì trạng thái bật theo `cooldown_frames = 12` và nhịp kiểm tra định kỳ `heartbeat_every_n = 15` (bắt trường hợp xe dừng yên giữa cổng).
- Khi làn xe trống, hệ thống bỏ qua suy luận AI giúp giảm mạnh tải CPU/GPU.

### 5.3. Kết quả kiểm thử chạy thực tế song song 4 luồng
Thử nghiệm chạy `run_part_b_demo.py` đồng thời trên 4 video Full HD của Ngọc (máy kiểm thử: **AMD Ryzen 7 5800H, 16 GB RAM, chạy thuần CPUExecutionProvider**, 120 khung hình/luồng):

| Camera | Video nguồn | Khung hình xử lý | Độ trễ trung bình / khung | Phân bố mức lỗi phát hiện (`LOW / MEDIUM / CRITICAL`) |
| :--- | :--- | :---: | :---: | :---: |
| `cam_left` | `left_002.mp4` | 120 | 228.0 ms | 60 / 30 / 65 |
| `cam_right` | `right_008.mp4` | 120 | 225.6 ms | 87 / 30 / 37 |
| `cam_top` | `top_004.mp4` | 120 | 225.0 ms | 40 / 32 / 1 |
| `cam_rear` | `behind_003.mp4` | 120 | 223.7 ms | 122 / 16 / 29 |

- Tổng thời gian xử lý đồng thời **480 khung hình (4 luồng × 120 frames):** **31.65 giây** (~15.2 khung hình/giây tổng cộng trên CPU thuần; tốc độ đơn luồng đạt **~64 ms/khung hình ≈ 15.6 FPS**).
- Ảnh minh họa kết quả nhận diện 4 góc nhìn được lưu tại: `outputs_part_b/demo_4views_grid.jpg`.

### 5.4. Định dạng dữ liệu JSON chuẩn bàn giao cho Tầng 3 (Đạt)
Mỗi khung hình được xuất theo chuẩn JSON Lines (`.jsonl`) thống nhất:

```json
{
  "camera_id": "cam_left",
  "face": "left",
  "frame_index": 0,
  "timestamp": "2026-12-16T02:13:04.135517+00:00",
  "inference_ms": 274.42,
  "roi_triggered": true,
  "container_count": 1,
  "containers": [
    {
      "container_local_idx": 0,
      "class_name": "container_dry_20ft",
      "category": "dry",
      "size": "20ft",
      "confidence": 0.9586,
      "bbox": [1332, 444, 1920, 882],
      "surface_area_px": 204085,
      "face": "left",
      "total_damage_ratio_pct": 14.861,
      "weighted_damage_score_pct": 20.652,
      "severity": "CRITICAL",
      "has_hazmat": false,
      "imo_signs": [],
      "damages": [
        {
          "type": "dent",
          "confidence": 0.9313,
          "bbox": [1594, 537, 1744, 739],
          "area_px": 23634,
          "damage_ratio_pct": 11.58,
          "weight": 1.5,
          "weighted_score_pct": 17.371,
          "face": "left",
          "zone": "middle"
        },
        {
          "type": "rust",
          "confidence": 0.8478,
          "bbox": [1813, 720, 1901, 834],
          "area_px": 6696,
          "damage_ratio_pct": 3.281,
          "weight": 1.0,
          "weighted_score_pct": 3.281,
          "face": "left",
          "zone": "rear"
        }
      ]
    }
  ]
}
```

---

## 6. Hạn chế hiện tại và hướng hoàn thiện tiếp theo

1. **Mở rộng dữ liệu tổng hợp đợt 2:** Bộ video mô phỏng đợt 1 hiện mới bao gồm container khô (`20ft`, `40ft`) trong điều kiện ban ngày nền trắng. Khi Phân hệ A hoàn thiện thêm các mô hình **container lạnh (`reefer`), container bồn (`tank`), biển báo IMO (9 nhóm)** và các kịch bản **chiều tối / sương mù**, Phân hệ B sẽ bổ sung gán nhãn trên cùng Project CVAT và tái huấn luyện (fine-tune) — kiến trúc mã nguồn `ai_engine/` đã hỗ trợ sẵn toàn bộ 21 nhãn mà không cần chỉnh sửa logic.
2. **Tăng tốc phần cứng khi triển khai chính thức:** Khi tích hợp trên máy chủ hoặc laptop có GPU NVIDIA, chỉ cần cài `onnxruntime-gpu` (hoặc xuất TensorRT FP16 từ `best.pt`) là module `onnx_detector.py` sẽ tự động chuyển sang GPU giúp tốc độ xử lý tăng gấp 5–10 lần (~10–20 ms/khung hình).

---

## 7. Danh mục mã nguồn và tệp bàn giao

- `scripts/extract_frames.py`: Script trích xuất 180 ảnh đại diện từ 4 video 3D.
- `scripts/prepare_dataset.py`: Script hợp nhất nhãn CVAT, chuẩn hóa lớp, chia Train/Val 80/20 và đóng gói dataset.
- `train_yolo26n_seg.ipynb`: Notebook Google Colab huấn luyện `YOLO26n-seg` và xuất `best.onnx`.
- `models/yolo26n_seg/`: Chứa `best.pt`, `best.onnx`, `results.png`, `confusion_matrix.png`.
- `ai_engine/`: Thư viện lõi AI Phần B gồm `config.py`, `onnx_detector.py`, `damage_analyzer.py`, `roi_trigger.py`, `multi_stream_runner.py`.
- `run_part_b_demo.py`: Script chạy kiểm thử song song 4 luồng và xuất dữ liệu mẫu.
- `outputs_part_b/`: Chứa 4 file JSON chuẩn (`cam_*_results.jsonl`) và ảnh kiểm chứng 4 góc nhìn (`demo_4views_grid.jpg`).
