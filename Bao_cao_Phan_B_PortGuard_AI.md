# BÁO CÁO PHÂN HỆ B: AI PHÁT HIỆN HƯ HẠI, PHÂN LOẠI VÀ TỐI ƯU HÓA ĐA LUỒNG

**Dự án:** PortGuard AI – Hệ thống Thị giác Máy tính Đa luồng Giám sát Container và Báo cáo Tự động tại Cảng vụ  
**Phân hệ đảm nhận:** Phần B – AI phát hiện hư hại, phân loại và tối ưu (Ý)  
**Công nghệ sử dụng:** Python 3.11, PyTorch, Ultralytics `YOLO26n-seg` + `YOLO26n-cls` (Two-Stage), Roboflow Universe (Public Dataset), OpenCV, ONNX Runtime (hỗ trợ mở rộng CUDA / NVIDIA TensorRT FP16)  
**Cập nhật:** 21/12/2026  

---

## 1. Tổng quan kiến trúc Two-Stage ONNX của Phân hệ B

Để tránh hoàn toàn hiện tượng rò rỉ dữ liệu (*Data Leakage*) hay học vẹt trên 4 video mô phỏng 3D, Phân hệ B huấn luyện **100% trên dữ liệu công khai ảnh thực tế ngoài cảng (Public Dataset chia 70% Train / 20% Val / 10% Test)** và chỉ dùng 4 video mô phỏng 3D làm đầu vào kiểm thử/demo thời gian thực (bỏ phần biển báo IMO theo thống nhất nhóm).

Qua quá trình thực nghiệm và phân tích lỗi, nhóm đề xuất **kiến trúc tách 2 tầng chuyên biệt (Decoupled Two-Stage Pipeline)** chạy thuần **ONNX Runtime** song song 4 luồng:

```mermaid
flowchart LR
    A["4 Luồng Video 3D / RTSP<br/>(Left, Right, Top, Rear)"] --> B["ROI Trigger<br/>(Lọc làn trống < 0.3 ms)"]
    B -- "Có chuyển động" --> C["Tầng 1: YOLO26n-seg<br/>(stage1_seg.onnx - 1 lớp damage)"]
    B -- "Làn trống" --> SKIP["Bỏ qua AI (Giảm tải)"]
    C -- "Cắt cận cảnh vết lỗi<br/>(+15% viền ngữ cảnh)" --> D["Tầng 2: YOLO26n-cls<br/>(stage2_cls.onnx - dent/hole/rust)"]
    C & D --> E["Tính R% & Trọng số<br/>(LOW / MEDIUM / CRITICAL)"]
    C & D --> F["Định vị Mặt camera<br/>& Phân khu (front/middle/rear)"]
    E & F --> G["Xuất JSON chuẩn (.jsonl / API)<br/>Bàn giao Tầng 3 (Đạt)"]
```

---

## 2. Dữ liệu Public Dataset và quy trình tiền xử lý (70 / 20 / 10)

### 2.1. Lựa chọn nguồn dữ liệu và tiền xử lý (`scripts/prepare_v10_dataset.py`)
Từ bộ dữ liệu thực tế `Container Defect Detection v10` (`nishanthaivision`, 6.270 ảnh, 3 lớp `dent`, `hole`, `rust`), quy trình tiền xử lý thực hiện tự động:
1. **Lọc trùng bản sao tăng cường (`.rf.<hash>`) chống Data Leakage:** Từ 6.270 bản sao về đúng **2.366 ảnh gốc duy nhất**, ưu tiên chọn bản ít viền đen nhất cho mỗi ảnh gốc.
2. **Kiểm định chất lượng tự động (0 lỗi pipeline):** 0 ảnh hỏng, 0 nhãn trùng lặp/xung đột lớp (`IoU > 0.80`), 0 tọa độ ngoài `[0, 1]`.
3. **Chia phân tầng chuẩn 70% Train / 20% Val / 10% Test** theo lớp hiếm (`hole > dent > rust`):
   - **Tầng 1 (`portguard_stage1_seg_70_20_10.zip`):** 1.656 Train / 473 Val / 237 Test (gộp 5.989 vùng lỗi về 1 lớp duy nhất `damage` để tập trung tối đa vào khoanh vùng đa giác).
   - **Tầng 2 (`portguard_stage2_cls_70_20_10.zip`):** Cắt ảnh cận cảnh từng vết lỗi (+15% viền ngữ cảnh, lọc bỏ 930 crop mờ `< 16 px`, giữ đúng ranh giới 70/20/10 theo ảnh gốc):
     - **Train:** 3.620 ảnh crop (`dent: 1.658`, `hole: 301`, `rust: 1.661`)
     - **Val:** 956 ảnh crop (`dent: 477`, `hole: 76`, `rust: 403`)
     - **Test:** 483 ảnh crop (`dent: 239`, `hole: 46`, `rust: 198`)

---

## 3. Quá trình thực nghiệm và kết quả đánh giá

### 3.1. Bảng so sánh các kiến trúc trên Public Dataset (100% ảnh thật, chia 70 / 20 / 10)

| Thử nghiệm | Kiến trúc & Bộ dữ liệu | ONNX Size | VAL Box mAP50 | TEST Box mAP50 | TEST Mask mAP50 | Độ chính xác phân loại `dent / hole / rust` (Test) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | 1-Stage `yolo26n-seg` (Public v4 cũ, 1.301 ảnh) | 10.61 MB | 19.53% | 34.55% | 34.95% | Lệch nặng (`hole` chỉ 35 mẫu) |
| **2** | 1-Stage `yolo26n-seg` (Public v10 – 3 lớp) | 10.61 MB | 31.61% | 30.12% | 28.64% | `dent: 31.7%` \| `hole: 25.2%` \| `rust: 33.5%` |
| **3** | 1-Stage `yolo26s-seg` (Public v10 – 3 lớp) | 39.84 MB | 31.37% | 26.67% | 26.75% | `dent: 27.3%` \| `hole: 20.3%` \| `rust: 32.4%` |
| **4** | 1-Stage `yolo26n` Detection (Public v10 – 3 lớp) | 9.40 MB | 33.93% | 26.13% | — | `dent: 33.0%` \| `hole: 14.7%` \| `rust: 30.7%` |
| **5 (Chốt)** | **Two-Stage: `yolo26n-seg` (1 lớp `damage`) + `yolo26n-cls` (3 lớp)** | **10.61 + 5.88 MB** | **34.42%** *(Tầng 1)*<br>**89.12%** *(Tầng 2)* | **36.21%** *(Cao nhất)* | **35.28%** *(Cao nhất)* | **`dent: 89.96%` \| `hole: 54.35%` \| `rust: 88.89%`**<br>*(Tổng Test Top-1 Accuracy: **86.13%**)* |

### 3.2. Phân tích hiệu quả của kiến trúc Two-Stage
1. **Tầng 1 (`stage1_seg.onnx`):** Khi chỉ tập trung tìm vùng hư hại (`damage`), điểm trên tập Test đạt **36.21% Box mAP50** và **35.28% Mask mAP50** — **cao nhất trong tất cả các thực nghiệm Public** (tăng +6.09% Box mAP50 và +6.64% Mask mAP50 so với bản 1 tầng 3 lớp).
2. **Tầng 2 (`stage2_cls.onnx`):** Khi cắt cận cảnh từng vết lỗi để phân loại độc lập, độ chính xác nhảy vọt lên **89.12% (Val)** và **86.13% (Test)** trên 483 mẫu chưa từng thấy:
   - **`dent` (Móp):** 215 / 239 = **89.96%**
   - **`rust` (Rỉ sét):** 176 / 198 = **88.89%**
   - **`hole` (Thủng):** 25 / 46 = **54.35%** *(tăng hơn gấp đôi so với bản 1 tầng)*

---

## 4. Đánh giá tỷ lệ hư hại $R\%$, phân 3 mức và định vị mặt / phân khu

Được cài đặt tại `ai_engine/config.py` và `ai_engine/damage_analyzer.py`:
- **Công thức tỷ lệ hư hại:**
  $$R_i = \frac{S_{\text{vùng\_lỗi}, i}}{S_{\text{bề\_mặt\_container}}} \times 100\%, \qquad R_{\text{weighted}} = \sum_i w_i \cdot R_i$$
- **Trọng số loại tổn thương:** `hole = 3.0`, `dent = 1.5`, `rust = 1.0`.
- **Phân cấp 3 mức độ:**
  - **`CRITICAL` (Nghiêm trọng):** Có vết `hole` $\ge 0.25\%$ hoặc $R_{\text{weighted}} \ge 5.0\%$.
  - **`MEDIUM` (Trung bình):** $1.5\% \le R_{\text{weighted}} < 5.0\%$.
  - **`LOW` (Nhẹ):** $R_{\text{weighted}} < 1.5\%$.
- **Định vị mặt & phân khu:** Gán mặt từ ID camera (`left`, `right`, `top`, `rear`) và chiếu tâm vết lỗi dọc trục dài container chia đều 3 phân khu **`front`** (đầu), **`middle`** (giữa), **`rear`** (đuôi).

---

## 5. Kiểm thử chạy song song 4 luồng ONNX Runtime + ROI Trigger trên 4 video 3D

Chạy thực tế `python run_part_b_demo.py` (chế độ **Two-Stage ONNX**, `CPUExecutionProvider` trên CPU AMD Ryzen 7 5800H, 16 GB RAM, 4 luồng song song `ThreadPoolExecutor(max_workers=4)`):

| Camera | Video nguồn (Chưa từng thấy lúc train) | Khung hình xử lý | Độ trễ TB / khung | FPS / luồng | Mức lỗi phát hiện (`LOW / MEDIUM / CRITICAL`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cam_left` | `left_002.mp4` | 120 | 220.2 ms | 4.1 | 0 / 22 / 41 |
| `cam_right` | `right_008.mp4` | 120 | 223.0 ms | 4.0 | 26 / 10 / 48 |
| `cam_top` | `top_004.mp4` | 120 | 216.5 ms | 4.1 | 0 / 9 / 2 |
| `cam_rear` | `behind_003.mp4` | 120 | 217.9 ms | 4.1 | 11 / 1 / 4 |

- **Tổng thời gian xử lý đồng thời 480 khung hình (4 luồng × 120 frames):** **30.55 giây** (~15.7 FPS tổng cộng trên CPU thuần — việc thêm Tầng 2 `stage2_cls.onnx` gần như không làm tăng độ trễ).
- **Khả năng tổng quát hóa thực tế (Real-to-Sim):** Dù **chưa từng thấy bất kỳ ảnh 3D Unity nào khi huấn luyện**, mô hình Two-Stage vẫn phát hiện được vết móp/rỉ/thủng trên **cả 4 góc camera 3D** (xem ảnh kiểm chứng `outputs_part_b/demo_4views_grid.jpg`).
- **Tích hợp Tầng 3 (Đạt):** Toàn bộ 4 luồng xuất sẵn file `.jsonl` chuẩn trong `outputs_part_b/`, giữ nguyên cấu trúc JSON thống nhất để ghép nối với ByteTrack + PaddleOCR (ISO 6346) + FastAPI.
