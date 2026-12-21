# PortGuard AI — Container Surface & Damage Recognition (CoSuRe)

Hệ thống Thị giác Máy tính Đa luồng giám sát container tại cổng kiểm soát thông minh (Smart Gate), tự động phát hiện và khoanh vùng hư hại bề mặt (`dent`, `hole`, `rust`), tính tỷ lệ hư hại $R\%$ theo mặt và phân khu, chạy tối ưu **Two-Stage ONNX Runtime song song 4 luồng + ROI Trigger** và xuất dữ liệu JSON chuẩn bàn giao cho Backend/Dashboard.

---

## 1. Kiến trúc Phân hệ B — Two-Stage ONNX Runtime (100% Public Dataset, 0% Data Leakage 3D)

```mermaid
flowchart LR
    A["4 Luồng Camera 3D / RTSP<br/>(Left, Right, Top, Rear)"] --> B["ROI Trigger<br/>(Lọc làn trống < 0.3 ms)"]
    B -- "Có chuyển động" --> C["Tầng 1: YOLO26n-seg<br/>(stage1_seg.onnx - 1 lớp damage)"]
    B -- "Làn trống" --> SKIP["Bỏ qua AI (Giảm tải)"]
    C -- "Crop vết lỗi (+15% viền)" --> D["Tầng 2: YOLO26n-cls<br/>(stage2_cls.onnx - dent/hole/rust)"]
    C & D --> E["Tính R% & Trọng số<br/>(LOW / MEDIUM / CRITICAL)"]
    C & D --> F["Định vị Mặt & Phân khu<br/>(front / middle / rear)"]
    E & F --> G["JSON chuẩn (.jsonl / API)<br/>Bàn giao Tầng 3 (Đạt)"]
```

### Ảnh minh họa kết quả chạy thực tế song song 4 luồng trên 4 video 3D (chưa từng thấy lúc train)

![Kết quả nhận diện Two-Stage 4 góc camera](outputs_part_b/demo_4views_grid.jpg)

---

## 2. Kết quả huấn luyện & so sánh thực nghiệm (Public Dataset 70 / 20 / 10)

Dữ liệu thực tế từ Roboflow (`Container Defect Detection v10`, lọc trùng chống Data Leakage từ 6.270 → **2.366 ảnh gốc duy nhất**, chia phân tầng chuẩn **70% Train / 20% Val / 10% Test**):

| Kiến trúc thử nghiệm | ONNX Size | VAL Box mAP50 | TEST Box mAP50 | TEST Mask mAP50 | Phân loại `dent / hole / rust` (Test) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1-Stage `yolo26n-seg` (3 lớp) | 10.61 MB | 31.61% | 30.12% | 28.64% | `dent: 31.7%` \| `hole: 25.2%` \| `rust: 33.5%` |
| 1-Stage `yolo26s-seg` (3 lớp) | 39.84 MB | 31.37% | 26.67% | 26.75% | `dent: 27.3%` \| `hole: 20.3%` \| `rust: 32.4%` |
| 1-Stage `yolo26n` Detection (3 lớp) | 9.40 MB | 33.93% | 26.13% | — | `dent: 33.0%` \| `hole: 14.7%` \| `rust: 30.7%` |
| **Two-Stage (`YOLO26n-seg` + `YOLO26n-cls`)** | **10.61 + 5.88 MB** | **34.42%** *(Tầng 1)*<br>**89.12%** *(Tầng 2)* | **36.21%** *(Cao nhất)* | **35.28%** *(Cao nhất)* | **`dent: 90.0%` \| `hole: 54.4%` \| `rust: 88.9%`**<br>*(Tổng Test Top-1 Accuracy: **86.13%**)* |

- **Hiệu năng chạy song song 4 luồng trên CPU Ryzen 7 5800H (`CPUExecutionProvider`):** **30.55 giây / 480 khung hình** (~218 ms/khung, ~4.1 FPS/luồng, ~15.7 FPS tổng).

---

## 3. Cấu trúc thư mục

```text
CoSuRe/
├── ai_engine/                          # Lõi xử lý AI Phân hệ B
│   ├── config.py                       # Nhãn, trọng số lỗi (hole=3.0, dent=1.5, rust=1.0), ROI & mặt camera
│   ├── two_stage_detector.py           # Bộ suy luận Two-Stage thuần ONNX (Stage1 Seg -> Stage2 Cls)
│   ├── onnx_detector.py                # Bộ suy luận 1-Stage ONNX Runtime & hàm tiền xử lý
│   ├── damage_analyzer.py              # Tính R%, trọng số 3 mức (LOW/MEDIUM/CRITICAL) & phân khu
│   ├── roi_trigger.py                  # Cơ chế kích hoạt vùng quan tâm (ROI Trigger)
│   └── multi_stream_runner.py          # Chạy song song 4 luồng + vẽ overlay + xuất JSONL
├── models/two_stage/                   # Trọng số chốt bản Two-Stage (100% Public 70/20/10)
│   ├── stage1_seg.onnx                 # Tầng 1: YOLO26n-seg 1 lớp damage (10.61 MB)
│   ├── stage2_cls.onnx                 # Tầng 2: YOLO26n-cls 3 lớp dent/hole/rust (5.88 MB)
│   └── metrics_summary.txt             # Bảng điểm Val & Test chính thức
├── scripts/                            # Các script tiền xử lý & chia 70/20/10 chống Data Leakage
├── outputs_part_b/                     # 4 file mẫu JSONL đầu ra cho Đạt & ảnh overlay 4 góc
├── run_part_b_demo.py                  # Script chạy demo song song 4 luồng Two-Stage ONNX
├── train_two_stage_portguard.ipynb     # Notebook Google Colab huấn luyện 2 tầng
├── Bao_cao_Phan_B_PortGuard_AI.md      # Báo cáo kỹ thuật đầy đủ Phân hệ B
├── Phan_tich_Nguyen_nhan_mAP_thap.md   # Báo cáo phân tích thực nghiệm 6 mô hình
├── Tien_do_Phan_B.md                   # Tổng hợp tiến độ 7/7 đầu việc
└── requirements.txt                    # Thư viện Python cần thiết
```

---

## 4. Hướng dẫn cài đặt và chạy thử

```bash
pip install -r requirements.txt
python run_part_b_demo.py
```

- Khi ghép với **MediaMTX** của Ngọc, chỉ cần đổi 4 đường dẫn `.mp4` trong `STREAMS` của [`run_part_b_demo.py`](run_part_b_demo.py) thành 4 URL RTSP (`rtsp://localhost:8554/cam_left`, ...).
- Kết quả JSON chuẩn bàn giao cho Tầng 3 (Đạt) được xuất tại [`outputs_part_b/`](outputs_part_b/).
