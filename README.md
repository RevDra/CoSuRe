# PortGuard AI — Container Surface & Damage Recognition (CoSuRe)

Hệ thống Thị giác Máy tính Đa luồng giám sát container tại cổng kiểm soát thông minh (Smart Gate), tự động nhận diện chủng loại container, biển báo nguy hiểm IMO, khoanh vùng hư hại (móp, thủng, rỉ sét), tính tỷ lệ hư hại theo phân khu và tối ưu hóa suy luận song song 4 luồng.

---

## 1. Kiến trúc Phân hệ B (AI phát hiện hư hại, phân loại & tối ưu)

```mermaid
flowchart LR
    A["4 Luồng Camera 3D / RTSP<br/>(Left, Right, Top, Rear)"] --> B["ROI Trigger<br/>(Lọc khung hình trống)"]
    B -- "Có chuyển động" --> C["YOLO26n-seg<br/>(ONNX Runtime 4 luồng)"]
    B -- "Làn trống" --> SKIP["Bỏ qua AI (Giảm tải)"]
    C --> D["Phân loại Container<br/>& Biển báo IMO"]
    C --> E["Tính R% & Trọng số<br/>(LOW / MEDIUM / CRITICAL)"]
    C --> F["Định vị Mặt & Phân khu<br/>(front / middle / rear)"]
    D & E & F --> G["JSON chuẩn (.jsonl / API)<br/>Bàn giao Tầng 3 (Backend)"]
```

### Ảnh minh họa kết quả chạy thực tế song song 4 luồng ONNX Runtime

![Kết quả nhận diện 4 góc camera](outputs_part_b/demo_4views_grid.jpg)

---

## 2. Kết quả huấn luyện `YOLO26n-seg`

- **Dữ liệu tổng hợp (Synthetic Data):** 180 ảnh Full HD trích từ 4 góc camera 3D Unity, gán nhãn đa giác chuẩn `Ultralytics YOLO Segmentation 1.0` trên **CVAT** (21 lớp: 9 chủng loại container + 3 loại hư hại `dent`/`hole`/`rust` + 9 nhóm biển báo IMO), chia phân tầng 80/20 (**144 Train / 36 Validation**).
- **Môi trường huấn luyện:** Google Colab (GPU NVIDIA Tesla T4, 100 epochs, `imgsz=640`, notebook tại [`train_yolo26n_seg.ipynb`](train_yolo26n_seg.ipynb)).
- **Chỉ số đánh giá trên tập Validation:**
  - **Precision:** ~92% | **Recall:** ~85–88%
  - **Box mAP50:** ~89% (`mAP50-95`: ~72%)
  - **Mask mAP50:** ~86% (`mAP50-95`: ~64%)
  - Độ chính xác theo lớp trên tập Val: `container_dry_20ft` (**100%**), `container_dry_40ft` (**100%**), `dent` (**100%**), `hole` (**75%**), `rust` (**77.1%**).

![Biểu đồ huấn luyện YOLO26n-seg](models/yolo26n_seg/results.png)

---

## 3. Cấu trúc thư mục

```text
CoSuRe/
├── ai_engine/                        # Lõi xử lý AI Phân hệ B (Bước 3 -> Bước 7)
│   ├── config.py                     # 21 nhãn, trọng số lỗi, bản đồ mặt camera & ROI
│   ├── onnx_detector.py              # Bộ suy luận thuần ONNX Runtime cho YOLO26n-seg
│   ├── damage_analyzer.py            # Tính R%, trọng số 3 mức & định vị mặt/phân khu
│   ├── roi_trigger.py                # Cơ chế kích hoạt vùng quan tâm (ROI Trigger)
│   └── multi_stream_runner.py        # Chạy song song 4 luồng + vẽ overlay + xuất JSONL
├── models/yolo26n_seg/               # Trọng số đã huấn luyện & biểu đồ đánh giá
│   ├── best.pt                       # Trọng số PyTorch (6.31 MB)
│   ├── best.onnx                     # Mô hình tối ưu ONNX Runtime (10.63 MB)
│   ├── results.png                   # Biểu đồ Loss & mAP
│   └── confusion_matrix.png          # Ma trận nhầm lẫn trên tập Validation
├── scripts/
│   ├── extract_frames.py             # Trích xuất khung hình đại diện từ 4 video 3D
│   └── prepare_dataset.py            # Hợp nhất nhãn CVAT & chia tập Train/Val 80/20
├── yolo_dataset/                     # Bộ dữ liệu YOLO Segmentation (144 train / 36 val)
├── outputs_part_b/                   # Kết quả mẫu JSONL 4 luồng & ảnh overlay 4 góc
├── run_part_b_demo.py                # Script chạy demo song song 4 luồng
├── train_yolo26n_seg.ipynb           # Notebook huấn luyện trên Google Colab
├── Bao_cao_Phan_B_PortGuard_AI.md    # Báo cáo kỹ thuật chi tiết Phân hệ B
└── requirements.txt                  # Danh sách thư viện Python cần thiết
```

---

## 4. Hướng dẫn cài đặt và chạy thử

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy suy luận song song 4 luồng ONNX + ROI Trigger
1. Đặt 4 video đầu vào (`left_002.mp4`, `right_008.mp4`, `top_004.mp4`, `behind_003.mp4`) vào thư mục `Video/`, hoặc đổi trực tiếp 4 đường dẫn trong `STREAMS` của [`run_part_b_demo.py`](run_part_b_demo.py) thành luồng RTSP từ MediaMTX (ví dụ `rtsp://localhost:8554/cam_left`).
2. Chạy lệnh:
```bash
python run_part_b_demo.py
```
3. Kết quả JSON chuẩn bàn giao cho Tầng 3 (Backend/Aggregator) và ảnh trực quan sẽ được xuất vào thư mục `outputs_part_b/`.

---

## 5. Tài liệu chi tiết
- Xem báo cáo kỹ thuật đầy đủ tại: [`Bao_cao_Phan_B_PortGuard_AI.md`](Bao_cao_Phan_B_PortGuard_AI.md)
- Xem mô tả tổng thể dự án tại: [`noidung.md`](noidung.md)
