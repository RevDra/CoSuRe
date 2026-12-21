# TỔNG HỢP TIẾN ĐỘ & TRẠNG THÁI CÁC ĐẦU VIỆC PHẦN B (PORTGUARD AI)

**Phân hệ:** Ý – AI phát hiện hư hại, phân loại và tối ưu  
**Cập nhật:** 20/12/2026  

---

## 1. Bảng tổng hợp 7 đầu việc được giao (theo `Phân công việc.docx`)

| STT | Đầu việc được giao | Trạng thái | Kết quả hiện tại | Tệp mã nguồn / Sản phẩm |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Thu thập / chuẩn bị dữ liệu & gán nhãn** (chia 70% Train / 20% Val / 10% Test, bỏ IMO) | **Đang làm (chưa chốt bộ Public đạt chuẩn)** | • Đã gán tay xong **180 ảnh 3D** sạch trên CVAT (473 đa giác).<br>• Đã tải & tiền xử lý **2 bộ Public trên Roboflow** (chia 70/20/10), nhưng cả 2 bộ đều cho kết quả train dưới 35% mAP50 (chưa đạt yêu cầu). | `scripts/extract_frames.py`<br>`scripts/prepare_dataset.py`<br>`scripts/prepare_v10_dataset.py`<br>`yolo_dataset/` |
| **2** | **Huấn luyện (Fine-tuning) `YOLO26n-seg`** khoanh vùng vết móp (`dent`), thủng (`hole`), rỉ sét (`rust`) & đánh giá Val/Test | **Đang làm (chưa đạt chỉ tiêu trên Public)** | • **Model 1 (180 ảnh 3D, 80/20):** Đạt **Box mAP50 ~89%**, **Mask mAP50 ~86%**, Precision ~92% — chạy tốt trên 4 video 3D.<br>• **Model 2 (Public v4, 70/20/10):** Val mAP50 = **19.53%**, Test = **34.55%** *(quá thấp)*.<br>• **Model 3 (Public v10, 70/20/10):**<br>&nbsp;&nbsp;- `yolo26n-seg`: Val = **31.61%**, Test = **30.12%** (`dent: 31.7%`, `hole: 25.2%`, `rust: 33.5%`) *(chưa đạt)*<br>&nbsp;&nbsp;- `yolo26s-seg`: Val = **31.37%**, Test = **26.67%** *(chưa đạt)* | `models/yolo26n_seg/best.onnx` (3D)<br>`models/yolo26n_seg_public/` (v4)<br>`models/yolo26n_seg_v10/` (v10 nano)<br>`models/yolo26s_seg_v10/` (v10 small)<br>`train_yolo26n_seg*.ipynb` |
| **3** | **Phân loại chủng loại container** (`20ft/40ft/45ft`, khô `G`, lạnh `R`) | **Đã xong phần code (chờ dữ liệu lạnh `R`)** | • Đã cài đặt đầy đủ bảng ánh xạ chủng loại + kích thước trong code.<br>• Model 3D hiện nhận diện đúng **100%** `container_dry_20ft` (34/34) và `container_dry_40ft` (10/10).<br>• Chưa có dữ liệu 3D cho container lạnh (`R`) vì 4 video đợt 1 của Ngọc chưa có mẫu `R`. | `ai_engine/config.py`<br>`ai_engine/damage_analyzer.py` |
| **4** | **Tính tỷ lệ hư hại $R = \frac{S_{\text{vùng\_lỗi}}}{S_{\text{bề\_mặt\_container}}} \times 100\%$ + trọng số** phân 3 mức (`LOW / MEDIUM / CRITICAL`) | **Đã hoàn thành 100%** | • Đã cài đặt tính diện tích thực theo số pixel mặt nạ (`mask.sum()`).<br>• Trọng số cấu hình: `hole = 3.0`, `dent = 1.5`, `rust = 1.0`.<br>• Phân 3 mức `LOW`, `MEDIUM`, `CRITICAL` và đã kiểm chứng hoạt động chính xác trên cả 4 video. | `ai_engine/config.py`<br>`ai_engine/damage_analyzer.py` |
| **5** | **Định vị lỗi theo mặt camera** (`left/right/top/rear`) và **phân khu** (`front/middle/rear`) | **Đã hoàn thành 100%** | • Gán mặt tự động theo ID camera.<br>• Tính tọa độ tâm vết lỗi chuẩn hóa theo trục dài container (tự đảo trục cho `cam_right`), chia 3 phân khu `front`, `middle`, `rear`. Đã kiểm chứng ra JSON đúng trên 4 luồng. | `ai_engine/config.py`<br>`ai_engine/damage_analyzer.py` |
| **6** | **Chuyển mô hình sang ONNX Runtime & tối ưu chạy song song 4 luồng**, xuất JSON bàn giao Đạt | **Đã hoàn thành 100%** | • Chạy thuần **ONNX Runtime** (không phụ thuộc PyTorch lúc chạy thật, tự ưu tiên TensorRT/CUDA nếu có GPU NVIDIA, tự fallback CPU).<br>• Chạy đồng thời **4 luồng song song** (`ThreadPoolExecutor(max_workers=4)`): ~64 ms/khung đơn luồng, xử lý 480 khung (4 luồng × 120) trong 31.65s trên CPU Ryzen 7.<br>• Xuất 4 file `.jsonl` chuẩn + ảnh overlay 4 góc (`demo_4views_grid.jpg`).<br>• Đã đổi toàn bộ sang đường dẫn tương đối để nhóm clone về chạy ngay. | `ai_engine/onnx_detector.py`<br>`ai_engine/multi_stream_runner.py`<br>`run_part_b_demo.py`<br>`outputs_part_b/` |
| **7** | **Áp dụng cơ chế kích hoạt theo vùng quan tâm (ROI Trigger)** để giảm tải | **Đã hoàn thành 100%** | • Đo biến thiên khung hình trên vùng ROI thu nhỏ `160×90` (`< 0.3 ms/khung`), chỉ bật AI khi có chuyển động $\ge 0.8\%$, kèm `cooldown = 12` khung và `heartbeat = 15` khung để không sót xe dừng yên. | `ai_engine/roi_trigger.py`<br>`ai_engine/config.py` |

---

## 2. Phân loại theo trạng thái hiện tại

### A. Các đầu việc ĐÃ HOÀN THÀNH (5 / 7 đầu việc)
1. **Đầu việc 3:** Cài đặt khung phân loại chủng loại container (`config.py`, `damage_analyzer.py`).
2. **Đầu việc 4:** Tính tỷ lệ hư hại $R\%$ từ pixel mặt nạ + trọng số loại tổn thương → phân 3 mức `LOW / MEDIUM / CRITICAL`.
3. **Đầu việc 5:** Định vị lỗi theo mặt camera (`left/right/top/rear`) và phân khu (`front/middle/rear`).
4. **Đầu việc 6:** Suy luận thuần ONNX Runtime (`best.onnx`), chạy song song 4 luồng camera, xuất dữ liệu chuẩn JSON bàn giao Đạt.
5. **Đầu việc 7:** Cơ chế ROI Trigger bỏ qua khung hình làn trống để giảm tải CPU/GPU.

> **Lưu ý:** Toàn bộ 5 đầu việc phần hệ thống (`ai_engine/`) đã hoàn thiện, chạy ổn định 0 lỗi và tách rời hoàn toàn với trọng số mô hình — chỉ cần thay file `best.onnx` đạt chuẩn vào là cả hệ thống tự chạy.

---

### B. Các đầu việc ĐANG LÀM / CHƯA ĐẠT CHỈ TIÊU (2 / 7 đầu việc)
1. **Đầu việc 1 — Chốt bộ Public Dataset sạch đạt chuẩn:**
   - Hai bộ Public đã thử (`4-only-damage-classes` và `Container Defect Detection v10`) đều cho kết quả train dưới 35% mAP50 nên không đạt yêu cầu.
   - **Cần làm:** Chọn lại một bộ Public Dataset trên Roboflow có điểm **mAP gốc hiển thị sẵn ≥ 70%** (hoặc chốt phương án dùng dữ liệu sạch 3D đã đạt 89% với trưởng nhóm).
2. **Đầu việc 2 — Huấn luyện mô hình `YOLO26n-seg` đạt độ chính xác cao trên tập Val/Test (70/20/10):**
   - Bản train trên 180 ảnh 3D đạt **~89% mAP50** (nhưng chưa chia 70/20/10 và chưa theo yêu cầu dùng Public Dataset của trưởng nhóm).
   - Các bản train trên Public v4 (19.5%) và Public v10 (31.6% nano / 31.4% small) đều dưới 50% — **không đạt để đưa vào chạy chính thức**.

---

## 3. Các việc còn lại để chốt bàn giao trước hạn 22/12

1. **Chốt 1 bộ dữ liệu sạch & train ra file `best.onnx` cuối cùng** đạt độ chính xác tin cậy (≥ 70% mAP50) theo đúng chuẩn 70/20/10.
2. **Thay file `best.onnx` cuối cùng** vào `models/yolo26n_seg/best.onnx` và chạy lại `run_part_b_demo.py` kiểm chứng trên 4 video 3D của Ngọc.
3. **Bàn giao thư mục `ai_engine/` + `best.onnx` + JSON mẫu** cho Đạt ghép nối vào ByteTrack / OCR / FastAPI (và đổi 4 đường dẫn `.mp4` sang RTSP MediaMTX khi Ngọc mở luồng).
4. **Cập nhật số liệu cuối cùng vào báo cáo & đẩy lên GitHub nhóm** (`RevDra/CoSuRe` sau khi được cấp quyền).
