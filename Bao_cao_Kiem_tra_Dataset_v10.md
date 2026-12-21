# BÁO CÁO KIỂM TRA & TIỀN XỬ LÝ DỮ LIỆU PUBLIC DATASET (V10) — PORTGUARD AI (PHẦN B)

**Dự án:** PortGuard AI – Hệ thống Thị giác Máy tính Đa luồng Giám sát Container và Báo cáo Tự động tại Cảng vụ  
**Phân hệ:** Phần B – AI phát hiện hư hại, phân loại và tối ưu  
**Ngày cập nhật:** 20/12/2026  

---

## 1. Bối cảnh và lý do chuyển đổi sang Public Dataset v10

Theo thống nhất mới nhất của nhóm:
- **Bỏ 9 nhóm biển báo IMO** để tập trung độ chính xác vào phát hiện vết hư hại bề mặt (`dent`, `hole`, `rust`) và kết hợp OCR mã ISO 6346.
- Sử dụng **Public Dataset ảnh thực tế ngoài cảng trên Roboflow Universe** chia tỷ lệ **70% Train / 20% Val / 10% Test** để Fine-tune mô hình `YOLO26n-seg`, còn **4 video mô phỏng 3D** dùng làm nguồn đầu vào kiểm thử/demo thời gian thực.

### So sánh 2 bộ Public Dataset đã thử nghiệm

| Tiêu chí | Bộ cũ (`4-only-damage-classes`) | Bộ mới (`Container Defect Detection v10`) |
| :--- | :--- | :--- |
| **Nguồn Roboflow** | `project-ha37k/container-damage-detection-4-only-damage-classes` | `nishanthaivision/container-defect-detection-8yjig` (v10) |
| **Tổng ảnh gốc sau lọc trùng** | 1.301 ảnh | **2.366 ảnh** |
| **Chất lượng ảnh gốc** | Kém (chèn sẵn nhiễu chấm trắng/đen, lật ngược 180°, ảnh tối) | **Sạch, rõ nét**, có cả góc chụp cổng cảng thực tế |
| **Số mẫu `dent / hole / rust` (Train)** | 1.389 / **35** / 263 *(lệch 40:1)* | **1.723 / 405 / 2.159** *(cân bằng tốt, `hole` tăng 12 lần)* |
| **Kết quả đánh giá** | Val mAP50 = 19.53%, Test mAP50 = 34.55% *(quá thấp)* | **Đạt 6/6 tiêu chí kiểm định dữ liệu — sẵn sàng Fine-tune** |

---

## 2. Quy trình tiền xử lý dữ liệu (`scripts/prepare_v10_dataset.py`)

Từ file gốc `Container Defect Detection.v10-def-det_v10.yolov11.zip` (292.33 MB, 6.270 ảnh), script tiền xử lý đã thực hiện tự động 5 bước:

1. **Lọc trùng bản sao tăng cường (`.rf.<hash>`) chống rò rỉ dữ liệu (Data Leakage):** Gom nhóm theo tên ảnh gốc từ 6.270 bản sao về đúng **2.366 ảnh gốc duy nhất**, đảm bảo không có ảnh trùng lặp giữa Train, Val và Test.
2. **Chọn bản sao sạch nhất:** Khi 1 ảnh gốc có nhiều bản sao, tự động đo tỷ lệ pixel đen ở 4 góc ảnh để ưu tiên chọn bản **không bị xoay/viền đen**.
3. **Làm sạch và chuẩn hóa nhãn:** Kiểm tra ảnh hỏng (0 ảnh lỗi), loại bỏ khung nhiễu quá nhỏ (`< 0.5%` chiều ảnh), chuẩn hóa tọa độ trong đoạn `[0, 1]`.
4. **Chuẩn hóa định dạng YOLO Segmentation:** Chuyển đổi toàn bộ nhãn 3 lớp (`0: dent`, `1: hole`, `2: rust`) sang định dạng đa giác (`>= 7` token) để tương thích hoàn toàn với `YOLO26n-seg`.
5. **Chia phân tầng chuẩn 70% / 20% / 10% (Stratified Split):** Phân tầng theo lớp hiếm (`hole > dent > rust`) và đóng gói gọn nhẹ thành `portguard_v10_70_20_10.zip` (**100.17 MB**).

### Phân bố dữ liệu sau tiền xử lý (`v10_yolo_dataset`)

| Tập dữ liệu | Số ảnh | Tỷ lệ | `dent` (Móp) | `hole` (Thủng) | `rust` (Rỉ sét) | Tổng đối tượng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | **1.656** | **70.0%** | 1.723 | 405 | 2.159 | 4.287 |
| **Validation** | **473** | **20.0%** | 500 | 84 | 560 | 1.144 |
| **Test** | **237** | **10.0%** | 252 | 56 | 250 | 558 |
| **Tổng cộng** | **2.366** | **100.0%** | **2.475** | **545** | **2.969** | **5.989** |

---

## 3. Báo cáo kiểm định chất lượng dữ liệu theo 6 nguyên nhân phổ biến

| STT | Hạng mục kiểm tra | Kết luận | Chi tiết số liệu đo thực tế |
| :---: | :--- | :---: | :--- |
| **1** | **Nhãn sai hoặc không nhất quán** | **Đạt (Sạch)** | Trên toàn bộ 1.656 ảnh Train: **0** khung trùng lặp (`IoU > 0.80` cùng lớp), **0** khung xung đột lớp (`IoU > 0.80` khác lớp). Kiểm tra trực quan 9 ảnh mẫu ngẫu nhiên (3 `dent`, 3 `hole`, 3 `rust`) cho thấy tên lớp gán chính xác, chỉ bỏ sót nhẹ một vài đốm phụ nhỏ. |
| **2** | **Quá nhiều lớp, ít ảnh mỗi lớp** | **Đạt 100%** | `data.yaml` chỉ có đúng **3 lớp** (`0: dent`, `1: hole`, `2: rust`). Lớp ít mẫu nhất (`hole`) có **405 vật thể** trong tập Train (vượt ngưỡng tối thiểu 50–100 vật thể gấp 4 lần). |
| **3** | **Mất cân bằng lớp** | **Đạt (An toàn)** | Tỷ lệ `rust : dent : hole` là **5.3 : 4.2 : 1** — phản ánh sát phân bố thực tế ngoài cảng biển, không bị sụp lớp thiểu số như bộ cũ (40:1). |
| **4** | **Vật thể quá nhỏ vs `imgsz=640`** | **Giữ `imgsz=640`** | 100% ảnh gốc của bộ v10 có độ phân giải cố định **`640×640`** (tăng lên `960`/`1280` không tạo thêm chi tiết thực). Kích thước trung vị vết lỗi là **`57.0 × 88.5 px`**; có 34.4% vết `< 32 px` và 15.6% vết mảnh `< 16 px` (chủ yếu vệt rỉ hẹp trên nóc container). |
| **5** | **Độ mạnh mô hình (`nano` vs `small`)** | **Chạy `n`, dự phòng `s`** | Dùng **`yolo26n-seg.pt`** trước để đúng yêu cầu tối ưu chạy song song 4 luồng ONNX Runtime; nếu kết quả `mAP50` chưa đạt kỳ vọng có thể nâng nhẹ lên **`yolo26s-seg.pt`**. |
| **6** | **Lỗi pipeline tiền xử lý** | **Đạt 100% (0 lỗi)** | Kiểm tra toàn bộ 2.366 ảnh / 5.989 đa giác trên cả 3 tập: **0** file thiếu nhãn, **0** dòng polygon lỗi cú pháp, **0** tọa độ ngoài `[0, 1]`, không làm lệch tọa độ sau xuất định dạng YOLO. |

---

## 4. Kế hoạch huấn luyện & bước tiếp theo

1. **Huấn luyện (Fine-tuning) trên Google Colab (GPU T4):**
   - Notebook: `train_yolo26n_seg_v10.ipynb`
   - Bộ dữ liệu: `portguard_v10_70_20_10.zip` (100.17 MB)
   - Cấu hình tối ưu: `yolo26n-seg.pt`, `epochs=100`, `imgsz=640`, `batch=16`, `patience=25`, `cos_lr=True`, `close_mosaic=15`.
2. **Đánh giá và xuất mô hình:**
   - Tự động chấm điểm trên cả **Validation (20%)** và **Test (10%)** kèm `AP50` chi tiết từng lớp (`dent`, `hole`, `rust`) và ma trận nhầm lẫn.
   - Xuất mô hình chuẩn **ONNX (`best.onnx`, `opset=17`, `simplify=True`)** để tích hợp trực tiếp vào `ai_engine/` (chạy song song 4 luồng + ROI Trigger + tính $R\%$ & phân khu).
3. **Kiểm thử trên 4 luồng video 3D và hoàn thiện báo cáo tổng hợp:**
   - Nạp `best.onnx` mới vào `run_part_b_demo.py`, chạy kiểm thử thực tế trên 4 video mô phỏng 3D và cập nhật bảng kết quả cuối cùng vào `Bao_cao_Phan_B_PortGuard_AI.md`.
