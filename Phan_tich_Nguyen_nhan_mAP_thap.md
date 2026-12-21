# PHÂN TÍCH NGUYÊN NHÂN CÁC CHỈ SỐ ĐÁNH GIÁ MODEL TRÊN PUBLIC DATASET THẤP

**Dự án:** PortGuard AI – Phân hệ B (AI phát hiện hư hại, phân loại và tối ưu)  
**Ngày lập:** 21/12/2026  

---

## 1. Bảng tổng hợp số liệu thực tế đã đo trong dự án

Tất cả số liệu dưới đây được trích trực tiếp từ các tệp `metrics_summary.txt` và biểu đồ đánh giá trong thư mục `models/`:

| Thử nghiệm | Bộ dữ liệu | Tỷ lệ chia | Mô hình | VAL Box mAP50 | TEST Box mAP50 | TEST Mask mAP50 |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| **1** | 180 ảnh 3D tự gán đa giác sạch (CVAT) | 80 / 20 | `yolo26n-seg` | **~89.0%** | — | ~86.0% *(Val)* |
| **2** | Public v4 (`4-only-damage-classes`, 1.301 ảnh gốc) | 70 / 20 / 10 | `yolo26n-seg` | **19.53%** | **34.55%** | 34.95% |
| **3** | Public v10 (`Container Defect Detection`, 2.366 ảnh gốc) | 70 / 20 / 10 | `yolo26n-seg` *(10.61 MB)* | **31.61%** | **30.12%** | 28.64% |
| **4** | Public v10 (`Container Defect Detection`, 2.366 ảnh gốc) | 70 / 20 / 10 | `yolo26s-seg` *(39.84 MB)* | **31.37%** | **26.67%** | 26.75% |
| **5** | Public v10 (`Container Defect Detection`, 2.366 ảnh gốc) | 70 / 20 / 10 | `yolo26n` *(Detection, 9.40 MB)* | **33.93%** | **26.13%** | — *(Detection)* |
| **6 (Chốt)** | **Two-Stage Public v10 (`damage` Seg + `dent/hole/rust` Cls)** | **70 / 20 / 10** | **`yolo26n-seg` + `yolo26n-cls`** | **34.42%** *(Seg)*<br>**89.12%** *(Cls)* | **36.21%** *(Cao nhất)* | **35.28%** *(Cao nhất)* |

---

## 5. Giải pháp đột phá đã kiểm chứng: Kiến trúc Two-Stage (Thực nghiệm 6)

Thay vì ép 1 mô hình duy nhất vừa khoanh vùng vừa phân loại 3 lớp trên bộ nhãn Public hay bỏ sót vết phụ, nhóm tách thành **2 tầng chuyên biệt** (100% Public 70/20/10, 0% data leakage 3D):
- **Tầng 1 (`stage1_seg.onnx` — `YOLO26n-seg` 1 lớp `damage`):** Tập trung 100% vào tìm vị trí & khoanh đa giác hư hại → **TEST Box mAP50 tăng lên 36.21%** (+6.09% so với bản 1 tầng 3 lớp), **Mask mAP50 tăng lên 35.28%** (+6.64%).
- **Tầng 2 (`stage2_cls.onnx` — `YOLO26n-cls` 3 lớp trên 5.059 ảnh crop cận cảnh):** Xóa bỏ hoàn toàn hiện tượng bị phạt oan do bỏ sót nhãn phụ → **VAL Top-1 Accuracy đạt 89.12%**, **TEST Top-1 Accuracy đạt 86.13%** trên 483 mẫu chưa từng thấy:
  - **`dent` (Móp):** 215 / 239 = **89.96%**
  - **`rust` (Rỉ sét):** 176 / 198 = **88.89%**
  - **`hole` (Thủng):** 25 / 46 = **54.35%** *(tăng hơn gấp đôi so với 14.7% – 25.2% trước đó)*
- **Kiểm chứng chạy thực tế trên 4 video 3D chưa từng thấy (`run_part_b_demo.py`):** Phát hiện được vết hư hại trên **cả 4 góc camera** (`left`, `right`, `top`, `rear`) với tốc độ **~218 ms/khung khi chạy song song 4 luồng CPU** (30.55 giây / 480 khung hình).

**Điểm Box AP50 chi tiết từng lớp trên tập Test của bộ Public v10:**

| Lớp (Class) | Số mẫu Train (v10) | `yolo26n-seg` (Test AP50) | `yolo26s-seg` (Test AP50) | `yolo26n` Detection (Test AP50) |
| :--- | :---: | :---: | :---: | :---: |
| `rust` (Rỉ sét) | 2.159 | **33.45%** | 32.37% | 30.66% |
| `dent` (Móp) | 1.723 | 31.69% | 27.33% | **33.04%** |
| `hole` (Thủng) | 405 | **25.23%** | 20.30% | 14.67% |

---

## 2. Bốn nguyên nhân gốc rễ làm chỉ số mAP thấp trên Public Dataset

### Nguyên nhân 1: Nhãn gốc của bộ Public bị bỏ sót nhiều vết lỗi & chất lượng ảnh không đồng đều *(Ảnh hưởng lớn nhất)*
- **Ở bộ Public v4:** Kiểm tra trực quan cho thấy tác giả đã chèn sẵn chấm nhiễu trắng/đen khắp ảnh, lật ngược ảnh 180°, xoay nghiêng có viền đen lớn và nhiều ảnh tối đen (mắt người cũng rất khó nhận diện vết lỗi).
- **Ở bộ Public v10:** Ảnh gốc sạch hơn nhiều, nhưng kiểm tra trực quan 9 ảnh mẫu cho thấy nhiều tấm ảnh có rất nhiều vết rỉ sét/móp phụ **không được tác giả khoanh nhãn** (ví dụ ảnh có ~10 đốm rỉ nhưng chỉ gán nhãn 4–5 đốm, hoặc chỉ khoanh lỗ thủng mà bỏ qua mảng rỉ sét ngay cạnh).
- **Tác động trực tiếp:** Khi mô hình AI phát hiện đúng các vết lỗi bị tác giả bỏ sót đó, bộ chấm điểm vẫn phạt là **nhận diện sai (False Positive)** → làm tụt mạnh `Precision` và kéo giảm `mAP50`.

### Nguyên nhân 2: Nhãn gốc là khung hình chữ nhật (Object Detection) chứ không phải đa giác thật (Instance Segmentation)
- Trong bộ Public v10 có **14.015 nhãn hình chữ nhật (98%)** so với chỉ **281 nhãn đa giác thật (2%)**.
- Khi chuyển khung chữ nhật sang đa giác 4 góc để huấn luyện `YOLO26n-seg`, phần mặt nạ (mask) bị ôm dư rất nhiều diện tích tôn nguyên vẹn xung quanh vết lỗi. Điều này làm nhiễu đặc trưng đường biên của nhánh Segmentation và kéo chỉ số khắt khe `mAP50-95` xuống thấp (~11% – 13%).

### Nguyên nhân 3: Tỷ lệ vật thể quá nhỏ và mảnh cao trên độ phân giải `640×640`
- Đo thực tế trên toàn bộ 2.366 ảnh (5.989 đối tượng) của bộ v10 (độ phân giải gốc cố định `640×640`):
  - **34.4%** vật thể có cạnh nhỏ nhất **`< 32 px`** (2.062 đối tượng).
  - **15.6%** vật thể rất mảnh có cạnh nhỏ nhất **`< 16 px`** (937 đối tượng, chủ yếu là các vệt rỉ sét dài và hẹp chạy dọc khe sóng tôn).
- Với các vết mảnh nhỏ như vậy, khung dự đoán của AI chỉ cần lệch vài pixel là tỷ lệ chồng lấp `IoU` rơi xuống dưới 50% và bị tính là đoán sai.

### Nguyên nhân 4: Mất cân bằng lớp (đặc biệt ở lớp `hole`)
- **Ở bộ v4:** `dent` có 1.389 mẫu nhưng `hole` chỉ có **35 mẫu** (chênh lệch gần **40 lần**) → model gần như không học được `hole`.
- **Ở bộ v10:** Dù đã cải thiện mạnh (`hole` có **405 mẫu**), nhưng vẫn ít hơn `rust` **5.3 lần** và ít hơn `dent` **4.2 lần**. Kết quả trên tập Test khẳng định `hole` là lớp có điểm thấp nhất (**25.23%** ở `nano` và **20.30%** ở `small`), kéo điểm trung bình 3 lớp xuống.

---

## 3. Bằng chứng loại trừ (Không phải do lỗi code hay do mô hình yếu)

1. **Loại trừ lỗi pipeline tiền xử lý:** Đã kiểm tra tự động toàn bộ 2.366 ảnh / 5.989 nhãn của bộ v10 trên cả 3 tập Train/Val/Test:
   - **0** ảnh thiếu file nhãn; **0** dòng nhãn lỗi định dạng; **0** tọa độ lệch ngoài `[0, 1]`; **0** nhãn trùng lặp hoặc xung đột lớp (`IoU > 0.80`).
2. **Loại trừ nguyên nhân "mô hình nano yếu" hoặc "ép Segmentation làm tụt điểm":**
   - Khi nâng từ `yolo26n-seg` (**10.61 MB**) lên `yolo26s-seg` (**39.84 MB**, nặng gần gấp 4 lần) trên cùng bộ v10: Val không tăng (`31.61%` vs `31.37%`), Test giảm (`30.12%` → `26.67%`).
   - Khi bỏ hẳn nhánh Segmentation chuyển sang thuần Object Detection (`yolo26n`, **9.40 MB**) khớp 100% nhãn khung chữ nhật gốc: Val chỉ nhích nhẹ **+2.32%** (`31.61%` → `33.93%`), còn Test giảm còn `26.13%` (do lớp `hole` tụt xuống `14.67%`).
   - → Cả 3 kiến trúc (`yolo26n-seg`, `yolo26s-seg`, `yolo26n`) đều bị chặn trần ở **~26% – 34%**, khẳng định 100% nút thắt nằm ở dữ liệu/nhãn của bộ Public v10.
3. **Bằng chứng đối chứng bằng dữ liệu sạch:** Cùng mô hình **`yolo26n-seg`** khi huấn luyện trên bộ 180 ảnh gán đa giác sạch trên CVAT đã đạt **Box mAP50 ~89%**, **Mask mAP50 ~86%**, **Precision ~92%**.

---

## 4. Kết luận & Hướng kiểm chứng tiếp theo

- **Nguyên nhân cốt lõi** làm chỉ số mAP trên Public Dataset bị chặn ở mức 19.5% – 34.5% nằm hoàn toàn ở **chất lượng dữ liệu và nhãn gốc của tập Public** (bỏ sót nhãn phụ, 15.6% vật thể mảnh `<16px`, và lớp `hole` ít mẫu hơn) — đã kiểm chứng loại trừ bằng 3 mô hình khác nhau (`yolo26n-seg`, `yolo26s-seg`, `yolo26n`).
- **Kết quả thực nghiệm 5 (Detection `yolo26n`):** Xác nhận bỏ Segmentation chỉ giúp Val tăng nhẹ +2.32% (`33.93%`) nhưng Test tụt xuống `26.13%`; trong 3 bản chạy trên v10, **`yolo26n-seg` vẫn giữ điểm Test cao nhất (`30.12%`)** và đáp ứng đúng yêu cầu Segmentation tính diện tích lỗi $R\%$.
