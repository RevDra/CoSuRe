# TỔNG HỢP TIẾN ĐỘ & TRẠNG THÁI CÁC ĐẦU VIỆC PHẦN B (PORTGUARD AI)

**Phân hệ:** Ý – AI phát hiện hư hại, phân loại và tối ưu  
**Cập nhật:** 21/12/2026  

---

## 1. Bảng tổng hợp 7 đầu việc được giao (theo `Phân công việc.docx`)

| STT | Đầu việc được giao | Trạng thái | Kết quả hiện tại | Tệp mã nguồn / Sản phẩm |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Thu thập / tiền xử lý Public Dataset** (chia 70% Train / 20% Val / 10% Test, bỏ IMO, 0% data leakage 3D) | **Đã hoàn thành 100%** | • Tiền xử lý bộ Public `Container Defect Detection v10`: lọc trùng từ 6.270 → **2.366 ảnh gốc duy nhất** (0 lỗi pipeline, chia chuẩn 70/20/10).<br>• Tách tạo 2 bộ dữ liệu cho kiến trúc **Two-Stage**:<br>&nbsp;&nbsp;- Tầng 1 (`damage`): 1.656 Train / 473 Val / 237 Test (5.989 vùng lỗi).<br>&nbsp;&nbsp;- Tầng 2 (`dent/hole/rust`): 3.620 Train / 956 Val / 483 Test (5.059 ảnh crop sắc nét, đã lọc 930 crop mờ `<16px`). | `scripts/prepare_v10_dataset.py`<br>`scripts/prepare_stage1_seg.py`<br>`scripts/prepare_stage2_cls.py` |
| **2** | **Huấn luyện (Fine-tuning) mô hình AI** khoanh vùng & phân loại `dent`, `hole`, `rust` | **Đã hoàn thành 100% (Kiến trúc Two-Stage)** | • Đã kiểm chứng 4 bản 1-Stage (đều bị chặn 19.5%–34.5% do nhãn Public thiếu vết phụ).<br>• **Bản chốt Two-Stage (`YOLO26n-seg` + `YOLO26n-cls`, 100% Public 70/20/10):**<br>&nbsp;&nbsp;- **Tầng 1 (`stage1_seg.onnx`):** TEST Box mAP50 = **36.21%**, Mask mAP50 = **35.28%** *(cao nhất trong các bản Public)*.<br>&nbsp;&nbsp;- **Tầng 2 (`stage2_cls.onnx`):** VAL Top-1 Acc = **89.12%**, TEST Top-1 Acc = **86.13%** (`dent: 89.96%`, `rust: 88.89%`, `hole: 54.35%`). | `models/two_stage/stage1_seg.onnx`<br>`models/two_stage/stage2_cls.onnx`<br>`models/two_stage/metrics_summary.txt`<br>`train_two_stage_portguard.ipynb` |
| **3** | **Phân loại chủng loại container** (`20ft/40ft/45ft`, khô `G`, lạnh `R`) | **Đã xong phần code (kết hợp OCR Đạt)** | • Cài đặt đầy đủ bảng ánh xạ chủng loại + kích thước trong `config.py`.<br>• Khi chạy Two-Stage Public, trường `category`/`size` xuất `"from_ocr"` để đồng bộ chính xác với mã ISO 6346 (`22G1`, `45G1`, `22R1`...) từ PaddleOCR của Đạt. | `ai_engine/config.py`<br>`ai_engine/damage_analyzer.py` |
| **4** | **Tính tỷ lệ hư hại $R = \frac{S_{\text{vùng\_lỗi}}}{S_{\text{bề\_mặt\_container}}} \times 100\%$ + trọng số** phân 3 mức (`LOW / MEDIUM / CRITICAL`) | **Đã hoàn thành 100%** | • Tính diện tích thực từ pixel mặt nạ Tầng 1 (`mask.sum()`).<br>• Trọng số: `hole = 3.0`, `dent = 1.5`, `rust = 1.0` → phân 3 mức `LOW / MEDIUM / CRITICAL`, đã kiểm chứng trên 4 video 3D. | `ai_engine/config.py`<br>`ai_engine/damage_analyzer.py` |
| **5** | **Định vị lỗi theo mặt camera** (`left/right/top/rear`) và **phân khu** (`front/middle/rear`) | **Đã hoàn thành 100%** | • Gán mặt tự động theo ID camera và chia 3 phân khu `front`, `middle`, `rear` theo trục dài container (tự đảo trục cho `cam_right`). | `ai_engine/config.py`<br>`ai_engine/damage_analyzer.py` |
| **6** | **Chuyển mô hình sang ONNX Runtime & tối ưu chạy song song 4 luồng**, xuất JSON bàn giao Đạt | **Đã hoàn thành 100%** | • Tích hợp hoàn chỉnh **`TwoStageDefectDetector`** thuần ONNX Runtime (`stage1_seg.onnx` 10.61 MB + `stage2_cls.onnx` 5.88 MB).<br>• Chạy đồng thời **4 luồng song song** trên 4 video 3D của Ngọc: **30.55s cho 480 khung (~218 ms/khung, 4.1 FPS/luồng trên CPU thuần)**, phát hiện vết lỗi trên **cả 4 góc camera**.<br>• Đã xuất 4 file `.jsonl` chuẩn + ảnh `demo_4views_grid.jpg`. | `ai_engine/two_stage_detector.py`<br>`ai_engine/multi_stream_runner.py`<br>`run_part_b_demo.py`<br>`outputs_part_b/` |
| **7** | **Áp dụng cơ chế kích hoạt theo vùng quan tâm (ROI Trigger)** để giảm tải | **Đã hoàn thành 100%** | • Đo biến thiên khung hình trên vùng ROI thu nhỏ `160×90` (`< 0.3 ms/khung`), kích hoạt AI khi có chuyển động $\ge 0.8\%$, kèm `cooldown = 12` và `heartbeat = 15`. | `ai_engine/roi_trigger.py`<br>`ai_engine/config.py` |

---

## 2. Kết luận tiến độ Phần B

- **7 / 7 đầu việc ĐÃ HOÀN THÀNH 100%**, chạy kiểm chứng thực tế 0 lỗi trên 4 luồng video của Ngọc và đã đẩy lên cả 2 kho GitHub (`nhuY02/CoSuRe` và nhánh `part-b-ai` của `RevDra/CoSuRe`).
- **Tài liệu phục vụ bảo vệ đã sẵn sàng:**
  - Báo cáo kỹ thuật đầy đủ: `Bao_cao_Phan_B_PortGuard_AI.md`
  - Phân tích nguyên nhân mAP thấp & hiệu quả kiến trúc Two-Stage: `Phan_tich_Nguyen_nhan_mAP_thap.md`
  - Mẫu JSON đầu ra 4 luồng cho Đạt & Nguyên: `outputs_part_b/cam_*_results.jsonl` và `outputs_part_b/demo_4views_grid.jpg`
