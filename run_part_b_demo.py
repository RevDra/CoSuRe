"""
PortGuard AI - Script chạy thử nghiệm toàn bộ Phần B (Kiến trúc Two-Stage ONNX Runtime + ROI Trigger)
trên 4 luồng video thực tế từ môi trường 3D của Ngọc (hoặc thay bằng URL RTSP MediaMTX).
"""

import json
import os
import cv2
import numpy as np

from ai_engine.multi_stream_runner import run_4_streams_parallel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Kiến trúc Two-Stage ONNX (100% Public Dataset 70/20/10, 0% data leakage 3D):
# - Tầng 1: YOLO26n-seg khoanh vùng đa giác 'damage'
# - Tầng 2: YOLO26n-cls phân loại cận cảnh dent / hole / rust (86.1% Test / 89.1% Val)
STAGE1_SEG_ONNX = os.path.join(BASE_DIR, "models", "two_stage", "stage1_seg.onnx")
STAGE2_CLS_ONNX = os.path.join(BASE_DIR, "models", "two_stage", "stage2_cls.onnx")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs_part_b")

# Khi chạy thật với MediaMTX của Ngọc, chỉ cần đổi 4 đường dẫn này thành:
# "rtsp://localhost:8554/cam_left", "rtsp://localhost:8554/cam_right", ...
STREAMS = {
    "cam_left":  os.path.join(BASE_DIR, "Video", "left_002.mp4"),
    "cam_right": os.path.join(BASE_DIR, "Video", "right_008.mp4"),
    "cam_top":   os.path.join(BASE_DIR, "Video", "top_004.mp4"),
    "cam_rear":  os.path.join(BASE_DIR, "Video", "behind_003.mp4"),
}


def main():
    summaries = run_4_streams_parallel(
        onnx_path=STAGE1_SEG_ONNX,
        stage2_cls_onnx_path=STAGE2_CLS_ONNX,
        streams=STREAMS,
        output_dir=OUTPUT_DIR,
        frame_stride=3,   # lấy 10 fps từ video 30 fps để tối ưu thời gian thực
        max_frames=120,   # test nhanh 120 frame/luồng (đặt None khi chạy full)
        conf_threshold=0.22,
    )

    print("\n================ BÁO CÁO HIỆU NĂNG 4 LUỒNG TWO-STAGE ONNX + ROI TRIGGER ================")
    for s in summaries:
        print(
            f"- {s['camera_id']:10s} ({s['source']:14s}) | "
            f"Frames: {s['frames_processed']:3d} | AI chạy: {s['ai_runs']:3d} | "
            f"ROI bỏ qua: {s['roi_skipped']:3d} | Avg Infer: {s['avg_infer_ms']:5.1f} ms | "
            f"FPS: {s['effective_fps']:4.1f} | Mức lỗi: {s['severity_counts']}"
        )

    # In 1 mẫu JSON chuẩn bàn giao cho Đạt
    for cam in ("cam_left", "cam_right", "cam_rear", "cam_top"):
        sample_jsonl = os.path.join(OUTPUT_DIR, f"{cam}_results.jsonl")
        found = False
        with open(sample_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec["container_count"] > 0 and any(c["damages"] for c in rec["containers"]):
                    print(f"\n================ MẪU JSON TWO-STAGE BÀN GIAO CHO ĐẠT ({cam}) ================")
                    print(json.dumps(rec, indent=2, ensure_ascii=False))
                    found = True
                    break
        if found:
            break

    # Ghép 4 ảnh minh họa (trái, phải, nóc, cửa sau) thành 1 ảnh tổng hợp 2x2
    samples_dir = os.path.join(OUTPUT_DIR, "samples")
    imgs = []
    for cam in ("cam_left", "cam_right", "cam_top", "cam_rear"):
        p = os.path.join(samples_dir, f"{cam}_sample.jpg")
        if os.path.exists(p):
            imgs.append(cv2.resize(cv2.imread(p), (640, 360)))
    if len(imgs) == 4:
        grid = np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:])])
        grid_path = os.path.join(OUTPUT_DIR, "demo_4views_grid.jpg")
        cv2.imwrite(grid_path, grid)
        print(f"\nĐã lưu ảnh kết quả 4 luồng Two-Stage tại: {grid_path}")


if __name__ == "__main__":
    main()
