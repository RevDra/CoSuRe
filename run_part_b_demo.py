"""
PortGuard AI - Script chạy thử nghiệm toàn bộ Phần B (Bước 3 -> Bước 7)
trên 4 luồng video thực tế từ môi trường 3D của Ngọc (hoặc thay bằng URL RTSP MediaMTX).
"""

import json
import os
import cv2
import numpy as np

from ai_engine.multi_stream_runner import run_4_streams_parallel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_MODEL = os.path.join(BASE_DIR, "models", "yolo26n_seg", "best.onnx")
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
        onnx_path=ONNX_MODEL,
        streams=STREAMS,
        output_dir=OUTPUT_DIR,
        frame_stride=3,   # lấy 10 fps từ video 30 fps để tối ưu thời gian thực
        max_frames=120,   # test nhanh 120 frame/luồng (bỏ giới hạn = None khi chạy full)
    )

    print("\n================ BÁO CÁO HIỆU NĂNG 4 LUỒNG ONNX + ROI TRIGGER ================")
    for s in summaries:
        print(
            f"- {s['camera_id']:10s} ({s['source']:14s}) | "
            f"Frames: {s['frames_processed']:3d} | AI chạy: {s['ai_runs']:3d} | "
            f"ROI bỏ qua: {s['roi_skipped']:3d} | Avg Infer: {s['avg_infer_ms']:5.1f} ms | "
            f"FPS: {s['effective_fps']:4.1f} | Mức lỗi: {s['severity_counts']}"
        )

    # In 1 mẫu JSON chuẩn bàn giao cho Đạt
    sample_jsonl = os.path.join(OUTPUT_DIR, "cam_left_results.jsonl")
    with open(sample_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["container_count"] > 0 and any(c["damages"] for c in rec["containers"]):
                print("\n================ MẪU JSON BÀN GIAO CHO ĐẠT (TẦNG 3) ================")
                print(json.dumps(rec, indent=2, ensure_ascii=False))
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
        print(f"\nĐã lưu ảnh kết quả 4 luồng tại: {grid_path}")


if __name__ == "__main__":
    main()
