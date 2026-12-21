"""
PortGuard AI - Xuất video Demo trực quan 2x2 (4 góc camera đồng thời)
chạy thực tế bằng kiến trúc Two-Stage ONNX (stage1_seg.onnx + stage2_cls.onnx) + ROI Trigger.
"""

import os
from datetime import datetime, timezone
import cv2
import numpy as np

from ai_engine.config import DEFAULT_ROIS
from ai_engine.damage_analyzer import analyze_frame_detections
from ai_engine.multi_stream_runner import draw_overlay
from ai_engine.roi_trigger import ROITrigger
from ai_engine.two_stage_detector import TwoStageDefectDetector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE1_ONNX = os.path.join(BASE_DIR, "models", "two_stage", "stage1_seg.onnx")
STAGE2_ONNX = os.path.join(BASE_DIR, "models", "two_stage", "stage2_cls.onnx")
OUT_VIDEO = os.path.join(BASE_DIR, "outputs_part_b", "demo_4views_live.mp4")

STREAMS = [
    ("cam_left",  os.path.join(BASE_DIR, "Video", "left_002.mp4")),
    ("cam_right", os.path.join(BASE_DIR, "Video", "right_008.mp4")),
    ("cam_top",   os.path.join(BASE_DIR, "Video", "top_004.mp4")),
    ("cam_rear",  os.path.join(BASE_DIR, "Video", "behind_003.mp4")),
]

FRAME_STRIDE = 3      # 30fps / 3 = 10fps đầu ra mượt mà
NUM_OUT_FRAMES = 90   # 9 giây demo (90 frames x 4 góc camera = 360 lượt suy luận)
CELL_W, CELL_H = 640, 360


def main():
    detector = TwoStageDefectDetector(
        stage1_onnx_path=STAGE1_ONNX,
        stage2_onnx_path=STAGE2_ONNX,
        conf_threshold=0.22,
        intra_threads=4,
    )
    caps = {cid: cv2.VideoCapture(src) for cid, src in STREAMS}
    triggers = {cid: ROITrigger(DEFAULT_ROIS[cid]) for cid, _ in STREAMS}

    os.makedirs(os.path.dirname(OUT_VIDEO), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_VIDEO, fourcc, 10.0, (CELL_W * 2, CELL_H * 2))

    print(f"Rendering {NUM_OUT_FRAMES} frames (2x2 1280x720 @ 10 FPS) -> {OUT_VIDEO}")
    for step in range(NUM_OUT_FRAMES):
        tiles = []
        frame_idx = step * FRAME_STRIDE
        ts_iso = datetime.now(timezone.utc).isoformat()

        for cid, _ in STREAMS:
            cap = caps[cid]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
                tiles.append(cv2.resize(frame, (CELL_W, CELL_H)))
                continue

            roi_box = triggers[cid].get_roi_box(frame.shape)
            run_ai, _ = triggers[cid].should_run_ai(frame)
            if run_ai:
                dets, ms = detector.predict(frame)
            else:
                dets, ms = [], 0.0

            rec = analyze_frame_detections(dets, cid, frame_idx, ts_iso, ms, fallback_roi_box=roi_box)
            vis = draw_overlay(frame, dets, rec, roi_box, run_ai)
            tiles.append(cv2.resize(vis, (CELL_W, CELL_H)))

        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        writer.write(grid)
        if (step + 1) % 30 == 0:
            print(f"  Progress: {step + 1}/{NUM_OUT_FRAMES} frames...")

    writer.release()
    for cap in caps.values():
        cap.release()
    print(f"Done! Saved demo video: {OUT_VIDEO} ({os.path.getsize(OUT_VIDEO)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
