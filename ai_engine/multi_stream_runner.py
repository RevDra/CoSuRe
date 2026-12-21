"""
PortGuard AI - Bước 6 & 7:
Chạy song song 4 luồng camera bằng ONNX Runtime + ROI Trigger,
vẽ overlay trực quan và xuất kết quả JSON chuẩn bàn giao cho Đạt (Tầng 3).
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .config import COLORS_BGR, DEFAULT_ROIS
from .damage_analyzer import analyze_frame_detections
from .onnx_detector import Detection, YoloSegONNX
from .roi_trigger import ROITrigger
from .two_stage_detector import TwoStageDefectDetector


def draw_overlay(
    frame: np.ndarray,
    detections: List[Detection],
    record: Dict[str, Any],
    roi_box: Tuple[int, int, int, int],
    ai_active: bool,
) -> np.ndarray:
    """Vẽ khung ROI, mask đa giác, nhãn phân loại, tỷ lệ R% và mức độ nghiêm trọng."""
    vis = frame.copy()
    overlay = frame.copy()

    # 1. Vẽ khung ROI Trigger
    rx1, ry1, rx2, ry2 = roi_box
    roi_color = (0, 255, 0) if ai_active else (140, 140, 140)
    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), roi_color, 2)
    status_txt = f"{record['camera_id']} | {'AI ON' if ai_active else 'ROI IDLE'} | {record['inference_ms']:.1f}ms"
    cv2.putText(vis, status_txt, (rx1 + 8, max(28, ry1 + 26)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, roi_color, 2)

    # 2. Phủ mask đa giác lên ảnh
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        if d.class_name.startswith("container"):
            color = COLORS_BGR["container"]
        elif d.class_name in COLORS_BGR:
            color = COLORS_BGR[d.class_name]
        else:
            color = COLORS_BGR["imo"]

        roi_ov = overlay[y1:y2, x1:x2]
        if roi_ov.shape[:2] == d.mask.shape[:2]:
            roi_ov[d.mask > 0] = color

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if not d.class_name.startswith("container"):
            cv2.putText(
                vis,
                f"{d.class_name} {d.confidence:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

    vis = cv2.addWeighted(overlay, 0.28, vis, 0.72, 0)

    # 3. Gắn thẻ tổng hợp của từng container (loại + R% + Severity)
    for c in record.get("containers", []):
        x1, y1, x2, y2 = c["bbox"]
        sev = c["severity"]
        sev_color = COLORS_BGR.get(sev, (255, 255, 255))
        label = f"{c['category'].upper()} {c['size']} | R={c['total_damage_ratio_pct']:.2f}% | {sev}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 12)), (x1 + tw + 10, max(th + 12, y1)), sev_color, -1)
        cv2.putText(vis, label, (x1 + 5, max(th + 6, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        for dmg in c["damages"]:
            dx1, dy1, _, _ = dmg["bbox"]
            tag = f"{dmg['type']} ({dmg['zone']}) {dmg['damage_ratio_pct']:.2f}%"
            cv2.putText(vis, tag, (dx1, max(35, dy1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return vis


def process_single_stream(
    camera_id: str,
    source: str,
    detector: YoloSegONNX,
    out_jsonl_path: str,
    sample_out_dir: Optional[str] = None,
    frame_stride: int = 3,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """Xử lý 1 luồng video (file .mp4 hoặc RTSP URL MediaMTX) với ROI Trigger."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video stream: {source}")

    trigger = ROITrigger(DEFAULT_ROIS[camera_id])
    t_start = time.perf_counter()

    processed = 0
    ai_runs = 0
    ai_skipped = 0
    total_infer_ms = 0.0
    severity_counts = {"LOW": 0, "MEDIUM": 0, "CRITICAL": 0}
    saved_sample = False

    os.makedirs(os.path.dirname(out_jsonl_path), exist_ok=True)
    with open(out_jsonl_path, "w", encoding="utf-8") as f_out:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue
            if max_frames is not None and processed >= max_frames:
                break

            processed += 1
            ts_iso = datetime.now(timezone.utc).isoformat()
            run_ai, _ = trigger.should_run_ai(frame)

            if run_ai:
                detections, infer_ms = detector.predict(frame)
                ai_runs += 1
                total_infer_ms += infer_ms
            else:
                detections, infer_ms = [], 0.0
                ai_skipped += 1

            record = analyze_frame_detections(
                detections,
                camera_id,
                frame_idx,
                ts_iso,
                infer_ms,
                fallback_roi_box=trigger.get_roi_box(frame.shape),
            )
            record["roi_triggered"] = run_ai
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

            for c in record["containers"]:
                severity_counts[c["severity"]] = severity_counts.get(c["severity"], 0) + 1

            # Lưu 1 ảnh minh họa có lỗi đẹp cho mỗi camera để kiểm tra trực quan
            if (
                sample_out_dir
                and not saved_sample
                and record["container_count"] > 0
                and any(len(c["damages"]) > 0 for c in record["containers"])
            ):
                os.makedirs(sample_out_dir, exist_ok=True)
                vis = draw_overlay(frame, detections, record, trigger.get_roi_box(frame.shape), run_ai)
                cv2.imwrite(os.path.join(sample_out_dir, f"{camera_id}_sample.jpg"), vis)
                saved_sample = True

            frame_idx += 1

    cap.release()
    elapsed = time.perf_counter() - t_start
    avg_infer_ms = (total_infer_ms / ai_runs) if ai_runs > 0 else 0.0
    eff_fps = processed / elapsed if elapsed > 0 else 0.0

    return {
        "camera_id": camera_id,
        "source": os.path.basename(source),
        "frames_processed": processed,
        "ai_runs": ai_runs,
        "roi_skipped": ai_skipped,
        "avg_infer_ms": round(avg_infer_ms, 1),
        "effective_fps": round(eff_fps, 1),
        "severity_counts": severity_counts,
        "output_jsonl": out_jsonl_path,
    }


def run_4_streams_parallel(
    onnx_path: str,
    streams: Dict[str, str],
    output_dir: str,
    frame_stride: int = 3,
    max_frames: Optional[int] = None,
    stage2_cls_onnx_path: Optional[str] = None,
    conf_threshold: float = 0.25,
) -> List[Dict[str, Any]]:
    """Bước 6: Khởi chạy song song 4 luồng camera bằng ThreadPoolExecutor + ONNX Runtime.
    Nếu truyền `stage2_cls_onnx_path`, tự động chạy kiến trúc Two-Stage (Segmenter -> Classifier).
    """
    os.makedirs(output_dir, exist_ok=True)
    samples_dir = os.path.join(output_dir, "samples")

    if stage2_cls_onnx_path:
        detector = TwoStageDefectDetector(
            stage1_onnx_path=onnx_path,
            stage2_onnx_path=stage2_cls_onnx_path,
            conf_threshold=conf_threshold,
            intra_threads=2,
        )
        print(f"[PortGuard AI] Mode: TWO-STAGE ONNX (Stage1 Seg + Stage2 Cls) | Provider: {detector.active_provider}")
    else:
        detector = YoloSegONNX(
            onnx_path=onnx_path,
            imgsz=640,
            conf_threshold=conf_threshold,
            intra_threads=2,
        )
        print(f"[PortGuard AI] Mode: SINGLE-STAGE ONNX | Provider: {detector.active_provider}")

    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=len(streams)) as pool:
        futures = {
            pool.submit(
                process_single_stream,
                cam_id,
                src,
                detector,
                os.path.join(output_dir, f"{cam_id}_results.jsonl"),
                samples_dir,
                frame_stride,
                max_frames,
            ): cam_id
            for cam_id, src in streams.items()
        }
        for fut in futures:
            results.append(fut.result())

    total_time = time.perf_counter() - t0
    print(f"\n[PortGuard AI] Finished 4 parallel streams in {total_time:.2f}s")
    return sorted(results, key=lambda r: r["camera_id"])
