"""
PortGuard AI - Phần C: Web Dashboard Trung tâm (FastAPI) tích hợp trọn vẹn A + B + C + D.
- Phục vụ 4 luồng camera MJPEG trực quan có phủ lớp đồ họa AI Two-Stage ONNX + ROI Trigger.
- Đọc dữ liệu hợp nhất từ Phần B (outputs_part_b/*.jsonl) và Phần D (part_d/results/ocr_part_b.json).
- Xuất biên bản kiểm định PDF (ReportLab) & gửi cảnh báo tự động (Telegram / Webhook).
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ai_engine.config import DEFAULT_ROIS
from ai_engine.damage_analyzer import analyze_frame_detections
from ai_engine.multi_stream_runner import draw_overlay
from ai_engine.roi_trigger import ROITrigger
from ai_engine.two_stage_detector import TwoStageDefectDetector
from part_c.notifier import send_webhook_alert
from part_c.pdf_report import generate_inspection_pdf

OUTPUTS_B_DIR = os.path.join(BASE_DIR, "outputs_part_b")
PART_D_JSON = os.path.join(BASE_DIR, "part_d", "results", "ocr_part_b.json")
STATIC_DIR = os.path.join(BASE_DIR, "part_c", "static")
STAGE1_ONNX = os.path.join(BASE_DIR, "models", "two_stage", "stage1_seg.onnx")
STAGE2_ONNX = os.path.join(BASE_DIR, "models", "two_stage", "stage2_cls.onnx")

CAM_VIDEOS = {
    "cam_left":  os.path.join(BASE_DIR, "Video", "left_002.mp4"),
    "cam_right": os.path.join(BASE_DIR, "Video", "right_008.mp4"),
    "cam_top":   os.path.join(BASE_DIR, "Video", "top_004.mp4"),
    "cam_rear":  os.path.join(BASE_DIR, "Video", "behind_003.mp4"),
}

app = FastAPI(title="PortGuard AI — Integrated Smart Gate Dashboard (A+B+C+D)")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Khởi tạo dùng chung 1 bộ suy luận Two-Stage ONNX cho các luồng MJPEG trực tiếp
_detector: Optional[TwoStageDefectDetector] = None


def get_detector() -> TwoStageDefectDetector:
    global _detector
    if _detector is None:
        _detector = TwoStageDefectDetector(
            stage1_onnx_path=STAGE1_ONNX,
            stage2_onnx_path=STAGE2_ONNX,
            conf_threshold=0.22,
            intra_threads=2,
        )
    return _detector


def _load_merged_part_d() -> Dict[str, Any]:
    if not os.path.exists(PART_D_JSON):
        return {"sources": [], "part_b": {"by_code": {}, "unmatched": []}}
    with open(PART_D_JSON, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _load_part_b_summary() -> Dict[str, Any]:
    severity_totals = {"LOW": 0, "MEDIUM": 0, "CRITICAL": 0}
    damage_totals = {"dent": 0, "hole": 0, "rust": 0}
    latencies: List[float] = []
    cam_stats: Dict[str, Dict[str, Any]] = {}
    recent_events: List[Dict[str, Any]] = []

    for cam in ("cam_left", "cam_right", "cam_top", "cam_rear"):
        p = os.path.join(OUTPUTS_B_DIR, f"{cam}_results.jsonl")
        if not os.path.exists(p):
            continue
        frames = 0
        hits = 0
        cam_lat = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                frames += 1
                if rec.get("inference_ms", 0) > 0:
                    latencies.append(rec["inference_ms"])
                    cam_lat.append(rec["inference_ms"])
                for c in rec.get("containers", []):
                    hits += 1
                    sev = c.get("severity", "LOW")
                    severity_totals[sev] = severity_totals.get(sev, 0) + 1
                    for d in c.get("damages", []):
                        dt = d.get("type")
                        if dt in damage_totals:
                            damage_totals[dt] += 1
                    if len(recent_events) < 40 and c.get("damages"):
                        recent_events.append(
                            {
                                "camera_id": cam,
                                "face": rec.get("face", ""),
                                "frame_index": rec.get("frame_index", 0),
                                "severity": sev,
                                "damage_ratio_pct": c.get("total_damage_ratio_pct", 0.0),
                                "damage_types": sorted({d["type"] for d in c.get("damages", [])}),
                                "zones": sorted({d.get("zone", "-") for d in c.get("damages", [])}),
                                "inference_ms": rec.get("inference_ms", 0.0),
                            }
                        )
        cam_stats[cam] = {
            "frames": frames,
            "detections": hits,
            "avg_ms": round(sum(cam_lat) / max(1, len(cam_lat)), 1),
        }

    return {
        "severity_totals": severity_totals,
        "damage_totals": damage_totals,
        "avg_infer_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "cam_stats": cam_stats,
        "recent_events": recent_events,
    }


def _mjpeg_generator(cam_id: str) -> Generator[bytes, None, None]:
    video_path = CAM_VIDEOS.get(cam_id)
    if not video_path or not os.path.exists(video_path):
        return

    detector = get_detector()
    trigger = ROITrigger(DEFAULT_ROIS[cam_id])
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_idx = 0
                continue

            # Bước nhảy 6 frame để 4 luồng stream đồng thời trên trình duyệt mượt mà
            if frame_idx % 6 != 0:
                frame_idx += 1
                continue

            roi_box = trigger.get_roi_box(frame.shape)
            run_ai, _ = trigger.should_run_ai(frame)
            if run_ai:
                dets, ms = detector.predict(frame)
            else:
                dets, ms = [], 0.0

            ts_iso = datetime.now(timezone.utc).isoformat()
            rec = analyze_frame_detections(dets, cam_id, frame_idx, ts_iso, ms, fallback_roi_box=roi_box)
            vis = draw_overlay(frame, dets, rec, roi_box, run_ai)
            vis_small = cv2.resize(vis, (640, 360))
            ok, jpg = cv2.imencode(".jpg", vis_small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"

            frame_idx += 1
            time.sleep(0.06)
    finally:
        cap.release()


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(STATIC_DIR, "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/stream/{cam_id}")
def stream_camera(cam_id: str):
    if cam_id not in CAM_VIDEOS:
        raise HTTPException(status_code=404, detail="Unknown camera")
    return StreamingResponse(_mjpeg_generator(cam_id), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/media/demo-video")
def get_demo_video():
    webm = os.path.join(OUTPUTS_B_DIR, "demo_4views_web.webm")
    if os.path.exists(webm):
        return FileResponse(webm, media_type="video/webm")
    vid = os.path.join(OUTPUTS_B_DIR, "demo_4views_live.mp4")
    if not os.path.exists(vid):
        raise HTTPException(status_code=404, detail="Demo video not found")
    return FileResponse(vid, media_type="video/mp4")


@app.get("/api/media/snapshot/{cam_id}")
def get_snapshot(cam_id: str):
    p = os.path.join(OUTPUTS_B_DIR, "samples", f"{cam_id}_sample.jpg")
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/overview")
def get_overview():
    merged = _load_merged_part_d()
    part_b_sum = _load_part_b_summary()

    by_code = merged.get("part_b", {}).get("by_code", {})
    unmatched = merged.get("part_b", {}).get("unmatched", [])

    # Xây dựng bảng hợp nhất container (OCR ISO 6346 + Hư hại Phần B)
    containers_table = []
    for src in merged.get("sources", []):
        for cand in src.get("candidates", []):
            code = cand["container_code"]
            obs_list = by_code.get(code, [])
            top_obs = obs_list[0] if obs_list else None
            ev = cand.get("best_evidence") or {}
            containers_table.append(
                {
                    "container_code": code,
                    "source": src.get("source", "-"),
                    "frame_index": ev.get("frame_index", "-"),
                    "time_seconds": ev.get("time_seconds", 0.0),
                    "ocr_conf": round(float(ev.get("confidence", 0.0)) * 100, 1),
                    "check_digit_valid": bool(cand.get("check_digit_valid", False)),
                    "equipment_category_valid": bool(cand.get("equipment_category_valid", False)),
                    "matched_part_b": top_obs is not None,
                    "face": top_obs["face"] if top_obs else "left",
                    "damage_types": top_obs["damage_types"] if top_obs else [],
                    "damage_ratio_pct": top_obs["damage_ratio_pct"] if top_obs else 0.0,
                    "severity": top_obs["severity"] if top_obs else "UNMATCHED",
                    "observations": obs_list,
                }
            )

    return {
        "model_info": {
            "architecture": "Two-Stage ONNX Runtime (YOLO26n-seg + YOLO26n-cls)",
            "dataset": "100% Public Dataset v10 (70/20/10, 0% 3D Leakage)",
            "stage1_test_map50": 36.21,
            "stage2_val_acc": 89.12,
            "stage2_test_acc": 86.13,
            "stage2_per_class": {"dent": 89.96, "rust": 88.89, "hole": 54.35},
        },
        "part_b_summary": part_b_sum,
        "containers_table": containers_table,
        "unmatched_count": len(unmatched),
        "unmatched": unmatched,
    }


@app.get("/api/report/{container_code}/pdf")
def download_pdf(container_code: str):
    ov = get_overview()
    target = next((c for c in ov["containers_table"] if c["container_code"] == container_code), None)
    if not target:
        raise HTTPException(status_code=404, detail="Container code not found")

    evidence_img = os.path.join(OUTPUTS_B_DIR, "demo_4views_grid.jpg")
    pdf_bytes = generate_inspection_pdf(
        container_code=target["container_code"],
        iso_valid=target["check_digit_valid"],
        category_valid=target["equipment_category_valid"],
        observations=target["observations"],
        evidence_img_path=evidence_img,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="PortGuard_{container_code}.pdf"'},
    )


class NotifyRequest(BaseModel):
    container_code: str
    webhook_url: Optional[str] = ""
    telegram_bot_token: Optional[str] = ""
    telegram_chat_id: Optional[str] = ""


def _load_local_env() -> Dict[str, str]:
    env_map: Dict[str, str] = {}
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env_map[k.strip()] = v.strip()
    return env_map


@app.post("/api/notify")
def notify_shift_lead(req: NotifyRequest):
    ov = get_overview()
    target = next((c for c in ov["containers_table"] if c["container_code"] == req.container_code), None)
    if not target:
        raise HTTPException(status_code=404, detail="Container code not found")

    env_cfg = _load_local_env()
    tg_token = (req.telegram_bot_token or "").strip() or os.environ.get("TELEGRAM_BOT_TOKEN", "") or env_cfg.get("TELEGRAM_BOT_TOKEN", "")
    tg_chat = (req.telegram_chat_id or "").strip() or os.environ.get("TELEGRAM_CHAT_ID", "") or env_cfg.get("TELEGRAM_CHAT_ID", "")
    webhook = (req.webhook_url or "").strip() or os.environ.get("WEBHOOK_URL", "") or env_cfg.get("WEBHOOK_URL", "")

    return send_webhook_alert(
        record=target,
        webhook_url=webhook,
        telegram_bot_token=tg_token,
        telegram_chat_id=tg_chat,
    )


@app.post("/api/run-pipeline")
def rerun_part_d_merge():
    """Chạy lại trực tiếp pipeline OCR (Phần D) + ghép với Phần B ngay từ giao diện Web."""
    read_script = os.path.join(BASE_DIR, "part_d", "read_container.py")
    merge_script = os.path.join(BASE_DIR, "part_d", "merge_part_b.py")
    left_video = CAM_VIDEOS["cam_left"]

    p1 = subprocess.run(
        [sys.executable, read_script, left_video, "--at", "1.4", "8.5", "11.3", "--roi", "540", "495", "915", "100", "--scale", "1.5"],
        capture_output=True,
        text=True,
    )
    if p1.returncode != 0:
        raise HTTPException(status_code=500, detail=f"OCR failed: {p1.stderr}")

    p2 = subprocess.run(
        [sys.executable, merge_script, "--part-b", OUTPUTS_B_DIR],
        capture_output=True,
        text=True,
    )
    if p2.returncode != 0:
        raise HTTPException(status_code=500, detail=f"Merge failed: {p2.stderr}")

    return {"ok": True, "ocr_log": p1.stdout.strip(), "merge_log": p2.stdout.strip()}
