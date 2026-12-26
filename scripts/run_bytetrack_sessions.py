"""
PortGuard AI - Chạy ByteTrack gom từng lượt xe container qua cổng thành 1 hồ sơ duy nhất.
Đọc 4 file kết quả Phần B (outputs_part_b/cam_*_results.jsonl) + kết quả OCR Phần D
(part_d/results/ocr_part_b.json), chạy thuật toán ByteTrack theo dõi vết lỗi & lượt xe
xuyên suốt các khung hình, xuất báo cáo tổng hợp outputs_part_b/tracked_sessions.json.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from ai_engine.bytetrack import ByteTracker

PART_B_DIR = BASE_DIR / "outputs_part_b"
PART_D_JSON = BASE_DIR / "part_d" / "results" / "ocr_part_b.json"
OUT_JSON = PART_B_DIR / "tracked_sessions.json"

CAMERAS = [
    ("cam_left", "left_002.mp4", "left", "L"),
    ("cam_right", "right_008.mp4", "right", "R"),
    ("cam_top", "top_004.mp4", "top", "T"),
    ("cam_rear", "behind_003.mp4", "rear", "B"),
]

SEVERITY_RANK = {"LOW": 1, "MEDIUM": 2, "CRITICAL": 3}


def load_ocr_map() -> Dict[str, List[Dict[str, Any]]]:
    """Đọc danh sách mã OCR (theo tên video nguồn) từ part_d/results/ocr_part_b.json."""
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not PART_D_JSON.exists():
        return by_source
    data = json.loads(PART_D_JSON.read_text(encoding="utf-8"))
    for src in data.get("sources", []):
        source_name = src.get("source")
        for cand in src.get("candidates", []):
            ev = cand.get("best_evidence") or {}
            by_source[source_name].append({
                "container_code": cand.get("container_code"),
                "frame_index": ev.get("frame_index"),
                "time_seconds": ev.get("time_seconds"),
                "ocr_confidence": ev.get("ocr_confidence"),
                "iso_valid": bool(cand.get("check_digit_valid") and cand.get("equipment_category_valid")),
            })
    return by_source


def track_camera_stream(
    cam_id: str,
    source_video: str,
    face: str,
    prefix: str,
    ocr_list: List[Dict[str, Any]],
    pass_gap_frames: int = 18,
) -> Dict[str, Any]:
    """
    Chạy ByteTrack cho 1 luồng camera:
    1. Gán track_id cho từng vết hư hại xuyên suốt các khung hình (2-stage High/Low IoU + velocity).
    2. Gom các khung liên tiếp có xe đi qua (ngăn cách khi làn trống > pass_gap_frames) thành
       1 hồ sơ lượt xe duy nhất (Pass Session) để mỗi lượt xe chỉ tạo đúng 1 hồ sơ.
    """
    jsonl_path = PART_B_DIR / f"{cam_id}_results.jsonl"
    if not jsonl_path.exists():
        return {"camera_id": cam_id, "error": f"Missing {jsonl_path.name}"}

    defect_tracker = ByteTracker(
        track_high_thresh=0.45,
        track_low_thresh=0.15,
        new_track_thresh=0.45,
        match_thresh_high=0.20,
        match_thresh_low=0.10,
        track_buffer=12,
    )

    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r.get("frame_index", 0))

    # Bước 1: Chạy ByteTrack trên tất cả khung hình để theo dõi từng vết lỗi xuyên khung
    tracked_frames = []
    for r in rows:
        fidx = r["frame_index"]
        raw_damages = []
        for c in r.get("containers", []):
            for d in c.get("damages", []):
                raw_damages.append(d)
        tracked_damages = defect_tracker.update(raw_damages, fidx)
        tracked_frames.append({
            "frame_index": fidx,
            "containers": r.get("containers", []),
            "tracked_damages": tracked_damages,
        })

    # Bước 2: Gom thành các lượt xe đi qua cổng (mỗi lượt xe = 1 hồ sơ duy nhất)
    passes: List[Dict[str, Any]] = []
    current_pass: Dict[str, Any] = {}

    def finalize_pass(p: Dict[str, Any], pass_num: int) -> Dict[str, Any]:
        # Ghép mã OCR nếu có mã rơi vào khoảng [first_frame - 12, last_frame + 12]
        matched_codes = []
        for oc in ocr_list:
            of = oc.get("frame_index")
            if of is not None and (p["first_frame"] - 12) <= of <= (p["last_frame"] + 12):
                matched_codes.append(oc)

        return {
            "session_id": f"TRK-{prefix}{pass_num:02d}",
            "camera_id": cam_id,
            "face": face,
            "source_video": source_video,
            "first_frame": p["first_frame"],
            "last_frame": p["last_frame"],
            "active_frames": p["active_frames"],
            "unique_defect_track_ids": sorted(p["track_ids"]),
            "peak_severity": p["peak_severity"],
            "max_damage_ratio_pct": round(p["max_ratio"], 3),
            "max_weighted_score_pct": round(p["max_weighted"], 3),
            "damage_types": sorted(p["damage_types"]),
            "zones": sorted(p["zones"]),
            "matched_ocr_codes": matched_codes,
        }

    for tf in tracked_frames:
        fidx = tf["frame_index"]
        containers = tf["containers"]
        if not containers:
            continue

        # Nếu khoảng trống lớn hơn pass_gap_frames -> chốt lượt xe cũ, mở lượt xe mới
        if current_pass and (fidx - current_pass["last_frame"]) > pass_gap_frames:
            passes.append(finalize_pass(current_pass, len(passes) + 1))
            current_pass = {}

        if not current_pass:
            current_pass = {
                "first_frame": fidx,
                "last_frame": fidx,
                "active_frames": 0,
                "track_ids": set(),
                "peak_severity": "LOW",
                "max_ratio": 0.0,
                "max_weighted": 0.0,
                "damage_types": set(),
                "zones": set(),
            }

        current_pass["last_frame"] = fidx
        current_pass["active_frames"] += 1
        for td in tf["tracked_damages"]:
            current_pass["track_ids"].add(td["track_id"])

        for c in containers:
            sev = c.get("severity", "LOW")
            if SEVERITY_RANK.get(sev, 0) > SEVERITY_RANK.get(current_pass["peak_severity"], 0):
                current_pass["peak_severity"] = sev
            current_pass["max_ratio"] = max(current_pass["max_ratio"], float(c.get("total_damage_ratio_pct", 0.0)))
            current_pass["max_weighted"] = max(current_pass["max_weighted"], float(c.get("weighted_damage_score_pct", 0.0)))
            for d in c.get("damages", []):
                if d.get("type"):
                    current_pass["damage_types"].add(d["type"])
                if d.get("zone"):
                    current_pass["zones"].add(d["zone"])

    if current_pass:
        passes.append(finalize_pass(current_pass, len(passes) + 1))

    all_defect_tracks = defect_tracker.all_tracks()
    return {
        "camera_id": cam_id,
        "source_video": source_video,
        "face": face,
        "total_frames_scanned": len(rows),
        "raw_frames_with_defects": sum(1 for r in rows if r.get("containers")),
        "unique_defect_tracks_bytetrack": len(all_defect_tracks),
        "deduplicated_vehicle_passes": len(passes),
        "passes": passes,
    }


def main() -> None:
    ocr_map = load_ocr_map()
    summary = {
        "tracker": "ByteTrack (2-stage High/Low IoU + Constant-Velocity Prediction)",
        "cameras": [],
        "totals": {
            "raw_frames_with_defects": 0,
            "unique_defect_tracks_bytetrack": 0,
            "deduplicated_vehicle_passes": 0,
        },
    }

    print("=== PORTGUARD AI - BYTETRACK MULTI-OBJECT TRACKING ===")
    for cam_id, video_name, face, prefix in CAMERAS:
        res = track_camera_stream(cam_id, video_name, face, prefix, ocr_map.get(video_name, []))
        summary["cameras"].append(res)
        summary["totals"]["raw_frames_with_defects"] += res.get("raw_frames_with_defects", 0)
        summary["totals"]["unique_defect_tracks_bytetrack"] += res.get("unique_defect_tracks_bytetrack", 0)
        summary["totals"]["deduplicated_vehicle_passes"] += res.get("deduplicated_vehicle_passes", 0)

        print(
            f"[{cam_id:9s}] {res['raw_frames_with_defects']:3d} khung có lỗi -> "
            f"{res['unique_defect_tracks_bytetrack']:2d} vết lỗi (ByteTrack IDs) -> "
            f"{res['deduplicated_vehicle_passes']} lượt xe duy nhất"
        )
        for p in res.get("passes", []):
            ocr_str = ", ".join(c["container_code"] for c in p["matched_ocr_codes"]) or "Chưa có OCR"
            print(
                f"    • {p['session_id']} | frames {p['first_frame']:3d}-{p['last_frame']:3d} "
                f"({p['active_frames']:2d} khung) | {p['peak_severity']:8s} | "
                f"R_max={p['max_damage_ratio_pct']:5.2f}% | {','.join(p['damage_types'])} | OCR: {ocr_str}"
            )

    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu báo cáo ByteTrack tại: {OUT_JSON}")


if __name__ == "__main__":
    main()
