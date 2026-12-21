"""
PortGuard AI - Bước 3, 4 & 5:
- Bước 3: Phân loại chủng loại container (20ft/40ft/45ft, khô/lạnh/bồn) & biển báo IMO.
- Bước 4: Tính tỷ lệ hư hại R = S_vùng_lỗi / S_bề_mặt_container * 100% + trọng số -> 3 mức.
- Bước 5: Định vị lỗi theo mặt (left/right/top/rear) và phân khu (front/middle/rear).
"""

from typing import Any, Dict, List, Tuple
import numpy as np

from .config import (
    CAMERA_FACES,
    CONTAINER_CLASS_IDS,
    CONTAINER_META,
    DAMAGE_CLASS_IDS,
    DAMAGE_WEIGHTS,
    IMO_CLASS_IDS,
    IMO_DESCRIPTIONS,
    SEVERITY_THRESHOLDS,
)
from .onnx_detector import Detection


def _box_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def _overlap_ratio_of_small_in_large(
    small: Tuple[int, int, int, int], large: Tuple[int, int, int, int]
) -> float:
    ix1, iy1 = max(small[0], large[0]), max(small[1], large[1])
    ix2, iy2 = min(small[2], large[2]), min(small[3], large[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    small_area = max(1, (small[2] - small[0]) * (small[3] - small[1]))
    return inter / small_area


def _determine_zone(
    damage_bbox: Tuple[int, int, int, int],
    container_bbox: Tuple[int, int, int, int],
    camera_id: str,
) -> str:
    """Bước 5: Chia bề mặt container thành 3 phân khu: front (đầu), middle (giữa), rear (đuôi)."""
    cam_cfg = CAMERA_FACES.get(camera_id, {"zone_axis": "x", "reverse_axis": False})
    cx, cy = _box_center(damage_bbox)
    x1, y1, x2, y2 = container_bbox

    if cam_cfg["zone_axis"] == "y":
        pos = (cy - y1) / max(1.0, (y2 - y1))
    else:
        pos = (cx - x1) / max(1.0, (x2 - x1))

    if cam_cfg["reverse_axis"]:
        pos = 1.0 - pos

    if pos < 1.0 / 3.0:
        return "front"   # Phần đầu
    elif pos < 2.0 / 3.0:
        return "middle"  # Phần giữa
    return "rear"        # Phần đuôi


def _classify_severity(weighted_ratio_pct: float, max_hole_ratio_pct: float) -> str:
    """Bước 4: Phân cấp 3 mức độ nghiêm trọng: LOW (Nhẹ), MEDIUM (Trung bình), CRITICAL (Nghiêm trọng)."""
    if (
        max_hole_ratio_pct >= SEVERITY_THRESHOLDS["hole_critical_pct"]
        or weighted_ratio_pct >= SEVERITY_THRESHOLDS["critical_weighted_pct"]
    ):
        return "CRITICAL"
    if weighted_ratio_pct >= SEVERITY_THRESHOLDS["medium_weighted_pct"]:
        return "MEDIUM"
    return "LOW"


def analyze_frame_detections(
    detections: List[Detection],
    camera_id: str,
    frame_index: int,
    timestamp_iso: str,
    latency_ms: float,
    fallback_roi_box: Tuple[int, int, int, int] = None,
) -> Dict[str, Any]:
    """
    Tổng hợp toàn bộ phân tích Phần B cho 1 khung hình -> trả về dict chuẩn JSON bàn giao cho Đạt.
    Hỗ trợ cả:
    - Chế độ 1 tầng (có khung container riêng).
    - Chế độ Two-Stage Public (chỉ phát hiện vết lỗi dent/hole/rust -> tự dùng vùng ROI làm bề mặt tham chiếu).
    """
    face = CAMERA_FACES.get(camera_id, {"face": "unknown"})["face"]

    containers = [d for d in detections if d.class_id in CONTAINER_CLASS_IDS]
    damages = [d for d in detections if d.class_id in DAMAGE_CLASS_IDS]
    imos = [d for d in detections if d.class_id in IMO_CLASS_IDS]

    # Sắp xếp container từ lớn nhất (gần camera nhất) đến nhỏ nhất
    containers.sort(key=lambda c: c.mask_area_px, reverse=True)

    container_records: List[Dict[str, Any]] = []

    # Chế độ Two-Stage Public: có vết lỗi nhưng model Public không có lớp khung container riêng
    if not containers and damages and fallback_roi_box is not None:
        rx1, ry1, rx2, ry2 = fallback_roi_box
        # Ước lượng diện tích bề mặt container chiếm ~50% khung ROI camera
        s_container = max(1, int((rx2 - rx1) * (ry2 - ry1) * 0.5))
        c_damages: List[Dict[str, Any]] = []
        total_damage_ratio_pct = 0.0
        weighted_score_pct = 0.0
        max_hole_ratio_pct = 0.0

        for d in damages:
            if _overlap_ratio_of_small_in_large(d.bbox, fallback_roi_box) < 0.3:
                continue
            s_damage = max(1, d.mask_area_px)
            ratio_pct = (s_damage / float(s_container)) * 100.0
            weight = DAMAGE_WEIGHTS.get(d.class_name, 1.0)
            weighted_pct = ratio_pct * weight
            zone = _determine_zone(d.bbox, fallback_roi_box, camera_id)

            total_damage_ratio_pct += ratio_pct
            weighted_score_pct += weighted_pct
            if d.class_name == "hole":
                max_hole_ratio_pct = max(max_hole_ratio_pct, ratio_pct)

            c_damages.append(
                {
                    "type": d.class_name,
                    "confidence": d.confidence,
                    "bbox": list(d.bbox),
                    "area_px": s_damage,
                    "damage_ratio_pct": round(ratio_pct, 3),
                    "weight": weight,
                    "weighted_score_pct": round(weighted_pct, 3),
                    "face": face,
                    "zone": zone,
                }
            )

        if c_damages:
            severity = _classify_severity(weighted_score_pct, max_hole_ratio_pct)
            container_records.append(
                {
                    "container_local_idx": 0,
                    "class_name": "container_from_ocr",
                    "category": "from_ocr",
                    "size": "from_ocr",
                    "confidence": round(max(d["confidence"] for d in c_damages), 4),
                    "bbox": list(fallback_roi_box),
                    "surface_area_px": s_container,
                    "face": face,
                    "total_damage_ratio_pct": round(total_damage_ratio_pct, 3),
                    "weighted_damage_score_pct": round(weighted_score_pct, 3),
                    "severity": severity,
                    "damages": c_damages,
                }
            )

        return {
            "camera_id": camera_id,
            "face": face,
            "frame_index": frame_index,
            "timestamp": timestamp_iso,
            "inference_ms": round(latency_ms, 2),
            "container_count": len(container_records),
            "containers": container_records,
        }
    for idx, c in enumerate(containers):
        meta = CONTAINER_META[c.class_id]
        # Diện tích bề mặt container (ưu tiên diện tích mask, fallback bbox nếu mask quá nhỏ)
        bbox_area = max(1, (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]))
        s_container = max(c.mask_area_px, int(bbox_area * 0.5))

        # Gán các vết lỗi nằm bên trong container này (>= 40% diện tích vết lỗi nằm trong khung container)
        c_damages: List[Dict[str, Any]] = []
        total_damage_ratio_pct = 0.0
        weighted_score_pct = 0.0
        max_hole_ratio_pct = 0.0

        for d in damages:
            if _overlap_ratio_of_small_in_large(d.bbox, c.bbox) < 0.4:
                continue
            s_damage = max(1, d.mask_area_px)
            ratio_pct = (s_damage / float(s_container)) * 100.0
            weight = DAMAGE_WEIGHTS.get(d.class_name, 1.0)
            weighted_pct = ratio_pct * weight
            zone = _determine_zone(d.bbox, c.bbox, camera_id)

            total_damage_ratio_pct += ratio_pct
            weighted_score_pct += weighted_pct
            if d.class_name == "hole":
                max_hole_ratio_pct = max(max_hole_ratio_pct, ratio_pct)

            c_damages.append(
                {
                    "type": d.class_name,
                    "confidence": d.confidence,
                    "bbox": list(d.bbox),
                    "area_px": s_damage,
                    "damage_ratio_pct": round(ratio_pct, 3),
                    "weight": weight,
                    "weighted_score_pct": round(weighted_pct, 3),
                    "face": face,
                    "zone": zone,
                }
            )

        # Gán các biển báo nguy hiểm IMO thuộc container này
        c_imos: List[Dict[str, Any]] = []
        for imo in imos:
            if _overlap_ratio_of_small_in_large(imo.bbox, c.bbox) >= 0.4:
                c_imos.append(
                    {
                        "class_name": imo.class_name,
                        "description": IMO_DESCRIPTIONS.get(imo.class_id, imo.class_name),
                        "confidence": imo.confidence,
                        "bbox": list(imo.bbox),
                    }
                )

        severity = _classify_severity(weighted_score_pct, max_hole_ratio_pct)

        container_records.append(
            {
                "container_local_idx": idx,
                "class_name": c.class_name,
                "category": meta["category"],
                "size": meta["size"],
                "confidence": c.confidence,
                "bbox": list(c.bbox),
                "surface_area_px": s_container,
                "face": face,
                "total_damage_ratio_pct": round(total_damage_ratio_pct, 3),
                "weighted_damage_score_pct": round(weighted_score_pct, 3),
                "severity": severity,
                "has_hazmat": len(c_imos) > 0,
                "imo_signs": c_imos,
                "damages": c_damages,
            }
        )

    return {
        "camera_id": camera_id,
        "face": face,
        "frame_index": frame_index,
        "timestamp": timestamp_iso,
        "inference_ms": round(latency_ms, 2),
        "container_count": len(container_records),
        "containers": container_records,
    }
