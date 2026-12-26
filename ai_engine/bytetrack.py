"""
PortGuard AI - ByteTrack Multi-Object Tracker (Thuần NumPy, 0 phụ thuộc nặng).
Triển khai đúng cơ chế 2 tầng đặc trưng của ByteTrack (Zhang et al., ECCV 2022):
  1. Dự đoán vị trí khung tiếp theo bằng bộ lọc vận tốc tuyến tính (Constant-Velocity Kalman-like).
  2. Tầng ghép 1 (High-Confidence Association): Ghép các khung độ tin cậy cao (>= track_high_thresh)
     với các track đang hoạt động theo ma trận IoU.
  3. Tầng ghép 2 (Low-Confidence Association): Dùng các khung độ tin cậy thấp (>= track_low_thresh)
     để cứu các track tạm bị mờ/che khuất, tránh đứt quãng ID giữa chừng.
  4. Quản lý vòng đời track (active / lost / closed) qua ngưỡng track_buffer -> gom mỗi lượt
     container đi qua cổng thành đúng 1 hồ sơ duy nhất (1 track_id = 1 lượt xe).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU kích thước (N, M) giữa 2 tập bbox [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / np.maximum(1e-6, area_a + area_b - inter)


def _linear_assignment(iou_mat: np.ndarray, iou_thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Ghép cặp tối ưu 1-1 trên ma trận IoU:
    - Ưu tiên dùng thuật toán Hungary (scipy.optimize.linear_sum_assignment) nếu có.
    - Fallback sang tham lam (greedy) theo IoU giảm dần nếu không có scipy.
    """
    n_rows, n_cols = iou_mat.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    matches: List[Tuple[int, int]] = []
    matched_r, matched_c = set(), set()

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_thresh:
                matches.append((int(r), int(c)))
                matched_r.add(int(r))
                matched_c.add(int(c))
    except Exception:
        flat_indices = np.argsort(-iou_mat.ravel())
        for idx in flat_indices:
            r = int(idx // n_cols)
            c = int(idx % n_cols)
            if iou_mat[r, c] < iou_thresh:
                break
            if r not in matched_r and c not in matched_c:
                matches.append((r, c))
                matched_r.add(r)
                matched_c.add(c)

    unmatched_r = [r for r in range(n_rows) if r not in matched_r]
    unmatched_c = [c for c in range(n_cols) if c not in matched_c]
    return matches, unmatched_r, unmatched_c


@dataclass
class STrack:
    """Một đối tượng đang được theo dõi bởi ByteTrack."""

    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float
    class_name: str
    first_frame: int
    last_frame: int
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    hits: int = 1
    lost_frames: int = 0
    history_frames: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.history_frames:
            self.history_frames = [self.first_frame]

    def predict(self) -> np.ndarray:
        """Dự đoán vị trí bbox ở khung kế tiếp dựa trên vận tốc ước lượng."""
        vx, vy = self.velocity
        pred = self.bbox.copy()
        pred[0] += vx
        pred[2] += vx
        pred[1] += vy
        pred[3] += vy
        return pred

    def update(self, new_bbox: np.ndarray, new_score: float, frame_index: int, class_name: str) -> None:
        """Cập nhật trạng thái track bằng EMA smoothing cho vận tốc."""
        old_cx = (self.bbox[0] + self.bbox[2]) * 0.5
        old_cy = (self.bbox[1] + self.bbox[3]) * 0.5
        new_cx = (new_bbox[0] + new_bbox[2]) * 0.5
        new_cy = (new_bbox[1] + new_bbox[3]) * 0.5
        dt = max(1, frame_index - self.last_frame)

        inst_v = np.array([(new_cx - old_cx) / dt, (new_cy - old_cy) / dt], dtype=np.float32)
        self.velocity = 0.6 * self.velocity + 0.4 * inst_v
        self.bbox = new_bbox.astype(np.float32)
        self.score = float(new_score)
        self.class_name = class_name
        self.last_frame = frame_index
        self.hits += 1
        self.lost_frames = 0
        self.history_frames.append(frame_index)


class ByteTracker:
    """
    ByteTrack 2-stage tracker cho PortGuard AI.
    Mỗi luồng camera khởi tạo 1 instance riêng để gán track_id xuyên suốt các khung hình.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.15,
        new_track_thresh: float = 0.45,
        match_thresh_high: float = 0.25,
        match_thresh_low: float = 0.15,
        track_buffer: int = 15,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh_high = match_thresh_high
        self.match_thresh_low = match_thresh_low
        self.track_buffer = track_buffer

        self._next_id: int = 1
        self.active_tracks: List[STrack] = []
        self.lost_tracks: List[STrack] = []
        self.closed_tracks: List[STrack] = []

    def update(self, detections: List[Dict[str, Any]], frame_index: int) -> List[Dict[str, Any]]:
        """
        Cập nhật tracker tại khung hình `frame_index`.
        Mỗi phần tử trong `detections` cần có: {"bbox": [x1,y1,x2,y2], "confidence": float, "type": str}.
        Trả về danh sách các detection đã được gắn thêm `track_id`.
        """
        high_dets = [d for d in detections if float(d.get("confidence", 0.0)) >= self.track_high_thresh]
        low_dets = [
            d for d in detections
            if self.track_low_thresh <= float(d.get("confidence", 0.0)) < self.track_high_thresh
        ]

        pool_tracks = self.active_tracks + self.lost_tracks
        pred_boxes = (
            np.array([t.predict() for t in pool_tracks], dtype=np.float32)
            if pool_tracks else np.zeros((0, 4), dtype=np.float32)
        )

        # --- TẦNG 1: Ghép các detection độ tin cậy cao ---
        high_boxes = (
            np.array([d["bbox"] for d in high_dets], dtype=np.float32)
            if high_dets else np.zeros((0, 4), dtype=np.float32)
        )
        iou_high = _iou_matrix(pred_boxes, high_boxes)
        matches_1, unmatched_t1, unmatched_d1 = _linear_assignment(iou_high, self.match_thresh_high)

        outputs: List[Dict[str, Any]] = []
        new_active: List[STrack] = []

        for t_idx, d_idx in matches_1:
            trk = pool_tracks[t_idx]
            det = high_dets[d_idx]
            trk.update(np.array(det["bbox"], dtype=np.float32), det["confidence"], frame_index, det.get("type", "damage"))
            new_active.append(trk)
            outputs.append({**det, "track_id": trk.track_id})

        # --- TẦNG 2 (ĐẶC TRƯNG BYTETRACK): Cứu các track chưa khớp bằng detection độ tin cậy thấp ---
        rem_tracks = [pool_tracks[i] for i in unmatched_t1 if pool_tracks[i].lost_frames <= self.track_buffer]
        rem_pred = (
            np.array([t.predict() for t in rem_tracks], dtype=np.float32)
            if rem_tracks else np.zeros((0, 4), dtype=np.float32)
        )
        low_boxes = (
            np.array([d["bbox"] for d in low_dets], dtype=np.float32)
            if low_dets else np.zeros((0, 4), dtype=np.float32)
        )
        iou_low = _iou_matrix(rem_pred, low_boxes)
        matches_2, unmatched_t2, _ = _linear_assignment(iou_low, self.match_thresh_low)

        for t_idx, d_idx in matches_2:
            trk = rem_tracks[t_idx]
            det = low_dets[d_idx]
            trk.update(np.array(det["bbox"], dtype=np.float32), det["confidence"], frame_index, det.get("type", "damage"))
            new_active.append(trk)
            outputs.append({**det, "track_id": trk.track_id})

        # Cập nhật các track bị mất dấu
        new_lost: List[STrack] = []
        for t_idx in unmatched_t2:
            trk = rem_tracks[t_idx]
            trk.lost_frames += 1
            if trk.lost_frames > self.track_buffer:
                self.closed_tracks.append(trk)
            else:
                new_lost.append(trk)

        # Khởi tạo track mới cho các detection độ tin cậy cao chưa được ghép
        for d_idx in unmatched_d1:
            det = high_dets[d_idx]
            if float(det.get("confidence", 0.0)) >= self.new_track_thresh:
                trk = STrack(
                    track_id=self._next_id,
                    bbox=np.array(det["bbox"], dtype=np.float32),
                    score=float(det["confidence"]),
                    class_name=det.get("type", "damage"),
                    first_frame=frame_index,
                    last_frame=frame_index,
                )
                self._next_id += 1
                new_active.append(trk)
                outputs.append({**det, "track_id": trk.track_id})

        self.active_tracks = new_active
        self.lost_tracks = new_lost
        return outputs

    def all_tracks(self) -> List[STrack]:
        """Trả về toàn bộ track (đã kết thúc + đang hoạt động + tạm mất dấu)."""
        return sorted(
            self.closed_tracks + self.active_tracks + self.lost_tracks,
            key=lambda t: t.track_id,
        )
