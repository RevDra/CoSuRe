"""
PortGuard AI - Bước 7: Cơ chế kích hoạt theo vùng quan tâm (ROI Trigger).
Chỉ kích hoạt mô hình AI ONNX khi phát hiện có vật thể/chuyển động đi vào vùng ROI,
giúp giảm tải CPU/GPU đáng kể khi làn xe đang trống.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


class ROITrigger:
    """
    Phát hiện có container đi vào vùng ROI bằng kết hợp:
    - Khác biệt khung hình (motion) hoặc khác biệt so với khung nền trống (presence).
    - Cơ chế cooldown (giữ AI bật thêm vài frame sau lần kích hoạt cuối để không bị đứt quãng).
    """

    def __init__(
        self,
        roi_norm: Tuple[float, float, float, float],
        motion_threshold_pct: float = 0.8,
        pixel_diff_thresh: int = 20,
        cooldown_frames: int = 12,
        heartbeat_every_n: int = 15,
    ):
        self.roi_norm = roi_norm
        self.motion_threshold_pct = motion_threshold_pct
        self.pixel_diff_thresh = pixel_diff_thresh
        self.cooldown_frames = cooldown_frames
        self.heartbeat_every_n = heartbeat_every_n

        self._prev_gray: Optional[np.ndarray] = None
        self._cooldown_left: int = 0
        self._frame_count: int = 0
        self.triggered_count: int = 0
        self.skipped_count: int = 0

    def get_roi_box(self, frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = self.roi_norm
        return int(w * x1), int(h * y1), int(w * x2), int(h * y2)

    def should_run_ai(self, frame_bgr: np.ndarray) -> Tuple[bool, float]:
        """Trả về (có chạy AI không, tỷ lệ % pixel thay đổi trong vùng ROI)."""
        self._frame_count += 1
        x1, y1, x2, y2 = self.get_roi_box(frame_bgr.shape)
        roi = frame_bgr[y1:y2, x1:x2]
        # Thu nhỏ ROI về 160x90 để tính cực nhanh (< 0.3 ms)
        small = cv2.resize(roi, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = gray
            self._cooldown_left = self.cooldown_frames
            self.triggered_count += 1
            return True, 100.0

        diff = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray
        changed_pct = (np.count_nonzero(diff > self.pixel_diff_thresh) / float(diff.size)) * 100.0

        if changed_pct >= self.motion_threshold_pct:
            self._cooldown_left = self.cooldown_frames
            self.triggered_count += 1
            return True, changed_pct

        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            self.triggered_count += 1
            return True, changed_pct

        # Heartbeat định kỳ để bắt được trường hợp xe dừng yên giữa cổng
        if self._frame_count % self.heartbeat_every_n == 0:
            self.triggered_count += 1
            return True, changed_pct

        self.skipped_count += 1
        return False, changed_pct
