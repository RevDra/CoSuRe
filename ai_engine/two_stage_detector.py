"""
PortGuard AI - Kiến trúc Two-Stage ONNX Runtime (100% Public Dataset 70/20/10):
- Tầng 1 (stage1_seg.onnx - YOLO26n-seg): Phát hiện & khoanh vùng đa giác 1 lớp 'damage'.
- Tầng 2 (stage2_cls.onnx - YOLO26n-cls): Cắt ảnh cận cảnh (+15% ngữ cảnh) từng vết lỗi
  và phân loại chính xác sang 3 lớp: dent (id=9), hole (id=10), rust (id=11).
"""

import time
from typing import List, Tuple
import cv2
import numpy as np
import onnxruntime as ort

from .onnx_detector import Detection, _letterbox, _sigmoid

# Ánh xạ 3 lớp của Tầng 2 sang đúng class_id chuẩn trong ai_engine/config.py
STAGE2_CLASS_MAP = {
    0: (9, "dent"),
    1: (10, "hole"),
    2: (11, "rust"),
}


class TwoStageDefectDetector:
    """Bộ suy luận 2 tầng thuần ONNX Runtime (Segmenter -> Classifier)."""

    def __init__(
        self,
        stage1_onnx_path: str,
        stage2_onnx_path: str,
        stage1_imgsz: int = 640,
        stage2_imgsz: int = 224,
        conf_threshold: float = 0.22,
        iou_threshold: float = 0.45,
        pad_ratio: float = 0.15,
        intra_threads: int = 2,
    ):
        self.stage1_imgsz = stage1_imgsz
        self.stage2_imgsz = stage2_imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.pad_ratio = pad_ratio

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = intra_threads
        sess_opts.inter_op_num_threads = 1

        avail = ort.get_available_providers()
        preferred = [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
        providers = [p for p in preferred if p in avail]

        self.seg_session = ort.InferenceSession(stage1_onnx_path, sess_options=sess_opts, providers=providers)
        self.cls_session = ort.InferenceSession(stage2_onnx_path, sess_options=sess_opts, providers=providers)

        self.active_provider = self.seg_session.get_providers()[0]
        self.seg_input_name = self.seg_session.get_inputs()[0].name
        self.cls_input_name = self.cls_session.get_inputs()[0].name

    def _classify_crop(self, frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[int, str, float]:
        """Tầng 2: Cắt cận cảnh vùng lỗi (+15% viền) -> center-crop 224x224 -> phân loại dent/hole/rust."""
        orig_h, orig_w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        px, py = bw * self.pad_ratio, bh * self.pad_ratio

        cx1 = max(0, int(round(x1 - px)))
        cy1 = max(0, int(round(y1 - py)))
        cx2 = min(orig_w, int(round(x2 + px)))
        cy2 = min(orig_h, int(round(y2 + py)))

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return 9, "dent", 0.5

        ch, cw = crop.shape[:2]
        m = min(ch, cw)
        y0, x0 = (ch - m) // 2, (cw - m) // 2
        sq = cv2.resize(crop[y0 : y0 + m, x0 : x0 + m], (self.stage2_imgsz, self.stage2_imgsz), interpolation=cv2.INTER_LINEAR)
        blob = sq[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(blob[None, ...])

        probs = self.cls_session.run(None, {self.cls_input_name: blob})[0][0]
        pred_idx = int(np.argmax(probs))
        cls_conf = float(probs[pred_idx])
        cid, cname = STAGE2_CLASS_MAP[pred_idx]
        return cid, cname, cls_conf

    def predict(self, frame_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        """Chạy Tầng 1 (khoanh vùng damage) -> Tầng 2 (phân loại dent/hole/rust)."""
        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]

        # --- TẦNG 1: YOLO26n-seg (1 lớp damage) ---
        img_lb, ratio, (pad_x, pad_y) = _letterbox(frame_bgr, self.stage1_imgsz)
        blob = img_lb[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(blob[None, ...])

        out0, out1 = self.seg_session.run(None, {self.seg_input_name: blob})
        # out0: (1, 4 + 1 + 32, 8400) -> (8400, 37)
        preds = out0[0].T
        protos = out1[0]  # (32, 160, 160)

        boxes_xywh = preds[:, :4]
        confidences = preds[:, 4]
        mask_coeffs = preds[:, 5:]

        keep = confidences >= self.conf_threshold
        if not np.any(keep):
            return [], (time.perf_counter() - t0) * 1000.0

        boxes_xywh = boxes_xywh[keep]
        confidences = confidences[keep]
        mask_coeffs = mask_coeffs[keep]

        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0

        nms_boxes = np.stack([x1, y1, boxes_xywh[:, 2], boxes_xywh[:, 3]], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), self.conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return [], (time.perf_counter() - t0) * 1000.0

        indices = np.array(indices).flatten()
        proto_c, proto_h, proto_w = protos.shape
        protos_flat = protos.reshape(proto_c, -1)
        scale_proto = proto_w / float(self.stage1_imgsz)

        detections: List[Detection] = []
        for idx in indices:
            seg_conf = float(confidences[idx])

            bx1 = int(np.clip((x1[idx] - pad_x) / ratio, 0, orig_w - 1))
            by1 = int(np.clip((y1[idx] - pad_y) / ratio, 0, orig_h - 1))
            bx2 = int(np.clip((x2[idx] - pad_x) / ratio, bx1 + 1, orig_w))
            by2 = int(np.clip((y2[idx] - pad_y) / ratio, by1 + 1, orig_h))

            # Giải mã mặt nạ đa giác Tầng 1
            px1 = max(0, int(np.floor(x1[idx] * scale_proto)))
            py1 = max(0, int(np.floor(y1[idx] * scale_proto)))
            px2 = min(proto_w, max(px1 + 1, int(np.ceil(x2[idx] * scale_proto))))
            py2 = min(proto_h, max(py1 + 1, int(np.ceil(y2[idx] * scale_proto))))

            raw_mask = _sigmoid(mask_coeffs[idx] @ protos_flat).reshape(proto_h, proto_w)
            crop_proto = raw_mask[py1:py2, px1:px2]
            box_w, box_h = bx2 - bx1, by2 - by1
            mask_resized = cv2.resize(crop_proto, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
            mask_bin = (mask_resized >= 0.5).astype(np.uint8)
            area_px = max(1, int(mask_bin.sum()))

            # --- TẦNG 2: YOLO26n-cls (Phân loại dent / hole / rust) ---
            cid, cname, cls_conf = self._classify_crop(frame_bgr, (bx1, by1, bx2, by2))
            combined_conf = round(float(np.sqrt(max(0.0, seg_conf * cls_conf))), 4)

            detections.append(
                Detection(
                    class_id=cid,
                    class_name=cname,
                    confidence=combined_conf,
                    bbox=(bx1, by1, bx2, by2),
                    mask=mask_bin,
                    mask_area_px=area_px,
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return detections, latency_ms
