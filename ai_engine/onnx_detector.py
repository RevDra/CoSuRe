"""
PortGuard AI - Bước 6: ONNX Runtime Inference Engine cho YOLO26n-seg.
Chạy thuần bằng onnxruntime + numpy + OpenCV (không cần PyTorch/CUDA khi triển khai).
"""

import time
from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np
import onnxruntime as ort

from .config import CLASS_NAMES


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) theo pixel ảnh gốc
    mask: np.ndarray                 # binary mask (H_box, W_box) trong vùng bbox
    mask_area_px: int                # diện tích thực (số pixel mask)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _letterbox(
    img: np.ndarray, new_shape: int = 640, color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


class YoloSegONNX:
    """Bộ suy luận YOLO26n-seg tối ưu bằng ONNX Runtime."""

    def __init__(
        self,
        onnx_path: str,
        imgsz: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        intra_threads: int = 2,
    ):
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.num_classes = len(CLASS_NAMES)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = intra_threads
        sess_opts.inter_op_num_threads = 1

        # Ưu tiên GPU nếu máy triển khai có TensorRT/CUDA/DirectML, tự fallback về CPU
        avail = ort.get_available_providers()
        preferred = [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
        providers = [p for p in preferred if p in avail]
        self.session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        """Trả về (danh sách Detection, thời gian suy luận tính bằng ms)."""
        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]

        # 1. Tiền xử lý letterbox -> RGB -> NCHW float32 [0, 1]
        img_lb, ratio, (pad_x, pad_y) = _letterbox(frame_bgr, self.imgsz)
        blob = img_lb[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(blob[None, ...])

        # 2. Chạy ONNX Runtime
        out0, out1 = self.session.run(None, {self.input_name: blob})
        # out0: (1, 4 + nc + 32, 8400) -> (8400, 4 + nc + 32)
        preds = out0[0].T
        protos = out1[0]  # (32, 160, 160)

        # 3. Lọc theo ngưỡng confidence
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4 : 4 + self.num_classes]
        mask_coeffs = preds[:, 4 + self.num_classes :]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]
        keep = confidences >= self.conf_threshold

        if not np.any(keep):
            return [], (time.perf_counter() - t0) * 1000.0

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]
        mask_coeffs = mask_coeffs[keep]

        # 4. Chuyển cx, cy, w, h -> x1, y1, x2, y2 (hệ tọa độ 640x640) và chạy NMS theo từng class
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0

        # Offset class để NMS tách biệt giữa container và vết lỗi nằm bên trong container!
        max_wh = 4096.0
        offsets = class_ids.astype(np.float32) * max_wh
        nms_boxes = np.stack([x1 + offsets, y1 + offsets, boxes_xywh[:, 2], boxes_xywh[:, 3]], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), self.conf_threshold, self.iou_threshold)

        if len(indices) == 0:
            return [], (time.perf_counter() - t0) * 1000.0

        indices = np.array(indices).flatten()

        # 5. Giải mã mask phân vùng (coeffs @ protos -> sigmoid -> crop theo bbox ảnh gốc)
        proto_c, proto_h, proto_w = protos.shape
        protos_flat = protos.reshape(proto_c, -1)  # (32, 25600)
        scale_proto = proto_w / float(self.imgsz)

        detections: List[Detection] = []
        for idx in indices:
            cid = int(class_ids[idx])
            conf = float(confidences[idx])

            # Quy đổi bbox về tọa độ ảnh gốc
            bx1 = int(np.clip((x1[idx] - pad_x) / ratio, 0, orig_w - 1))
            by1 = int(np.clip((y1[idx] - pad_y) / ratio, 0, orig_h - 1))
            bx2 = int(np.clip((x2[idx] - pad_x) / ratio, bx1 + 1, orig_w))
            by2 = int(np.clip((y2[idx] - pad_y) / ratio, by1 + 1, orig_h))

            # Tính mask 160x160 và chỉ crop đúng vùng bbox trong hệ tọa độ proto (rất nhanh!)
            px1 = max(0, int(np.floor(x1[idx] * scale_proto)))
            py1 = max(0, int(np.floor(y1[idx] * scale_proto)))
            px2 = min(proto_w, max(px1 + 1, int(np.ceil(x2[idx] * scale_proto))))
            py2 = min(proto_h, max(py1 + 1, int(np.ceil(y2[idx] * scale_proto))))

            raw_mask = _sigmoid(mask_coeffs[idx] @ protos_flat).reshape(proto_h, proto_w)
            crop_proto = raw_mask[py1:py2, px1:px2]
            box_w, box_h = bx2 - bx1, by2 - by1
            mask_resized = cv2.resize(crop_proto, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
            mask_bin = (mask_resized >= 0.5).astype(np.uint8)
            area_px = int(mask_bin.sum())

            detections.append(
                Detection(
                    class_id=cid,
                    class_name=CLASS_NAMES.get(cid, f"class_{cid}"),
                    confidence=round(conf, 4),
                    bbox=(bx1, by1, bx2, by2),
                    mask=mask_bin,
                    mask_area_px=area_px,
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return detections, latency_ms
