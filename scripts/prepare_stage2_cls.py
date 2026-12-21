"""
PortGuard AI - Two-Stage Pipeline | Tầng 2 (Classifier: dent / hole / rust)
Cắt ảnh cận cảnh (crop + 15% viền ngữ cảnh) của từng vết lỗi từ bộ v10_yolo_dataset
(giữ nguyên ranh giới chia 70/20/10 theo ảnh gốc để chống rò rỉ dữ liệu 100%).
Xuất chuẩn thư mục phân loại Ultralytics YOLO Classification (train/val/test -> dent/hole/rust).
"""

import glob
import os
import shutil
import zipfile
from collections import Counter
import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "v10_yolo_dataset")
OUT_DIR = os.path.join(BASE_DIR, "stage2_cls_dataset")
OUT_ZIP = os.path.join(BASE_DIR, "portguard_stage2_cls_70_20_10.zip")

NAMES = {0: "dent", 1: "hole", 2: "rust"}
PAD_RATIO = 0.15       # Lấy thêm 15% viền xung quanh để model thấy cả bối cảnh sóng tôn
MIN_CROP_PX = 16       # Bỏ các crop quá nhỏ (< 16px) không thể nhìn rõ đặc trưng


def main():
    assert os.path.isdir(SRC_DIR), f"Không tìm thấy {SRC_DIR}"
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    stats = {sp: Counter() for sp in ("train", "val", "test")}
    skipped_tiny = 0

    for sp in ("train", "val", "test"):
        for cname in NAMES.values():
            os.makedirs(os.path.join(OUT_DIR, sp, cname), exist_ok=True)

        imgs = sorted(glob.glob(os.path.join(SRC_DIR, "images", sp, "*")))
        crop_idx = 0
        for ip in imgs:
            im = cv2.imread(ip)
            if im is None:
                continue
            h, w = im.shape[:2]
            stem = os.path.splitext(os.path.basename(ip))[0]
            lp = os.path.join(SRC_DIR, "labels", sp, f"{stem}.txt")
            if not os.path.exists(lp):
                continue

            for line in open(lp, encoding="utf-8"):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                if cid not in NAMES:
                    continue

                if len(parts) == 5:
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1, x2 = (cx - bw / 2.0) * w, (cx + bw / 2.0) * w
                    y1, y2 = (cy - bh / 2.0) * h, (cy + bh / 2.0) * h
                else:
                    coords = [float(v) for v in parts[1:]]
                    xs, ys = coords[0::2], coords[1::2]
                    x1, x2 = min(xs) * w, max(xs) * w
                    y1, y2 = min(ys) * h, max(ys) * h

                box_w, box_h = x2 - x1, y2 - y1
                if box_w < MIN_CROP_PX or box_h < MIN_CROP_PX:
                    skipped_tiny += 1
                    continue

                # Mở rộng thêm 15% viền ngữ cảnh và giữ trong khung ảnh
                pad_x, pad_y = box_w * PAD_RATIO, box_h * PAD_RATIO
                cx1 = max(0, int(round(x1 - pad_x)))
                cy1 = max(0, int(round(y1 - pad_y)))
                cx2 = min(w, int(round(x2 + pad_x)))
                cy2 = min(h, int(round(y2 + pad_y)))

                crop = im[cy1:cy2, cx1:cx2]
                if crop.size == 0:
                    continue

                cname = NAMES[cid]
                out_path = os.path.join(OUT_DIR, sp, cname, f"{stem}_{crop_idx:05d}.jpg")
                cv2.imwrite(out_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                stats[sp][cname] += 1
                crop_idx += 1

    print(f"================ STAGE 2: CLASSIFIER CROPS (70 / 20 / 10) ================")
    print(f"(Đã lọc bỏ {skipped_tiny} crop nhiễu quá bé < {MIN_CROP_PX}px)")
    for sp in ("train", "val", "test"):
        tot = sum(stats[sp].values())
        print(f"  {sp:5s}: {tot:4d} crops | dent={stats[sp]['dent']:4d}, hole={stats[sp]['hole']:3d}, rust={stats[sp]['rust']:4d}")

    if os.path.exists(OUT_ZIP):
        os.remove(OUT_ZIP)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zout:
        for root, _, files in os.walk(OUT_DIR):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(OUT_DIR))
                zout.write(full_path, arcname)

    zip_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    print(f"\nĐã đóng gói Stage 2 zip: {OUT_ZIP} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
