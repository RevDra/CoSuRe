"""
PortGuard AI - Tiền xử lý dữ liệu chuẩn cho Public Dataset (Container Defect Detection v10):
1. Đọc file zip Roboflow (6.270 ảnh -> 2.366 ảnh gốc duy nhất).
2. Lọc trùng bản sao augmentation (.rf.<hash>) để chống rò rỉ dữ liệu (Data Leakage):
   khi một ảnh gốc có nhiều bản sao, tự động chọn bản ít viền đen (ít bị xoay/cắt méo) nhất.
3. Kiểm tra ảnh hỏng, lọc nhãn nhiễu/quá nhỏ (< 0.5% chiều ảnh), chuẩn hóa tọa độ [0, 1].
4. Chuyển toàn bộ nhãn về chuẩn đa giác YOLO Segmentation (3 lớp: 0: dent, 1: hole, 2: rust).
5. Chia phân tầng chuẩn 70% Train / 20% Val / 10% Test theo lớp hiếm (hole > dent > rust).
6. Đóng gói file zip gọn nhẹ sẵn sàng tải lên Google Colab.
"""

import glob
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_GLOB = os.path.join(BASE_DIR, "Container Defect Detection*.zip")
OUT_DIR = os.path.join(BASE_DIR, "v10_yolo_dataset")
OUT_ZIP = os.path.join(BASE_DIR, "portguard_v10_70_20_10.zip")

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20  # 10% còn lại là Test

TARGET_NAMES = {0: "dent", 1: "hole", 2: "rust"}
MIN_BOX_SIZE = 0.005  # Bỏ nhãn nhiễu bé hơn 0.5% chiều ảnh


def black_corner_score(img_bytes: bytes) -> float:
    """Đo tỷ lệ pixel đen ở 4 góc ảnh (càng nhỏ = ảnh càng ít bị xoay viền đen)."""
    arr = np.frombuffer(img_bytes, np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return 999.0
    h, w = im.shape[:2]
    ch, cw = max(4, h // 12), max(4, w // 12)
    corners = [
        im[:ch, :cw],
        im[:ch, -cw:],
        im[-ch:, :cw],
        im[-ch:, -cw:],
    ]
    black_px = sum(int(np.sum(c < 8)) for c in corners)
    total_px = sum(c.size for c in corners)
    return black_px / max(1, total_px)


def convert_line_to_seg(line: str):
    parts = line.strip().split()
    if len(parts) < 5:
        return None, None
    cid = int(parts[0])
    if cid not in TARGET_NAMES:
        return None, None

    if len(parts) == 5:
        cx, cy, w, h = map(float, parts[1:5])
        if w < MIN_BOX_SIZE or h < MIN_BOX_SIZE:
            return None, None
        x1 = max(0.0, min(1.0, cx - w / 2.0))
        y1 = max(0.0, min(1.0, cy - h / 2.0))
        x2 = max(0.0, min(1.0, cx + w / 2.0))
        y2 = max(0.0, min(1.0, cy + h / 2.0))
        if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
            return None, None
        poly = f"{cid} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
        return cid, poly
    elif len(parts) >= 7:
        coords = [max(0.0, min(1.0, float(v))) for v in parts[1:]]
        xs, ys = coords[0::2], coords[1::2]
        if (max(xs) - min(xs)) < MIN_BOX_SIZE or (max(ys) - min(ys)) < MIN_BOX_SIZE:
            return None, None
        coord_str = [f"{v:.6f}" for v in coords]
        return cid, " ".join([str(cid)] + coord_str)
    return None, None


def main():
    zips = sorted(glob.glob(ZIP_GLOB))
    assert zips, f"Không tìm thấy file zip khớp: {ZIP_GLOB}"
    zpath = zips[-1]
    print(f"Đang tiền xử lý: {os.path.basename(zpath)}")

    with zipfile.ZipFile(zpath, "r") as z:
        all_names = set(z.namelist())
        img_entries = sorted(
            n for n in all_names
            if "/images/" in n.lower() and n.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        # 1. Gom tất cả bản sao theo base_id (trước '.rf.')
        grouped = defaultdict(list)
        for ie in img_entries:
            base_id = os.path.basename(ie).split(".rf.")[0]
            grouped[base_id].append(ie)

        print(f"Tổng ảnh gốc trong zip: {len(img_entries)} | Số ảnh duy nhất (unique): {len(grouped)}")

        # 2. Với mỗi ảnh gốc, chọn bản sao sạch nhất (ít viền đen nhất) & kiểm tra nhãn hợp lệ
        clean_items = []
        skipped_corrupt = 0
        skipped_empty = 0

        for base_id, entries in grouped.items():
            best_choice = None
            best_score = 999.0

            for ie in entries:
                prefix, fname = ie.rsplit("/images/", 1)
                stem = os.path.splitext(fname)[0]
                le = f"{prefix}/labels/{stem}.txt"
                if le not in all_names:
                    continue

                raw_txt = z.read(le).decode("utf-8", errors="ignore").strip()
                seg_lines = []
                cids = []
                for line in raw_txt.splitlines():
                    cid, seg_line = convert_line_to_seg(line)
                    if seg_line is not None:
                        seg_lines.append(seg_line)
                        cids.append(cid)

                if not seg_lines:
                    continue

                img_bytes = z.read(ie)
                score = black_corner_score(img_bytes)
                if score >= 999.0:
                    continue

                if score < best_score:
                    best_score = score
                    best_choice = (ie, seg_lines, cids)
                    if score == 0.0:
                        break  # Đã tìm thấy bản không có viền đen -> chọn ngay

            if best_choice is None:
                skipped_empty += 1
                continue

            ie, seg_lines, cids = best_choice
            # Ưu tiên phân tầng theo lớp hiếm: hole (1) > dent (0) > rust (2)
            if 1 in cids:
                primary = 1
            elif 0 in cids:
                primary = 0
            else:
                primary = 2
            clean_items.append((ie, seg_lines, primary))

        print(f"Ảnh sạch đạt chuẩn sau tiền xử lý: {len(clean_items)} (loại bỏ {skipped_empty} ảnh lỗi/nhãn rỗng)")

        # 3. Chia phân tầng 70% Train / 20% Val / 10% Test
        by_cls = defaultdict(list)
        for item in clean_items:
            by_cls[item[2]].append(item)

        rng = random.Random(SEED)
        splits = {"train": [], "val": [], "test": []}
        for cls_id, items in sorted(by_cls.items()):
            rng.shuffle(items)
            n = len(items)
            n_train = int(round(n * TRAIN_RATIO))
            n_val = int(round(n * VAL_RATIO))
            splits["train"].extend(items[:n_train])
            splits["val"].extend(items[n_train : n_train + n_val])
            splits["test"].extend(items[n_train + n_val :])

        # 4. Xuất thư mục v10_yolo_dataset
        if os.path.exists(OUT_DIR):
            shutil.rmtree(OUT_DIR)
        for sp in ("train", "val", "test"):
            os.makedirs(os.path.join(OUT_DIR, "images", sp), exist_ok=True)
            os.makedirs(os.path.join(OUT_DIR, "labels", sp), exist_ok=True)

        stats = {sp: Counter() for sp in ("train", "val", "test")}
        for sp, items in splits.items():
            for idx, (ie, seg_lines, _) in enumerate(items):
                ext = os.path.splitext(ie)[1].lower() or ".jpg"
                out_stem = f"{sp}_{idx:04d}"
                with open(os.path.join(OUT_DIR, "images", sp, out_stem + ext), "wb") as f_img:
                    f_img.write(z.read(ie))
                with open(os.path.join(OUT_DIR, "labels", sp, out_stem + ".txt"), "w", encoding="utf-8") as f_lbl:
                    f_lbl.write("\n".join(seg_lines) + "\n")
                for line in seg_lines:
                    stats[sp][int(line.split()[0])] += 1

    # 5. Ghi data.yaml
    yaml_lines = [
        "path: /content/v10_yolo_dataset",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
        "  0: dent",
        "  1: hole",
        "  2: rust",
    ]
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    total_imgs = sum(len(v) for v in splits.values())
    print("\n================ TỔNG KẾT DATASET V10 SAU TIỀN XỬ LÝ (70 / 20 / 10) ================")
    for sp in ("train", "val", "test"):
        pct = len(splits[sp]) / total_imgs * 100.0
        print(
            f"  {sp:5s}: {len(splits[sp]):4d} ảnh ({pct:4.1f}%) | "
            f"dent={stats[sp][0]:4d}, hole={stats[sp][1]:4d}, rust={stats[sp][2]:4d}"
        )

    # 6. Nén zip cho Google Colab
    if os.path.exists(OUT_ZIP):
        os.remove(OUT_ZIP)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zout:
        for root, _, files in os.walk(OUT_DIR):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(OUT_DIR))
                zout.write(full_path, arcname)

    zip_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    print(f"\nĐã đóng gói file zip cho Colab: {OUT_ZIP} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
