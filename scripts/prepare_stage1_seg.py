"""
PortGuard AI - Two-Stage Pipeline | Tầng 1 (Segmenter: 1 lớp 'damage' đa giác thật)
Đọc từ bộ Container damage detection.v1i.yolov11.zip (76.480 đa giác polygon thật),
lọc trùng bản sao augmentation (.rf.<hash>), lấy tối đa 2.000 ảnh gốc sạch nhất
và chia chuẩn 70% Train (1.400) / 20% Val (400) / 10% Test (200).
"""

import glob
import os
import random
import shutil
import zipfile
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_GLOBS = [
    os.path.join(BASE_DIR, "Container damage detection.v1i.yolov11*.zip"),
    os.path.join(os.path.expanduser("~"), "Downloads", "Container damage detection.v1i.yolov11*.zip"),
]
OUT_DIR = os.path.join(BASE_DIR, "stage1_seg_dataset")
OUT_ZIP = os.path.join(BASE_DIR, "portguard_stage1_seg_70_20_10.zip")

SEED = 42
MAX_UNIQUE_IMAGES = 2000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20


def build_from_v10_fallback():
    src_v10 = os.path.join(BASE_DIR, "v10_yolo_dataset")
    assert os.path.isdir(src_v10), f"Không tìm thấy {src_v10}"
    print(f"Không thấy file 698MB (ly-b65yp) -> Tự chuyển sang gộp 1 lớp 'damage' từ {src_v10} (2.366 ảnh, 70/20/10)")
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    counts = {}
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT_DIR, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", sp), exist_ok=True)
        imgs = sorted(glob.glob(os.path.join(src_v10, "images", sp, "*")))
        pc = 0
        for ip in imgs:
            fname = os.path.basename(ip)
            stem = os.path.splitext(fname)[0]
            shutil.copy2(ip, os.path.join(OUT_DIR, "images", sp, fname))
            src_lbl = os.path.join(src_v10, "labels", sp, f"{stem}.txt")
            out_lines = []
            if os.path.exists(src_lbl):
                for line in open(src_lbl, encoding="utf-8"):
                    parts = line.strip().split()
                    if len(parts) >= 7:
                        out_lines.append(" ".join(["0"] + parts[1:]))
                        pc += 1
            with open(os.path.join(OUT_DIR, "labels", sp, f"{stem}.txt"), "w", encoding="utf-8") as f:
                if out_lines:
                    f.write("\n".join(out_lines) + "\n")
        counts[sp] = (len(imgs), pc)

    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(
            "path: /content/stage1_seg_dataset\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n\n"
            "names:\n"
            "  0: damage\n"
        )
    print("\n================ STAGE 1: 1-CLASS DAMAGE SEGMENTER (70 / 20 / 10) ================")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}: {counts[sp][0]:4d} ảnh | {counts[sp][1]:5d} vùng lỗi 'damage'")

    if os.path.exists(OUT_ZIP):
        os.remove(OUT_ZIP)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zout:
        for root, _, files in os.walk(OUT_DIR):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(OUT_DIR))
                zout.write(full_path, arcname)
    print(f"\nĐã đóng gói Stage 1 zip: {OUT_ZIP} ({os.path.getsize(OUT_ZIP)/(1024*1024):.2f} MB)")


def main():
    zips = []
    for g in ZIP_GLOBS:
        zips.extend(sorted(glob.glob(g)))
    if not zips:
        build_from_v10_fallback()
        return
    zpath = zips[0]
    print(f"Đang đọc bộ đa giác thật Stage 1: {os.path.basename(zpath)}")

    with zipfile.ZipFile(zpath, "r") as z:
        all_names = set(z.namelist())
        img_entries = sorted(
            n for n in all_names
            if "/images/" in n.lower() and n.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        # Lọc trùng theo tên ảnh gốc (trước '.rf.'), chống Data Leakage 100%
        unique_map = {}
        for ie in img_entries:
            base_id = os.path.basename(ie).split(".rf.")[0]
            if base_id in unique_map:
                continue
            prefix, fname = ie.rsplit("/images/", 1)
            stem = os.path.splitext(fname)[0]
            le = f"{prefix}/labels/{stem}.txt"
            if le not in all_names:
                continue
            raw_txt = z.read(le).decode("utf-8", errors="ignore").strip()
            valid_lines = []
            for line in raw_txt.splitlines():
                parts = line.strip().split()
                if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                    coords = [f"{max(0.0, min(1.0, float(v))):.6f}" for v in parts[1:]]
                    valid_lines.append(" ".join(["0"] + coords))
            if valid_lines:
                unique_map[base_id] = (ie, valid_lines)

        print(f"Tổng ảnh trong zip: {len(img_entries)} -> Ảnh gốc duy nhất có đa giác hợp lệ: {len(unique_map)}")

        items = list(unique_map.values())
        rng = random.Random(SEED)
        rng.shuffle(items)
        if len(items) > MAX_UNIQUE_IMAGES:
            items = items[:MAX_UNIQUE_IMAGES]

        n = len(items)
        n_train = int(round(n * TRAIN_RATIO))
        n_val = int(round(n * VAL_RATIO))
        splits = {
            "train": items[:n_train],
            "val": items[n_train : n_train + n_val],
            "test": items[n_train + n_val :],
        }

        if os.path.exists(OUT_DIR):
            shutil.rmtree(OUT_DIR)
        for sp in ("train", "val", "test"):
            os.makedirs(os.path.join(OUT_DIR, "images", sp), exist_ok=True)
            os.makedirs(os.path.join(OUT_DIR, "labels", sp), exist_ok=True)

        poly_counts = {}
        for sp, sp_items in splits.items():
            pc = 0
            for idx, (ie, valid_lines) in enumerate(sp_items):
                ext = os.path.splitext(ie)[1].lower() or ".jpg"
                stem = f"{sp}_{idx:04d}"
                with open(os.path.join(OUT_DIR, "images", sp, stem + ext), "wb") as f_img:
                    f_img.write(z.read(ie))
                with open(os.path.join(OUT_DIR, "labels", sp, stem + ".txt"), "w", encoding="utf-8") as f_lbl:
                    f_lbl.write("\n".join(valid_lines) + "\n")
                pc += len(valid_lines)
            poly_counts[sp] = pc

    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(
            "path: /content/stage1_seg_dataset\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n\n"
            "names:\n"
            "  0: damage\n"
        )

    print("\n================ STAGE 1: DAMAGE SEGMENTER (70 / 20 / 10) ================")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}: {len(splits[sp]):4d} ảnh ({len(splits[sp])/n*100:4.1f}%) | {poly_counts[sp]:5d} đa giác polygon thật")

    if os.path.exists(OUT_ZIP):
        os.remove(OUT_ZIP)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zout:
        for root, _, files in os.walk(OUT_DIR):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(OUT_DIR))
                zout.write(full_path, arcname)

    zip_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    print(f"\nĐã đóng gói Stage 1 zip: {OUT_ZIP} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
