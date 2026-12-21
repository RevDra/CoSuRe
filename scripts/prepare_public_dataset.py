"""
PortGuard AI - Bước 2 (Public Dataset):
- Đọc bộ dữ liệu công khai từ Roboflow Universe (container-damage-detection-4-only-damage-classes).
- Lọc trùng bản sao tăng cường (.rf.<hash>) để tránh rò rỉ dữ liệu (data leakage) giữa Train / Val / Test.
- Chuẩn hóa 5 nhãn gốc -> 3 nhãn lõi theo đề bài: 0: dent, 1: hole, 2: rust.
- Chuyển toàn bộ nhãn sang chuẩn đa giác YOLO Segmentation (>= 7 token) để huấn luyện YOLO26n-seg.
- Chia phân tầng đúng tỷ lệ 70% Train / 20% Val / 10% Test và đóng gói zip đẩy lên Google Colab.
"""

import glob
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_GLOB = os.path.join(BASE_DIR, "*4*DAMAGE*.zip")
OUT_DIR = os.path.join(BASE_DIR, "public_yolo_dataset")
OUT_ZIP = os.path.join(BASE_DIR, "portguard_public_70_20_10.zip")

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20  # phần còn lại 0.10 là Test

# Ánh xạ 5 lớp gốc của Roboflow -> 3 lớp chuẩn của PortGuard AI
# Gốc: 0=DEFRAME, 1=HOLE, 2=MAJOR DENT, 3=MINOR DENT, 4=RUST
CLASS_MAP = {
    0: 0,  # DAMAGE - DEFRAME    -> dent
    1: 1,  # DAMAGE - HOLE       -> hole
    2: 0,  # DAMAGE - MAJOR DENT -> dent
    3: 0,  # DAMAGE - MINOR DENT -> dent
    4: 2,  # DAMAGE - RUST       -> rust
}

TARGET_NAMES = {
    0: "dent",
    1: "hole",
    2: "rust",
}


def convert_line_to_seg(line: str):
    parts = line.strip().split()
    if len(parts) < 5:
        return None, None
    orig_cid = int(parts[0])
    if orig_cid not in CLASS_MAP:
        return None, None
    new_cid = CLASS_MAP[orig_cid]

    if len(parts) == 5:
        cx, cy, w, h = map(float, parts[1:5])
        x1 = max(0.0, min(1.0, cx - w / 2.0))
        y1 = max(0.0, min(1.0, cy - h / 2.0))
        x2 = max(0.0, min(1.0, cx + w / 2.0))
        y2 = max(0.0, min(1.0, cy + h / 2.0))
        poly = f"{new_cid} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
        return new_cid, poly
    elif len(parts) >= 7:
        coords = [f"{max(0.0, min(1.0, float(v))):.6f}" for v in parts[1:]]
        return new_cid, " ".join([str(new_cid)] + coords)
    return None, None


def main():
    zips = sorted(glob.glob(ZIP_GLOB))
    assert zips, f"Không tìm thấy file zip khớp mẫu: {ZIP_GLOB}"
    zpath = zips[-1]
    print(f"Đang đọc Public Dataset: {os.path.basename(zpath)}")

    # 1. Gom ảnh theo tên gốc (trước '.rf.') để loại bản sao augmentation, giữ 1 bản sạch mỗi ảnh gốc
    unique_items = {}  # base_id -> (img_entry, lbl_entry, seg_lines, primary_class)
    with zipfile.ZipFile(zpath, "r") as z:
        all_names = set(z.namelist())
        img_entries = sorted(
            n for n in all_names
            if "/images/" in n.lower() and n.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        for img_entry in img_entries:
            base_id = os.path.basename(img_entry).split(".rf.")[0]
            if base_id in unique_items:
                continue

            # Tìm file nhãn .txt tương ứng
            prefix, fname = img_entry.rsplit("/images/", 1)
            stem = os.path.splitext(fname)[0]
            lbl_entry = f"{prefix}/labels/{stem}.txt"
            if lbl_entry not in all_names:
                continue

            raw_txt = z.read(lbl_entry).decode("utf-8", errors="ignore").strip()
            seg_lines = []
            cids = []
            for line in raw_txt.splitlines():
                cid, seg_line = convert_line_to_seg(line)
                if seg_line is not None:
                    seg_lines.append(seg_line)
                    cids.append(cid)

            if not seg_lines:
                continue

            # Ưu tiên phân tầng theo lớp hiếm hơn: hole (1) > rust (2) > dent (0)
            if 1 in cids:
                primary = 1
            elif 2 in cids:
                primary = 2
            else:
                primary = 0

            unique_items[base_id] = (img_entry, seg_lines, primary)

        print(f"Tổng ảnh trong zip: {len(img_entries)} -> Sau lọc trùng augmentation: {len(unique_items)} ảnh gốc duy nhất")

        # 2. Chia phân tầng 70% Train / 20% Val / 10% Test theo lớp ưu tiên
        by_cls = defaultdict(list)
        for base_id, item in unique_items.items():
            by_cls[item[2]].append((base_id, item))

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

        # 3. Xuất ra thư mục public_yolo_dataset
        if os.path.exists(OUT_DIR):
            shutil.rmtree(OUT_DIR)
        for sp in ("train", "val", "test"):
            os.makedirs(os.path.join(OUT_DIR, "images", sp), exist_ok=True)
            os.makedirs(os.path.join(OUT_DIR, "labels", sp), exist_ok=True)

        stats = {sp: Counter() for sp in ("train", "val", "test")}
        for sp, items in splits.items():
            for idx, (base_id, (img_entry, seg_lines, _)) in enumerate(items):
                ext = os.path.splitext(img_entry)[1].lower() or ".jpg"
                out_stem = f"{sp}_{idx:04d}"
                img_out = os.path.join(OUT_DIR, "images", sp, out_stem + ext)
                lbl_out = os.path.join(OUT_DIR, "labels", sp, out_stem + ".txt")

                with open(img_out, "wb") as f_img:
                    f_img.write(z.read(img_entry))
                with open(lbl_out, "w", encoding="utf-8") as f_lbl:
                    f_lbl.write("\n".join(seg_lines) + "\n")

                for line in seg_lines:
                    stats[sp][int(line.split()[0])] += 1

    # 4. Ghi data.yaml (có đủ train / val / test)
    yaml_lines = [
        "path: /content/public_yolo_dataset",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for k, v in TARGET_NAMES.items():
        yaml_lines.append(f"  {k}: {v}")
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    total_imgs = sum(len(v) for v in splits.values())
    print("\n--- TỔNG KẾT PUBLIC DATASET (70 / 20 / 10) ---")
    for sp in ("train", "val", "test"):
        pct = len(splits[sp]) / total_imgs * 100.0
        print(
            f"  {sp:5s}: {len(splits[sp]):4d} ảnh ({pct:4.1f}%) | "
            f"dent={stats[sp][0]:4d}, hole={stats[sp][1]:3d}, rust={stats[sp][2]:4d}"
        )

    # 5. Nén file zip gọn để tải lên Colab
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
