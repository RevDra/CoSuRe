"""
PortGuard AI - Giai đoạn 2 (Domain Adaptation, chia chuẩn 70% Train / 20% Val / 10% Test):
- Hợp nhất bộ 180 ảnh 3D sạch đã gán nhãn đa giác chuẩn xác trên CVAT (bỏ 9 lớp IMO theo thống nhất nhóm).
- Giữ chuẩn 12 lớp khớp 100% với ai_engine/config.py (0..8: chủng loại container; 9: dent, 10: hole, 11: rust).
- Chia phân tầng đều cho cả 4 góc camera theo tỷ lệ 70% Train (126) / 20% Val (36) / 10% Test (18).
- Đính kèm trọng số giai đoạn 1 (models/yolo26n_seg_v10/best.pt đã học từ 2.366 ảnh thật Roboflow v10)
  để thực hiện Fine-tuning thích ứng miền (Domain Adaptation) trên Google Colab.
"""

import glob
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_YOLO_DIR = os.path.join(BASE_DIR, "yolo_dataset")
V10_WEIGHTS = os.path.join(BASE_DIR, "models", "yolo26n_seg_v10", "best.pt")
OUT_DIR = os.path.join(BASE_DIR, "da_yolo_dataset")
OUT_ZIP = os.path.join(BASE_DIR, "portguard_da_70_20_10.zip")

SEED = 42

# 12 lớp chuẩn (đã bỏ 9 lớp IMO theo chỉ đạo trưởng nhóm)
CLASS_NAMES = {
    0: "container_dry_20ft",
    1: "container_dry_40ft",
    2: "container_dry_45ft",
    3: "container_reefer_20ft",
    4: "container_reefer_40ft",
    5: "container_reefer_45ft",
    6: "container_tank_20ft",
    7: "container_tank_40ft",
    8: "container_tank_45ft",
    9: "dent",
    10: "hole",
    11: "rust",
}


def main():
    assert os.path.isdir(SRC_YOLO_DIR), f"Không tìm thấy thư mục: {SRC_YOLO_DIR}"
    print(f"Đọc bộ 180 ảnh 3D sạch từ: {SRC_YOLO_DIR}")

    all_imgs = []
    labels_by_stem = {}
    for split in ("train", "val"):
        img_paths = sorted(glob.glob(os.path.join(SRC_YOLO_DIR, "images", split, "*.jpg")))
        for ip in img_paths:
            stem = os.path.splitext(os.path.basename(ip))[0]
            all_imgs.append(ip)
            lp = os.path.join(SRC_YOLO_DIR, "labels", split, f"{stem}.txt")
            clean_lines = []
            if os.path.exists(lp):
                for line in open(lp, encoding="utf-8").read().strip().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 7:
                        continue
                    cid = int(parts[0])
                    if cid not in CLASS_NAMES:
                        continue
                    clean_lines.append(" ".join([str(cid)] + parts[1:]))
            labels_by_stem[stem] = "\n".join(clean_lines)

    assert len(all_imgs) > 0, f"Không tìm thấy ảnh trong {SRC_YOLO_DIR}"

    by_cam = defaultdict(list)
    for img_path in all_imgs:
        cam = os.path.basename(img_path).split("_")[0]
        by_cam[cam].append(img_path)

    # Chia phân tầng đúng 70% Train / 20% Val / 10% Test trên từng góc camera
    # 45 ảnh/cam -> 31 hoặc 32 train, 9 val, 4 hoặc 5 test -> tổng đúng 126 train (70%) / 36 val (20%) / 18 test (10%)
    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    cam_order = sorted(by_cam.keys())
    for i, cam in enumerate(cam_order):
        paths = list(by_cam[cam])
        rng.shuffle(paths)
        n_val = 9
        n_test = 5 if i < 2 else 4  # 5+5+4+4 = 18 test (10.0%)
        n_train = len(paths) - n_val - n_test  # 31+31+32+32 = 126 train (70.0%)
        splits["train"].extend(paths[:n_train])
        splits["val"].extend(paths[n_train : n_train + n_val])
        splits["test"].extend(paths[n_train + n_val :])
        print(f"  Camera '{cam:6s}': {n_train} train, {n_val} val, {n_test} test")

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT_DIR, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", sp), exist_ok=True)

    stats = {sp: Counter() for sp in ("train", "val", "test")}
    for sp, img_list in splits.items():
        for img_path in img_list:
            fname = os.path.basename(img_path)
            stem = os.path.splitext(fname)[0]
            shutil.copy2(img_path, os.path.join(OUT_DIR, "images", sp, fname))
            lbl_text = labels_by_stem.get(stem, "")
            with open(os.path.join(OUT_DIR, "labels", sp, f"{stem}.txt"), "w", encoding="utf-8") as f:
                if lbl_text:
                    f.write(lbl_text + "\n")
            for line in lbl_text.splitlines():
                if line.strip():
                    stats[sp][int(line.split()[0])] += 1

    # Đính kèm trọng số giai đoạn 1 (Public v10) vào trong gói để Colab fine-tune nối tiếp 1 chạm
    if os.path.exists(V10_WEIGHTS):
        shutil.copy2(V10_WEIGHTS, os.path.join(OUT_DIR, "v10_pretrained.pt"))
        print(f"Đã đính kèm trọng số Giai đoạn 1 (Public v10): {V10_WEIGHTS}")

    yaml_lines = [
        "path: /content/da_yolo_dataset",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for k, v in CLASS_NAMES.items():
        yaml_lines.append(f"  {k}: {v}")
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    print("\n================ TỔNG KẾT DATASET GIAI ĐOẠN 2 (70 / 20 / 10) ================")
    for sp in ("train", "val", "test"):
        n_img = len(splits[sp])
        print(f"  {sp:5s}: {n_img:3d} ảnh ({n_img/len(all_imgs)*100:4.1f}%) | "
              f"20ft={stats[sp][0]:3d}, 40ft={stats[sp][1]:2d}, dent={stats[sp][9]:2d}, hole={stats[sp][10]:2d}, rust={stats[sp][11]:3d}")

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
