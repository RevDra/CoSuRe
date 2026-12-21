import os
import glob
import shutil
import random
import zipfile
from collections import Counter, defaultdict
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_GLOB = os.path.join(BASE_DIR, "job_*segmentation*.zip")
FRAMES_DIR = os.path.join(BASE_DIR, "dataset_frames")
OUT_DIR = os.path.join(BASE_DIR, "yolo_dataset")
OUT_ZIP = os.path.join(BASE_DIR, "portguard_yolo_dataset.zip")
VERIFY_IMG = os.path.join(BASE_DIR, "outputs_part_b", "verify_labels_grid.jpg")

VAL_RATIO = 0.2
SEED = 42

# Fix the 7 accidental 45ft labels on the orange 45G1 (= 40ft High Cube) container
CLASS_REMAP = {2: 1}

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
    12: "imo_class_1",
    13: "imo_class_2",
    14: "imo_class_3",
    15: "imo_class_4",
    16: "imo_class_5",
    17: "imo_class_6",
    18: "imo_class_7",
    19: "imo_class_8",
    20: "imo_class_9",
}

CLASS_COLORS = {
    0: (46, 204, 113),   # green
    1: (39, 174, 96),    # dark green
    9: (0, 215, 255),    # yellow (BGR)
    10: (60, 76, 231),   # red (BGR)
    11: (34, 126, 230),  # orange (BGR)
}

def main():
    zips = glob.glob(ZIP_GLOB)
    assert zips, f"No CVAT zip found matching {ZIP_GLOB}"
    zpath = sorted(zips)[-1]
    print(f"Using CVAT export: {os.path.basename(zpath)}")

    # 1. Read all label files from CVAT zip
    labels_by_stem = {}
    remapped_count = 0
    with zipfile.ZipFile(zpath, "r") as z:
        for entry in z.namelist():
            if entry.endswith(".txt") and "labels/" in entry:
                stem = os.path.splitext(os.path.basename(entry))[0]
                raw_lines = z.read(entry).decode("utf-8").strip().splitlines()
                clean_lines = []
                for line in raw_lines:
                    parts = line.strip().split()
                    if len(parts) < 7:
                        continue
                    cid = int(parts[0])
                    if cid in CLASS_REMAP:
                        cid = CLASS_REMAP[cid]
                        remapped_count += 1
                    clean_lines.append(" ".join([str(cid)] + parts[1:]))
                labels_by_stem[stem] = "\n".join(clean_lines)

    print(f"Loaded {len(labels_by_stem)} non-empty label files (remapped {remapped_count} x 45ft -> 40ft)")

    # 2. Group all 180 images by camera prefix for stratified split
    all_imgs = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")))
    assert len(all_imgs) > 0, f"No images found in {FRAMES_DIR}"
    by_cam = defaultdict(list)
    for img_path in all_imgs:
        cam = os.path.basename(img_path).split("_")[0]
        by_cam[cam].append(img_path)

    rng = random.Random(SEED)
    train_imgs, val_imgs = [], []
    for cam, paths in sorted(by_cam.items()):
        paths = list(paths)
        rng.shuffle(paths)
        n_val = max(1, int(round(len(paths) * VAL_RATIO)))
        val_imgs.extend(paths[:n_val])
        train_imgs.extend(paths[n_val:])
        print(f"  Camera '{cam}': {len(paths) - n_val} train, {n_val} val")

    # 3. Recreate clean output folder
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", split), exist_ok=True)

    split_stats = {"train": Counter(), "val": Counter()}
    for split, img_list in (("train", train_imgs), ("val", val_imgs)):
        for img_path in img_list:
            fname = os.path.basename(img_path)
            stem = os.path.splitext(fname)[0]
            shutil.copy2(img_path, os.path.join(OUT_DIR, "images", split, fname))
            lbl_text = labels_by_stem.get(stem, "")
            lbl_path = os.path.join(OUT_DIR, "labels", split, f"{stem}.txt")
            with open(lbl_path, "w", encoding="utf-8") as f:
                if lbl_text:
                    f.write(lbl_text + "\n")
            for line in lbl_text.splitlines():
                if line.strip():
                    split_stats[split][int(line.split()[0])] += 1

    # 4. Write data.yaml
    yaml_lines = [
        "path: /content/yolo_dataset",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for k, v in CLASS_NAMES.items():
        yaml_lines.append(f"  {k}: {v}")
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    print("\n--- Final Dataset Summary ---")
    print(f"Train images: {len(train_imgs)} | Val images: {len(val_imgs)}")
    for cid in sorted(set(split_stats["train"]) | set(split_stats["val"])):
        print(f"  [{cid:2d}] {CLASS_NAMES[cid]:22s}: train={split_stats['train'][cid]:3d}, val={split_stats['val'][cid]:3d}")

    # 5. Create 2x2 visual verification grid (1 labeled image per camera)
    os.makedirs(os.path.dirname(VERIFY_IMG), exist_ok=True)
    thumbs = []
    for cam in ("behind", "left", "right", "top"):
        # pick a labeled image with multiple objects
        candidates = [
            p for p in by_cam[cam]
            if len(labels_by_stem.get(os.path.splitext(os.path.basename(p))[0], "").splitlines()) >= 2
        ]
        chosen = candidates[len(candidates) // 2] if candidates else by_cam[cam][0]
        img = cv2.imread(chosen)
        h, w = img.shape[:2]
        overlay = img.copy()
        stem = os.path.splitext(os.path.basename(chosen))[0]
        for line in labels_by_stem.get(stem, "").splitlines():
            parts = line.split()
            cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            pts = np.array(
                [[int(coords[i] * w), int(coords[i + 1] * h)] for i in range(0, len(coords), 2)],
                dtype=np.int32,
            )
            color = CLASS_COLORS.get(cid, (255, 255, 0))
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(img, [pts], True, color, 3)
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            cv2.putText(img, CLASS_NAMES[cid], (int(cx) - 40, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
        thumb = cv2.resize(blended, (640, 360))
        cv2.putText(thumb, stem, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        thumbs.append(thumb)

    grid = np.vstack([np.hstack(thumbs[:2]), np.hstack(thumbs[2:])])
    cv2.imwrite(VERIFY_IMG, grid)
    print(f"\nSaved verification preview: {VERIFY_IMG}")

    # 6. Zip yolo_dataset for Google Colab
    if os.path.exists(OUT_ZIP):
        os.remove(OUT_ZIP)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zout:
        for root, _, files in os.walk(OUT_DIR):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(OUT_DIR))
                zout.write(full_path, arcname)
    zip_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    print(f"Packaged Colab dataset zip: {OUT_ZIP} ({zip_mb:.2f} MB)")

if __name__ == "__main__":
    main()
