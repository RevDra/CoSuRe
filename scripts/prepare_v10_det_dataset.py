"""
PortGuard AI - Tạo bộ v10 chuẩn Object Detection (5 token: class cx cy w h)
trên CÙNG 2.366 ảnh và CÙNG tỷ lệ 70/20/10 của v10_yolo_dataset để so sánh công bằng
giữa YOLO26n (Object Detection) và YOLO26n-seg (Instance Segmentation).
"""

import glob
import os
import shutil
import zipfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "v10_yolo_dataset")
OUT_DIR = os.path.join(BASE_DIR, "v10_det_dataset")
OUT_ZIP = os.path.join(BASE_DIR, "portguard_v10_det_70_20_10.zip")


def poly_to_bbox_line(line: str):
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cid = int(parts[0])
    if len(parts) == 5:
        return line.strip()
    coords = [float(x) for x in parts[1:]]
    xs, ys = coords[0::2], coords[1::2]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    return f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main():
    assert os.path.isdir(SRC_DIR), f"Không tìm thấy {SRC_DIR}"
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    total_imgs = 0
    total_boxes = 0
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT_DIR, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", sp), exist_ok=True)

        imgs = sorted(glob.glob(os.path.join(SRC_DIR, "images", sp, "*")))
        for ip in imgs:
            fname = os.path.basename(ip)
            stem = os.path.splitext(fname)[0]
            shutil.copy2(ip, os.path.join(OUT_DIR, "images", sp, fname))
            total_imgs += 1

            src_lbl = os.path.join(SRC_DIR, "labels", sp, f"{stem}.txt")
            dst_lbl = os.path.join(OUT_DIR, "labels", sp, f"{stem}.txt")
            out_lines = []
            if os.path.exists(src_lbl):
                for line in open(src_lbl, encoding="utf-8"):
                    bline = poly_to_bbox_line(line)
                    if bline:
                        out_lines.append(bline)
                        total_boxes += 1
            with open(dst_lbl, "w", encoding="utf-8") as f:
                if out_lines:
                    f.write("\n".join(out_lines) + "\n")

    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(
            "path: /content/v10_det_dataset\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n\n"
            "names:\n"
            "  0: dent\n"
            "  1: hole\n"
            "  2: rust\n"
        )

    if os.path.exists(OUT_ZIP):
        os.remove(OUT_ZIP)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zout:
        for root, _, files in os.walk(OUT_DIR):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(OUT_DIR))
                zout.write(full_path, arcname)

    zip_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    print(f"Done! Images: {total_imgs} | BBoxes: {total_boxes}")
    print(f"Saved zip: {OUT_ZIP} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
