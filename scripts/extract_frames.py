import cv2
import os
import glob

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(BASE_DIR, "Video")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset_frames")
TARGET_FRAMES_PER_VIDEO = 45  # ~45 ảnh mỗi góc camera -> tổng ~180 ảnh

os.makedirs(OUTPUT_DIR, exist_ok=True)

total_saved = 0
for video_path in sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))):
    name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        continue

    step = max(1, total_frames // TARGET_FRAMES_PER_VIDEO)
    saved = 0
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0 and saved < TARGET_FRAMES_PER_VIDEO:
            out_name = f"{name}_f{idx:04d}.jpg"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            cv2.imwrite(out_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            saved += 1
        idx += 1

    cap.release()
    total_saved += saved
    print(f"{name}.mp4: extracted {saved} frames (step={step})")

total_size_mb = sum(
    os.path.getsize(os.path.join(OUTPUT_DIR, f))
    for f in os.listdir(OUTPUT_DIR)
    if f.endswith(".jpg")
) / (1024 * 1024)
print(f"\nDone! Total images: {total_saved} | Total size: {total_size_mb:.2f} MB")
print(f"Saved to: {OUTPUT_DIR}")
