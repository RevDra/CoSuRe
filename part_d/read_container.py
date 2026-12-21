import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


PROJECT = Path(__file__).resolve().parent
MEDIA_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".png", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
CODE_PATTERN = re.compile(r"(?<![A-Z])([A-Z]{4})[\s-]*([0-9](?:[\s-]*[0-9]){6})(?![0-9])")
LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (n for n in range(10, 39) if n % 11)))
CATEGORIES = "UJZ"
DIGIT_BOX = str.maketrans("[]()", "    ")


@dataclass(frozen=True)
class TextLine:
    text: str
    score: float
    bounds: tuple[float, float, float, float]

    @property
    def token(self):
        return re.sub(r"[\s-]+", "", self.text.upper().translate(DIGIT_BOX))


def check_digit(prefix_and_serial):
    total = sum(
        (int(char) if char.isascii() and char.isdigit() else LETTERS[char]) * (2 ** index)
        for index, char in enumerate(prefix_and_serial)
    )
    remainder = total % 11
    return 0 if remainder == 10 else remainder


def near_in_reading_order(first, second):
    x1, y1, x2, y2 = first.bounds
    left, top, right, bottom = second.bounds
    height = max(y2 - y1, bottom - top, 1)
    vertical_distance = abs((y1 + y2) / 2 - (top + bottom) / 2)
    horizontal_overlap = min(x2, right) - max(x1, left)
    same_line = vertical_distance <= 0.6 * height and -height <= left - x2 <= 2.5 * height
    next_line = 0 < top - y1 <= 2.5 * height and horizontal_overlap >= -0.25 * height
    return same_line or next_line


def frame_candidates(lines):
    candidates = {}

    def record(code, evidence):
        score = min(line.score for line in evidence)
        if code not in candidates or score > candidates[code][0]:
            bounds = (
                min(line.bounds[0] for line in evidence),
                min(line.bounds[1] for line in evidence),
                max(line.bounds[2] for line in evidence),
                max(line.bounds[3] for line in evidence),
            )
            candidates[code] = (score, " | ".join(line.text for line in evidence), bounds)

    for line in lines:
        for match in CODE_PATTERN.finditer(line.text.upper().translate(DIGIT_BOX)):
            record(match[1] + re.sub(r"[\s-]+", "", match[2]), [line])

        if not re.fullmatch(r"[A-Z]{4}(?:[0-9]{6})?", line.token):
            continue
        for following in lines:
            if not near_in_reading_order(line, following):
                continue
            combined = line.token + following.token
            if re.fullmatch(r"[A-Z]{4}[0-9]{7}", combined):
                record(combined, [line, following])
            elif re.fullmatch(r"[A-Z]{4}[0-9]{6}", combined):
                for digit in lines:
                    if re.fullmatch(r"[0-9]", digit.token) and near_in_reading_order(following, digit):
                        record(combined + digit.token, [line, following, digit])

    return candidates


def text_lines(result, min_score):
    if result.boxes is None or result.txts is None or result.scores is None:
        return
    for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
        if float(score) >= min_score:
            x_coords, y_coords = box[:, 0], box[:, 1]
            bounds = (float(min(x_coords)), float(min(y_coords)), float(max(x_coords)), float(max(y_coords)))
            yield TextLine(text, float(score), bounds)


def sample_frames(path, scans_per_second, timestamps, cv2):
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        import numpy as np

        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Cannot decode image.")
        yield 0, 0.0, frame
        return

    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot open this video or read its frame rate.")
        stride = max(1, round(fps / scans_per_second))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise ValueError("Cannot determine the video frame count.")

        if timestamps:
            indexes = sorted({round(seconds * fps) for seconds in timestamps})
            if indexes[-1] >= frame_count:
                raise ValueError("A requested timestamp is outside the video.")
        else:
            indexes = range(0, frame_count, stride)

        for frame_index in indexes:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                continue
            ok, frame = capture.read()
            if ok:
                yield frame_index, frame_index / fps, frame
    finally:
        capture.release()


def inspect_media(path, engine, args, cv2):
    codes = {}
    frames_scanned = 0
    for frame_index, seconds, frame in sample_frames(path, args.fps, args.at, cv2):
        crop_x = crop_y = 0
        if args.roi:
            x, y, width, height = args.roi
            crop_x, crop_y = x, y
            if x + width > frame.shape[1] or y + height > frame.shape[0]:
                raise ValueError("The crop is outside the image or video frame.")
            frame = frame[y : y + height, x : x + width]
        crop_height, crop_width = frame.shape[:2]
        if args.scale != 1:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
        scale_x = frame.shape[1] / crop_width
        scale_y = frame.shape[0] / crop_height
        frames_scanned += 1
        result = engine(frame)
        for code, (score, raw_text, bounds) in frame_candidates(list(text_lines(result, args.min_score))).items():
            expected = check_digit(code[:10])
            observed = int(code[-1])
            info = codes.setdefault(
                code,
                {
                    "container_code": code,
                    "expected_check_digit": expected,
                    "observed_check_digit": observed,
                    "check_digit_valid": expected == observed,
                    "equipment_category_valid": code[3] in CATEGORIES,
                    "samples": 0,
                    "best_evidence": None,
                },
            )
            info["samples"] += 1
            if info["best_evidence"] is None or score > info["best_evidence"]["ocr_confidence"]:
                left, top, right, bottom = bounds
                info["best_evidence"] = {
                    "bbox": [
                        round(crop_x + left / scale_x, 2),
                        round(crop_y + top / scale_y, 2),
                        round(crop_x + right / scale_x, 2),
                        round(crop_y + bottom / scale_y, 2),
                    ],
                    "time_seconds": round(seconds, 3),
                    "frame_index": frame_index,
                    "ocr_confidence": score,
                    "ocr_text": raw_text,
                }

    if frames_scanned == 0:
        raise ValueError("The file opened but no frames could be read.")

    candidates = sorted(
        codes.values(),
        key=lambda item: (-item["samples"], -item["best_evidence"]["ocr_confidence"], item["container_code"]),
    )
    valid = [item for item in candidates if item["check_digit_valid"] and item["equipment_category_valid"]]
    if len(valid) == 1:
        status = "valid_candidate"
    elif len(valid) > 1:
        status = "multiple_valid_candidates"
    else:
        status = "needs_review" if candidates else "no_candidate"

    return {
        "source": path.name,
        "frames_scanned": frames_scanned,
        "status": status,
        "container_code": valid[0]["container_code"] if len(valid) == 1 else None,
        "candidates": candidates,
    }


def save_result(destination, payload):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        except Exception:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Read and validate ISO 6346 codes from local video or images.")
    parser.add_argument("media", type=Path, nargs="*", help="Defaults to supported files in the input folder.")
    parser.add_argument("--fps", type=float, default=2, help="Frames to scan each second of video (default: 2).")
    parser.add_argument("--min-score", type=float, default=0.5, help="Minimum OCR line confidence (default: 0.5).")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="Optional rectangular crop in pixels.")
    parser.add_argument("--scale", type=float, default=1, help="Rescale the input to OCR after cropping (default: 1).")
    parser.add_argument("--at", type=float, nargs="+", metavar="SECONDS", help="Scan only the specified video timestamps.")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "ocr_results.json")
    args = parser.parse_args()

    if not 0 < args.fps <= 120 or not 0 <= args.min_score <= 1 or not 1 <= args.scale <= 4:
        parser.error("Use 0 < --fps <= 120, 0 <= --min-score <= 1 and 1 <= --scale <= 4.")
    if args.at and any(not math.isfinite(seconds) or seconds < 0 for seconds in args.at):
        parser.error("--at expects finite, nonnegative times in seconds.")
    if args.roi and (min(args.roi[:2]) < 0 or min(args.roi[2:]) <= 0):
        parser.error("The crop needs nonnegative X and Y and positive W and H.")

    paths = args.media or sorted(
        path for path in (PROJECT / "input").glob("*") if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS
    )
    if not paths:
        parser.error("Put an MP4 or JPG/PNG in input, or pass its path explicitly.")
    if any(not path.is_file() or path.suffix.lower() not in MEDIA_EXTENSIONS for path in paths):
        parser.error("Every input must be an existing supported video or image file.")
    if args.output.suffix.lower() != ".json":
        parser.error("--output must be a JSON file.")
    if any(path.resolve() == args.output.resolve() for path in paths):
        parser.error("The output cannot overwrite an input.")

    import cv2
    from rapidocr import RapidOCR

    cv2.setNumThreads(1)
    engine = RapidOCR(
        params={
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": True,
        }
    )
    reports = []
    for path in paths:
        print(f"Scanning {path.name}...", flush=True)
        try:
            report = inspect_media(path, engine, args, cv2)
        except (OSError, ValueError, cv2.error) as exception:
            report = {"source": path.name, "status": "error", "message": str(exception)}
        reports.append(report)
        print(f"  {report['status']} {report.get('container_code') or ''}".rstrip(), flush=True)

    save_result(args.output, {"schema_version": 1, "sources": reports})
    print(f"Saved {args.output}")
    return int(any(report["status"] == "error" for report in reports))


if __name__ == "__main__":
    sys.exit(main())
