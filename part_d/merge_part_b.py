import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from read_container import PROJECT, save_result


CAMERAS = {
    "cam_left": ("left_002.mp4", "left"),
    "cam_right": ("right_008.mp4", "right"),
    "cam_rear": ("behind_003.mp4", "rear"),
    "cam_top": ("top_004.mp4", "top"),
}
SEVERITIES = {"LOW", "MEDIUM", "CRITICAL"}


def rectangle(values):
    if not isinstance(values, list) or len(values) != 4:
        return None
    if not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        return None
    x1, y1, x2, y2 = values
    return values if x1 < x2 and y1 < y2 else None


def contains(outer, inner):
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def load_camera_frames(part_b_directory):
    frames = {}
    for camera, (source_name, face) in CAMERAS.items():
        path = part_b_directory / f"{camera}_results.jsonl"
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    frame_index = row["frame_index"]
                    key = (source_name, frame_index)
                    boxes = row["containers"]
                    if (row["camera_id"] != camera or row["face"] != face or key in frames
                            or type(frame_index) is not int or frame_index < 0 or not isinstance(boxes, list)):
                        raise ValueError("Incorrect camera, invalid frame or repeated frame.")
                    frames[key] = (face, boxes)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path.name}:{line_number}: {error}") from error
    return frames


def merge_observations(ocr, frames):
    pending = defaultdict(list)
    unmatched = []
    for report in ocr["sources"]:
        source = report["source"]
        for candidate in report.get("candidates", []):
            evidence = candidate.get("best_evidence") or {}
            frame_index = evidence.get("frame_index")
            code = candidate["container_code"]
            ref = {"source": source, "frame_index": frame_index, "container_code": code}
            frame = frames.get((source, frame_index))
            text_box = rectangle(evidence.get("bbox"))
            if frame is None:
                unmatched.append({**ref, "reason": "no_matching_frame"})
                continue
            if text_box is None:
                unmatched.append({**ref, "reason": "missing_ocr_bbox"})
                continue

            face, containers = frame
            matches = []
            for index, container in enumerate(containers):
                bbox = rectangle(container.get("bbox"))
                if bbox is not None and contains(bbox, text_box):
                    matches.append((index, container))
            if len(matches) != 1:
                reason = "ambiguous_container" if matches else "ocr_outside_container"
                unmatched.append({**ref, "reason": reason})
                continue

            index, container = matches[0]
            severity = container.get("severity")
            ratio = container.get("total_damage_ratio_pct")
            if (severity not in SEVERITIES or type(ratio) not in (int, float)
                    or not math.isfinite(ratio) or not 0 <= ratio <= 100):
                unmatched.append({**ref, "reason": "invalid_damage_summary"})
                continue
            damages = sorted({
                damage["type"] for damage in container.get("damages", [])
                if isinstance(damage.get("type"), str)
            })
            pending[(source, frame_index, index)].append({
                **ref,
                "time_seconds": evidence["time_seconds"],
                "face": face,
                "damage_types": damages,
                "damage_ratio_pct": ratio,
                "severity": severity,
            })

    by_code = defaultdict(list)
    for observations in pending.values():
        if len({item["container_code"] for item in observations}) != 1:
            unmatched.extend({
                "source": item["source"],
                "frame_index": item["frame_index"],
                "container_code": item["container_code"],
                "reason": "multiple_codes_in_same_detection",
            } for item in observations)
            continue
        item = observations[0]
        by_code[item["container_code"]].append(item)
    return {"by_code": dict(by_code), "unmatched": unmatched}


def main():
    parser = argparse.ArgumentParser(description="Match OCR observations with Part B damage in the same video frame.")
    parser.add_argument("--ocr", type=Path, default=PROJECT / "results" / "ocr_results.json")
    parser.add_argument("--part-b", type=Path, default=PROJECT / "part_b")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "ocr_part_b.json")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.resolve() == args.ocr.resolve():
        parser.error("Use a separate JSON file for --output.")

    ocr = json.loads(args.ocr.read_text(encoding="utf-8-sig"))
    if ocr.get("schema_version") != 1 or not isinstance(ocr.get("sources"), list):
        parser.error("Invalid OCR report schema.")
    ocr["part_b"] = merge_observations(ocr, load_camera_frames(args.part_b))
    save_result(args.output, ocr)
    print(f"Saved {args.output}")
    print(f"Matched {len(ocr['part_b']['by_code'])} codes; "
          f"{len(ocr['part_b']['unmatched'])} unmatched OCR observations.")


if __name__ == "__main__":
    main()
