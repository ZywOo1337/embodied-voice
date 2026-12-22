"""Exploratory offline color components projected onto a draft board grid.

This is a development diagnostic for the observed blocks, not a trained or
calibrated detector. It opens no camera and sends no robot commands. It needs
the local Python environment's OpenCV and NumPy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_voice.board_calibration import BoardCalibration, map_detections


# Chosen after inspection of an earlier image of this same setup. These are
# exploratory HSV intervals, not independent test-set or probability labels.
THRESHOLDS = {
    "blue": ([95, 80, 50], [135, 255, 255]),
    "yellow": ([15, 80, 50], [40, 255, 255]),
}


def inspect(image_path, calibration_path, output_dir):
    image_path, calibration_path, output_dir = map(Path, (image_path, calibration_path, output_dir))
    if output_dir.exists():
        raise ValueError("output_directory_already_exists")
    raw = image_path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("image_not_decodable")
    metadata = json.loads(calibration_path.read_text(encoding="utf-8"))
    height, width = image.shape[:2]
    if (metadata["image_width"], metadata["image_height"]) != (width, height):
        raise ValueError("calibration_image_dimensions_mismatch")
    board = BoardCalibration(width, height, tuple(tuple(p) for p in metadata["corners_image_pixels"]),
                             cuts=tuple(metadata["grid_cuts"]))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidates = []
    components = []
    for color, (low, high) in THRESHOLDS.items():
        mask = cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = [int(v) for v in stats[index]]
            if area < 200 or area > 12000 or w < 10 or h < 10:
                continue
            candidate_id = f"{color}_component_{len(components)+1}"
            fill_fraction = area / (w*h)
            candidates.append({"id": candidate_id, "color": color,
                               "bbox": [x, y, x+w, y+h], "confidence": fill_fraction})
            components.append({"id": candidate_id, "color": color, "bbox": [x, y, x+w, y+h],
                               "pixels": area, "component_centroid": [float(v) for v in centroids[index]],
                               "fill_fraction_not_probability": fill_fraction})
    projection = map_detections(board, candidates)
    preview = image.copy()
    for t in (0, *board.cuts, 1):
        for ends in (((t, 0), (t, 1)), ((0, t), (1, t))):
            p, q = (tuple(int(round(v)) for v in board.board_to_image(*point)) for point in ends)
            cv2.line(preview, p, q, (0, 255, 0), 2, cv2.LINE_AA)
    for item in projection["detections"]:
        x1, y1, x2, y2 = (int(v) for v in item["bbox"])
        if item["cell"] is None:
            continue
        color = (255, 140, 0) if item["color"] == "blue" else (0, 220, 255)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
        text = f"{item['color']} {item['cell']}" + (" ?" if item["reasons"] else "")
        cv2.putText(preview, text, (x1, max(14, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
    output_dir.mkdir(parents=True, exist_ok=False)
    png = output_dir / "color_candidates.png"
    ok, encoded = cv2.imencode('.png', preview)
    if not ok:
        raise RuntimeError("png_encoding_failed")
    png.write_bytes(encoded.tobytes())
    sha = hashlib.sha256(raw).hexdigest()
    report = {
        "schema": "exploratory_color_candidates_v1", "source_image": str(image_path.resolve()),
        "source_image_sha256": sha, "calibration_source": str(calibration_path.resolve()),
        "calibration_source_image_sha256": metadata["image_sha256"],
        "draft_transferred_to_different_frame": sha != metadata["image_sha256"],
        "visual_calibration_verified": False, "physical_calibration_verified": False,
        "physical_object_binding_verified": False, "physical_execution_ready": False,
        "camera_opened": False, "robot_command_sent": False,
        "thresholds_hsv_opencv": THRESHOLDS,
        "threshold_provenance": "chosen_after_inspecting_previous_image_same_room_and_pieces",
        "component_min_pixels": 200, "component_max_pixels": 12000,
        "component_confidence_field": "mask_fill_fraction_not_calibrated_probability",
        "components": components, "projection": projection,
        "scope": "exploratory_color_components_not_verified_detection_or_empty_cell_proof",
        "preview": str(png.resolve()), "opencv_version": cv2.__version__,
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    report = inspect(args.image, args.calibration, args.output_dir)
    print(json.dumps({"report": str(Path(args.output_dir) / "report.json"),
                      "components": len(report["components"]),
                      "inside_board": [{"color": d["color"], "cell": d["cell"], "reasons": d["reasons"]}
                                       for d in report["projection"]["detections"] if d["cell"]],
                      "empty_cells_inferred": False, "robot_command_sent": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
