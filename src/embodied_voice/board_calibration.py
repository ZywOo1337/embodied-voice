"""Project image detections onto a draft 3x3 perspective grid.

This module knows nothing about robot coordinates or physical object identity.
A missing detection is always unknown, not evidence that a cell is empty.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field}_must_be_finite_number")
    return float(value)


def _solve(matrix, values):
    """Small partial-pivot Gaussian solve, independent of NumPy/OpenCV."""
    rows = [list(row) + [value] for row, value in zip(matrix, values)]
    n = len(rows)
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(rows[row][col]))
        if abs(rows[pivot][col]) < 1e-10:
            raise ValueError("degenerate_calibration")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [v / divisor for v in rows[col]]
        for row in range(n):
            if row == col:
                continue
            factor = rows[row][col]
            rows[row] = [a - factor * b for a, b in zip(rows[row], rows[col])]
    return tuple(row[-1] for row in rows)


def _homography(source, target):
    matrix, values = [], []
    for (x, y), (u, v) in zip(source, target):
        matrix.extend(([x, y, 1, 0, 0, 0, -u * x, -u * y],
                       [0, 0, 0, x, y, 1, -v * x, -v * y]))
        values.extend((u, v))
    return _solve(matrix, values)


def _transform(matrix, point):
    x, y = point
    a, b, c, d, e, f, g, h = matrix
    denominator = g*x + h*y + 1.0
    if abs(denominator) < 1e-10:
        raise ValueError("projection_at_infinity")
    u, v = (a*x+b*y+c)/denominator, (d*x+e*y+f)/denominator
    if not math.isfinite(u) or not math.isfinite(v):
        raise ValueError("nonfinite_projection")
    return u, v


@dataclass(frozen=True)
class BoardCalibration:
    """Image corners in top-left, top-right, bottom-right, bottom-left order."""

    width: int
    height: int
    corners: tuple[tuple[float, float], ...]
    cuts: tuple[float, float] = (1/3, 2/3)

    def __post_init__(self):
        if type(self.width) is not int or type(self.height) is not int or min(self.width, self.height) < 2:
            raise ValueError("invalid_image_size")
        if len(self.corners) != 4 or any(len(point) != 2 for point in self.corners):
            raise ValueError("four_image_corners_required")
        points = tuple((_number(p[0], "x"), _number(p[1], "y")) for p in self.corners)
        if any(not (0 <= x < self.width and 0 <= y < self.height) for x, y in points):
            raise ValueError("corner_outside_image")
        if len(set(points)) != 4:
            raise ValueError("duplicate_corners")
        normalized = tuple((x/self.width, y/self.height) for x, y in points)
        # Clockwise TL, TR, BR, BL in image coordinates; also rejects concave,
        # self-intersecting, and nearly collinear shapes.
        crosses = []
        for i in range(4):
            p, q, r = normalized[i], normalized[(i+1)%4], normalized[(i+2)%4]
            crosses.append((q[0]-p[0])*(r[1]-q[1]) - (q[1]-p[1])*(r[0]-q[0]))
        if any(cross <= 1e-6 for cross in crosses):
            raise ValueError("corners_must_be_clockwise_convex_and_non_degenerate")
        if len(self.cuts) != 2:
            raise ValueError("two_cuts_required")
        cuts = tuple(_number(x, "cut") for x in self.cuts)
        if not 0 < cuts[0] < cuts[1] < 1:
            raise ValueError("cuts_must_be_increasing_inside_board")
        square = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
        inverse = _homography(normalized, square)
        forward = _homography(square, normalized)
        # Ensure correspondence and finite denominators across this domain.
        for point, expected in zip(normalized, square):
            mapped = _transform(inverse, point)
            if max(abs(a-b) for a, b in zip(mapped, expected)) > 1e-6:
                raise ValueError("unstable_calibration")
        object.__setattr__(self, "corners", points)
        object.__setattr__(self, "cuts", cuts)
        object.__setattr__(self, "_image_to_board", inverse)
        object.__setattr__(self, "_board_to_image", forward)

    def image_to_board(self, x, y):
        return _transform(self._image_to_board, (_number(x, "x")/self.width, _number(y, "y")/self.height))

    def board_to_image(self, u, v):
        x, y = _transform(self._board_to_image, (_number(u, "u"), _number(v, "v")))
        return x*self.width, y*self.height

    def cell_at(self, x, y, *, margin=0.025):
        margin = _number(margin, "boundary_margin")
        if not 0 <= margin < min(self.cuts[0], self.cuts[1]-self.cuts[0], 1-self.cuts[1])/2:
            raise ValueError("invalid_boundary_margin")
        u, v = self.image_to_board(x, y)
        if not (0 <= u <= 1 and 0 <= v <= 1):
            return {"cell": None, "reason": "outside_board", "uv": [u, v]}
        if any(abs(value-boundary) <= margin for value in (u, v)
               for boundary in (0.0, *self.cuts, 1.0)):
            return {"cell": None, "reason": "near_boundary", "uv": [u, v]}
        col = 1 + sum(u > cut for cut in self.cuts)
        row = 1 + sum(v > cut for cut in self.cuts)
        return {"cell": f"r{row}c{col}", "reason": None, "uv": [u, v]}


def map_detections(calibration: BoardCalibration, detections, *, boundary_margin=0.025):
    """Map provided boxes conservatively; unobserved cells remain unknown.

    Each detection is {id: str, color: 'blue'|'yellow', bbox: [x1,y1,x2,y2],
    confidence: float}. Coordinates are pixels in the calibration image.
    Confidence is preserved as output, never interpreted as calibrated risk.
    """
    if not isinstance(calibration, BoardCalibration):
        raise ValueError("board_calibration_required")
    if not isinstance(detections, (list, tuple)):
        raise ValueError("detections_must_be_a_sequence")
    # Check margin even for an empty detection list.
    calibration.cell_at(*calibration.corners[0], margin=boundary_margin)
    checked = []
    ids = set()
    for item in detections:
        if not isinstance(item, dict):
            raise ValueError("detection_must_be_object")
        identity, color, bbox = item.get("id"), item.get("color"), item.get("bbox")
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError("detection_id_missing_or_duplicate")
        ids.add(identity)
        if color not in ("blue", "yellow"):
            raise ValueError("unsupported_detection_color")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("bbox_requires_four_coordinates")
        x1, y1, x2, y2 = tuple(_number(x, "bbox") for x in bbox)
        if not (0 <= x1 < x2 <= calibration.width and 0 <= y1 < y2 <= calibration.height):
            raise ValueError("invalid_bbox")
        confidence = _number(item.get("confidence"), "confidence")
        if not 0 <= confidence <= 1:
            raise ValueError("invalid_confidence")
        center = ((x1+x2)/2, (y1+y2)/2)
        mapping = calibration.cell_at(*center, margin=boundary_margin)
        box_corners = [calibration.cell_at(x, y, margin=boundary_margin) for x, y in
                       ((x1,y1), (x2,y1), (x2,y2), (x1,y2))]
        reason = mapping["reason"]
        if mapping["cell"] and any(corner["cell"] != mapping["cell"] for corner in box_corners):
            reason = "bbox_crosses_or_nears_cell_boundary"
        checked.append({"id": identity, "color": color, "bbox": [x1,y1,x2,y2],
                        "confidence": confidence, "center": list(center),
                        "cell": mapping["cell"], "uv": mapping["uv"],
                        "reasons": [reason] if reason else []})
    # Any box overlap is ambiguous, even when colors or assigned cells differ.
    for index, a in enumerate(checked):
        for b in checked[index+1:]:
            aa, bb = a["bbox"], b["bbox"]
            if min(aa[2],bb[2]) > max(aa[0],bb[0]) and min(aa[3],bb[3]) > max(aa[1],bb[1]):
                a["reasons"].append("overlapping_detection_boxes")
                b["reasons"].append("overlapping_detection_boxes")
    cells = {f"r{row}c{col}": {"state": "unknown", "color": None, "detection_ids": []}
             for row in range(1,4) for col in range(1,4)}
    for detection in checked:
        if detection["cell"]:
            cells[detection["cell"]]["detection_ids"].append(detection["id"])
    for cell_id, cell in cells.items():
        selected = [d for d in checked if d["cell"] == cell_id]
        if len(selected) == 1 and not selected[0]["reasons"]:
            cell.update(state="detected", color=selected[0]["color"])
        elif len(selected) > 1:
            for detection in selected:
                detection["reasons"].append("multiple_detections_in_one_cell")
    return {"schema": "board_detection_projection_v1", "cells": cells,
            "detections": checked, "camera_pose_verified": False,
            "visual_calibration_verified": False, "physical_calibration_verified": False,
            "physical_object_binding_verified": False, "empty_cells_inferred": False,
            "robot_command_sent": False}
