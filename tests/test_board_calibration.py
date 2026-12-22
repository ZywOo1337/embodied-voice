import math
import unittest

from embodied_voice.board_calibration import BoardCalibration, map_detections


class BoardCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.rect = BoardCalibration(400, 400, ((20,20), (320,20), (320,320), (20,320)))

    def test_perspective_round_trip_and_all_nine_cells(self):
        c = BoardCalibration(640, 480, ((234,273), (386,273), (402,445), (211,445)))
        for row in range(1,4):
            for col in range(1,4):
                uv = ((col-.5)/3, (row-.5)/3)
                xy = c.board_to_image(*uv)
                found = c.image_to_board(*xy)
                self.assertAlmostEqual(found[0], uv[0], places=8)
                self.assertAlmostEqual(found[1], uv[1], places=8)
                self.assertEqual(c.cell_at(*xy)["cell"], f"r{row}c{col}")

    def test_invalid_corners_do_not_silently_calibrate(self):
        invalid = [
            ((20,20), (320,20), (320,20), (20,320)),
            ((20,20), (320,320), (320,20), (20,320)),
            ((20,20), (320,20), (100,100), (20,320)),
            ((20,20), (320,20), (321,20), (20,20.0001)),
            ((20,20), (400,20), (320,320), (20,320)),
            ((20,20), (320,20), (320,math.nan), (20,320)),
        ]
        for corners in invalid:
            with self.subTest(corners=corners), self.assertRaises(ValueError):
                BoardCalibration(400, 400, corners)

    def test_boundaries_and_outside_points_are_not_a_cell(self):
        for x, reason in ((20, "near_boundary"), (120, "near_boundary"),
                          (220, "near_boundary"), (320, "near_boundary"),
                          (19, "outside_board")):
            with self.subTest(x=x):
                result = self.rect.cell_at(x, 70)
                self.assertIsNone(result["cell"])
                self.assertEqual(result["reason"], reason)

    def test_absent_detections_do_not_establish_empty_board(self):
        result = map_detections(self.rect, [])
        self.assertTrue(all(cell["state"] == "unknown" for cell in result["cells"].values()))
        self.assertFalse(result["empty_cells_inferred"])
        self.assertFalse(result["physical_calibration_verified"])
        self.assertFalse(result["physical_object_binding_verified"])
        self.assertFalse(result["robot_command_sent"])

    def test_unique_detection_is_only_a_visual_candidate(self):
        result = map_detections(self.rect, [
            {"id":"b", "color":"blue", "bbox":[55,55,85,85], "confidence":0.7},
            {"id":"y", "color":"yellow", "bbox":[255,255,285,285], "confidence":0.8},
        ])
        self.assertEqual(result["cells"]["r1c1"]["state"], "detected")
        self.assertEqual(result["cells"]["r1c1"]["color"], "blue")
        self.assertEqual(result["cells"]["r3c3"]["color"], "yellow")
        self.assertEqual(result["cells"]["r2c2"]["state"], "unknown")
        self.assertFalse(result["visual_calibration_verified"])

    def test_multiple_colors_and_overlapping_boxes_remain_unknown(self):
        result = map_detections(self.rect, [
            {"id":"a", "color":"blue", "bbox":[50,50,90,90], "confidence":0.8},
            {"id":"b", "color":"yellow", "bbox":[65,65,95,95], "confidence":0.9},
        ])
        self.assertEqual(result["cells"]["r1c1"]["state"], "unknown")
        for detection in result["detections"]:
            self.assertIn("overlapping_detection_boxes", detection["reasons"])
            self.assertIn("multiple_detections_in_one_cell", detection["reasons"])

    def test_crossing_box_does_not_produce_a_detected_cell(self):
        result = map_detections(self.rect, [
            {"id":"a", "color":"blue", "bbox":[90,50,140,90], "confidence":0.8},
        ], boundary_margin=0)
        self.assertEqual(result["cells"]["r1c1"]["state"], "unknown")
        self.assertIn("bbox_crosses_or_nears_cell_boundary", result["detections"][0]["reasons"])

    def test_bad_boxes_ids_and_confidence_are_rejected(self):
        base = {"id":"a", "color":"blue", "bbox":[55,55,85,85], "confidence":0.8}
        bad = [dict(base, bbox=[-1,0,20,20]), dict(base, bbox=[20,20,20,30]),
               dict(base, bbox=[1,1,401,2]), dict(base, bbox=[1,1,float('nan'),2]),
               dict(base, confidence=True), dict(base, confidence=1.01),
               dict(base, color="green"), dict(base, id="")]
        for detection in bad:
            with self.subTest(detection=detection), self.assertRaises(ValueError):
                map_detections(self.rect, [detection])
        with self.assertRaises(ValueError):
            map_detections(self.rect, [base, base])

    def test_custom_legacy_fraction_and_invalid_margin(self):
        c = BoardCalibration(400,400, self.rect.corners, cuts=(.35,.65))
        self.assertEqual(c.cell_at(123,70,margin=0)["cell"], "r1c1")
        with self.assertRaises(ValueError):
            map_detections(c, [], boundary_margin=.5)


if __name__ == "__main__":
    unittest.main()
