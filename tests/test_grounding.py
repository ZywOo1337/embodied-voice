import unittest

from embodied_voice.grounding import ground_text
from embodied_voice.scenarios import board_scene, sorting_scene


class GroundingTests(unittest.TestCase):
    def test_missing_destination_is_not_invented(self):
        result = ground_text("把蓝色棋子放一下", board_scene())
        self.assertTrue(result.candidates[0].intent.unknown)

    def test_relative_frame_is_retained_until_clarified(self):
        result = ground_text("把蓝色棋子放到右上角", board_scene())
        self.assertEqual({c.intent.effects[0].value for c in result.candidates}, {"r1c3", "r3c1"})
        self.assertEqual(len(result.questions), 1)

    def test_explicit_frame_removes_only_frame_ambiguity(self):
        result = ground_text("按机器人视角把蓝色棋子放到右上角", board_scene())
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.candidates[0].intent.effects[0].value, "r1c3")

    def test_same_method_represents_multi_object_sorting_and_preservation(self):
        result = ground_text("把蓝色物体都放左区，黄色保持原位", sorting_scene())
        self.assertEqual(len(result.candidates), 1)
        intent = result.candidates[0].intent
        self.assertEqual(len(intent.effects), 2)
        self.assertEqual(intent.preserve, ("yellow_1",))

    def test_unknown_source_spatial_relation_is_not_silently_discarded(self):
        result = ground_text("把左边的蓝色物体放右区", sorting_scene())
        self.assertTrue(result.candidates[0].intent.unknown)

    def test_conflicting_negation_is_not_executed(self):
        result = ground_text("把蓝色都放左区，蓝色不要动", sorting_scene())
        self.assertTrue(result.candidates[0].intent.unknown)

    def test_revision_requires_new_complete_instruction(self):
        result = ground_text("不是左上，改成右上", board_scene())
        self.assertTrue(result.candidates[0].intent.unknown)

    def test_unimplemented_negative_destination_is_not_turned_into_positive(self):
        result = ground_text("不要把蓝色放到右区", sorting_scene())
        self.assertTrue(result.candidates[0].intent.unknown)

    def test_registered_region_name_does_not_rotate_with_human_view(self):
        result = ground_text("按我的视角把蓝色物体都放左区", sorting_scene())
        self.assertEqual(len(result.candidates), 1)
        self.assertTrue(all(effect.value == "left_zone" for effect in result.candidates[0].intent.effects))


if __name__ == "__main__":
    unittest.main()
