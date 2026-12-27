"""Ağırlık prototipini ve pilot yardımcılarını küçük kontrollü dizilerle sınar."""

import unittest

import numpy as np

from analyze_structural_impact import PAIR_KEYS, component_labels, impact
from compute_structural_weight import fixed_impact, structural_weight
from prepare_yolo_gap_pilot import crop_origin, encode_channels, make_split, removal_box, yolo_box


class WeightTests(unittest.TestCase):
    def test_fixed_cohort_preserves_denominator_and_result_for_nested_gaps(self):
        reference = np.zeros((7, 13), dtype=bool)
        reference[3, 1:12] = True
        small, large = reference.copy(), reference.copy()
        small[3, 5] = False
        large[3, 4:7] = False
        exclusion = reference & ~large
        junctions = np.empty((0, 2), dtype=int)
        labels = component_labels(reference)
        args = (reference, reference, junctions, [5, 3], labels)
        previous = [impact(args[0], mask, *args[1:]) for mask in (small, large)]
        fixed = [fixed_impact(args[0], mask, *args[1:], exclusion) for mask in (small, large)]
        for key in PAIR_KEYS:
            self.assertNotEqual(previous[0][key]["payda"], previous[1][key]["payda"])
            self.assertEqual(fixed[0][key], fixed[1][key])
            self.assertEqual(28, fixed[0][key]["payda"])
            self.assertEqual(15, fixed[0][key]["kayip"])
        self.assertEqual((15 / 28, 1 + 2 * (15 / 28)), structural_weight(fixed[0]))
        self.assertIsNone(fixed[0]["dallanma_64"]["oran"])

    def test_weight_bounds_and_missing_values(self):
        for value, expected in ((0, (0, 1)), (1, (1, 3)), (None, (None, None))):
            scores = {key: {"oran": value} for key in PAIR_KEYS}
            self.assertEqual(expected, structural_weight(scores))
        invalid = {key: {"oran": 1.1} for key in PAIR_KEYS}
        with self.assertRaises(ValueError):
            structural_weight(invalid)

    def test_change_outside_planned_cut_is_rejected(self):
        reference = np.ones((3, 3), dtype=bool)
        damaged = reference.copy()
        damaged[1, 1] = False
        with self.assertRaises(ValueError):
            fixed_impact(reference, damaged, reference, np.empty((0, 2), dtype=int),
                         [1, 1], component_labels(reference), np.zeros_like(reference))


class PilotTests(unittest.TestCase):
    def test_split_is_repeatable_and_groups_duplicate_sources(self):
        hashes = dict(a="same", b="same", c="c", d="d", e="e", f="f")
        first = make_split(hashes, np.random.default_rng(42), 2, ("a",))
        second = make_split(hashes, np.random.default_rng(42), 2, ("a",))
        self.assertEqual(first, second)
        self.assertEqual(2, len(first["val"]))
        self.assertTrue({"a", "b"} <= set(first["train"]))
        self.assertFalse(set(first["train"]) & set(first["val"]))

    def test_half_open_box_preserves_edge_pixels(self):
        removed = np.zeros((512, 512), dtype=bool)
        removed[510:, 509:] = True
        self.assertEqual((509, 510, 512, 512), removal_box(removed))
        self.assertEqual((510.5 / 512, 511 / 512, 3 / 512, 2 / 512),
                         yolo_box(removal_box(removed)))
        with self.assertRaises(ValueError):
            removal_box(np.zeros_like(removed))

    def test_crop_keeps_gap_away_from_edges_with_varied_offsets(self):
        rng = np.random.default_rng(42)
        offsets = [crop_origin((900, 750), (2048, 2048), rng) for _ in range(12)]
        self.assertGreater(len(set(offsets)), 1)
        for x, y in offsets:
            self.assertTrue(48 <= 750 - x <= 463)
            self.assertTrue(48 <= 900 - y <= 463)

    def test_rgb_channel_semantics(self):
        photo = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
        mask = np.array([[True, False]])
        np.testing.assert_array_equal(encode_channels(photo, mask), [[[0, 76, 255], [255, 150, 0]]])


if __name__ == "__main__":
    unittest.main()
