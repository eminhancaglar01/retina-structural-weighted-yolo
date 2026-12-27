"""Bağlantı ölçütlerini küçük kontrollü diziler üzerinde sınar."""

import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np

import analyze_structural_impact as impact


class StructuralImpactTests(unittest.TestCase):
    def test_pair_counts_match_brute_force(self):
        ref = np.array([1, 1, 1, 1, 1, 2, 2, 3])
        cut = np.array([1, 1, 2, 2, 2, 3, 3, 4])
        pairs = [(i, j) for i, j in combinations(range(len(ref)), 2) if ref[i] == ref[j]]
        expected_lost = sum(cut[i] != cut[j] for i, j in pairs)
        result = impact.pair_loss(ref, cut)
        self.assertEqual(len(pairs), result["payda"])
        self.assertEqual(expected_lost, result["kayip"])
        self.assertEqual(expected_lost / len(pairs), result["oran"])

    def test_no_eligible_pairs_is_undefined(self):
        result = impact.pair_loss(np.array([1, 2]), np.array([1, 2]))
        self.assertIsNone(result["oran"])
        self.assertEqual("uygun_cift_yok", result["durum"])

    def test_branch_counts_exclude_self_and_disconnected_reference(self):
        ref = np.array([1, 1, 1, 1, 2, 2])
        cut = np.array([1, 1, 2, 2, 3, 3])
        result = impact.branch_loss(ref, cut, np.array([1, 2]), np.array([1, 3]), 2)
        self.assertEqual((2, 4, 0.5), (result["kayip"], result["payda"], result["oran"]))
        unchanged = impact.branch_loss(ref, ref, np.array([1]), np.array([1]), 1)
        self.assertEqual(0, unchanged["oran"])

    def test_branch_missing_cases_are_distinct(self):
        point = np.array([1])
        empty = np.array([], dtype=int)
        for ref, cut, count, status in (
            (empty, empty, 0, "referans_dallanma_adayi_yok"),
            (empty, empty, 1, "korunan_dallanma_temsilcisi_yok"),
            (point, point, 1, "uygun_dallanma_nokta_iliskisi_yok"),
        ):
            with self.subTest(status=status):
                result = impact.branch_loss(point, point, ref, cut, count)
                self.assertIsNone(result["oran"])
                self.assertEqual(status, result["durum"])

    def test_local_labels_use_paths_outside_disk(self):
        # Dairenin içindeki iki uç aşağıdan bağlanır. Silme de dışarıda gerçekleşir.
        reference = np.zeros((7, 9), dtype=bool)
        reference[1:6, 2] = reference[1:6, 6] = reference[5, 2:7] = True
        damaged = reference.copy()
        damaged[5, 4] = False
        no_junctions = np.empty((0, 2), dtype=int)
        labels = impact.component_labels(reference)
        with patch.object(impact, "RADII", (2,)):
            intact = impact.impact(reference, reference, reference, no_junctions, [4, 1], labels)
            split = impact.impact(reference, damaged, reference, no_junctions, [4, 1], labels)
        self.assertEqual(0, intact["yerel_2"]["oran"])
        self.assertEqual(1, split["yerel_2"]["oran"])
        self.assertEqual(1, split["yerel_2"]["payda"])
        self.assertEqual(66, split["global"]["payda"])
        self.assertEqual(36, split["global"]["kayip"])

    def test_disk_includes_boundary(self):
        points = np.array([[3, 4], [4, 4], [0, 0]])
        np.testing.assert_array_equal(
            impact.within_radius(points, np.array([0, 0]), 5), [True, False, True],
        )


if __name__ == "__main__":
    unittest.main()
