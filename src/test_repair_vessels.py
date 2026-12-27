"""Köprü kararlarını küçük kontrollü piksel dizileriyle sınar."""

import unittest

import numpy as np

from repair_vessels import Parameters, repair_vessels, touch_risk


def fixture(two=False):
    # Bu diziler yalnızca birim testlerinde kullanılır.
    mask = np.zeros((128, 128), dtype=bool)
    photo = np.full((128, 128, 3), 150, dtype=np.uint8)
    for y in ((56, 74) if two else (64,)):
        mask[y-3:y+4, 25:105] = True
        photo[y-3:y+4, 25:105, :] = 65
        mask[y-3:y+4, 58:70] = False
    return photo, mask


class RepairTests(unittest.TestCase):
    def test_preserves_existing_vessels_and_connects_tips(self):
        photo, mask = fixture()
        repaired, log = repair_vessels(photo, mask, [[58, 60, 70, 68, .9]])
        self.assertTrue(log[0]["kabul"], log)
        self.assertTrue(np.all(repaired[mask]))
        self.assertTrue(repaired[64, 58:70].all())
        self.assertFalse(mask[64, 58:70].any())

    def test_no_prediction_leaves_mask_unchanged(self):
        photo, mask = fixture()
        result, events = repair_vessels(photo, mask, [])
        np.testing.assert_array_equal(result, mask)
        self.assertEqual(events, [])

    def test_missing_endpoints_and_low_evidence_reject(self):
        photo, mask = fixture()
        result, events = repair_vessels(photo, mask, [[5, 5, 10, 10, .8]])
        self.assertFalse(events[0]["kabul"])
        np.testing.assert_array_equal(result, mask)
        result, events = repair_vessels(np.full_like(photo, 120), mask, [[58, 60, 70, 68, .8]])
        self.assertFalse(events[0]["kabul"])
        self.assertTrue(any(d["durum"] == "goruntu_kaniti_yetersiz" for d in events[0]["adaylar"]))
        np.testing.assert_array_equal(result, mask)

    def test_image_boundary_cannot_wrap(self):
        photo, mask = fixture()
        narrow, green = mask[:, 45:], photo[:, 45:]
        result, events = repair_vessels(green, narrow, [[0, 60, 25, 68, .8]])
        self.assertEqual(result.shape, narrow.shape)
        self.assertTrue(np.all(result[narrow]))
        self.assertFalse(result[:, -1].any())
        for decision in events:
            for candidate in decision["adaylar"]:
                for x, y in candidate["uclar_xy"]:
                    self.assertTrue(0 <= x < narrow.shape[1] and 0 <= y < narrow.shape[0])

    def test_third_component_is_forbidden(self):
        labels = np.zeros((30, 30), dtype=np.int32)
        labels[15, 2:8] = 1
        labels[15, 23:28] = 2
        labels[13:15, 15] = 3
        bridge = np.zeros_like(labels, dtype=bool)
        bridge[15, 8:23] = True
        result = touch_risk(bridge, labels, np.array([7, 15]), np.array([23, 15]), 2, 2)
        self.assertEqual(result, "ucuncu_damar_veya_eksik_temas")

    def test_equally_good_realistic_geometry_is_rejected(self):
        photo, mask = fixture(two=True)
        result, events = repair_vessels(photo, mask, [[58, 51, 70, 79, .9]],
                                        Parameters(confidence=.60, ambiguity=.12))
        self.assertEqual(events[0]["neden"], "benzer_guvenli_adaylar", events)
        np.testing.assert_array_equal(result, mask)


if __name__ == "__main__":
    unittest.main()
