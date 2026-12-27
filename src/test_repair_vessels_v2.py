"""Eğri ve güvenlik kontrolleri için küçük, kontrollü birim testleri."""

import unittest

import numpy as np

from repair_vessels_v2 import adaptive_width, geometry, paths, repair_vessels
from test_repair_vessels import fixture


class V2Tests(unittest.TestCase):
    def test_bezier_endpoints_and_tangent_follow_the_vessels(self):
        start, finish = np.array([15.,30.]), np.array([37.,30.])
        first, last = np.array([.8,-.6]), np.array([-.8,-.6])
        for _, path in list(paths(start, finish, first, last))[1:]:
            np.testing.assert_array_equal(path[0],start)
            np.testing.assert_array_equal(path[-1],finish)
            for step, tangent in ((path[1]-path[0],first),(path[-2]-path[-1],last)):
                self.assertGreater(step @ tangent / np.linalg.norm(step),.99)
            self.assertIsNotNone(geometry(path,np.array([1.,0.]),22.))

    def test_geometry_rejects_looping_path(self):
        self.assertIsNone(geometry(np.array([[2.,4.],[4.,4.],[3.,5.],[7.,4.]]),np.array([1.,0.]),5.))

    def test_width_shrinks_without_lateral_support(self):
        shape = (50,60)
        mask = np.zeros(shape,bool)
        line = np.column_stack((np.arange(15,45),np.full(30,25)))
        normal = np.tile((0.,1.),(30,1))
        radii, flank = np.full(30,6.), np.full(30,150.)
        wide = np.full(shape,150,np.uint8)
        wide[20:31,:] = 65
        narrow = np.full_like(wide,150)
        narrow[25,:] = 65
        a, _ = adaptive_width(mask,wide,line,normal,radii,flank,70.,.82)
        b, _ = adaptive_width(mask,narrow,line,normal,radii,flank,70.,.82)
        self.assertLess(b.sum(),a.sum())
        self.assertTrue(b[25,15:45].all())

    def test_no_box_and_flat_image_preserve_mask(self):
        photo, mask = fixture()
        after, events = repair_vessels(photo,mask,[])
        np.testing.assert_array_equal(after,mask)
        self.assertEqual(events,[])
        after, events = repair_vessels(np.full_like(photo,130),mask,[[58,60,70,68,.9]])
        self.assertFalse(events[0]["kabul"])
        np.testing.assert_array_equal(after,mask)

    def test_accepted_bridge_preserves_existing_foreground(self):
        photo, mask = fixture()
        after, events = repair_vessels(photo,mask,[[58,60,70,68,.9]])
        self.assertTrue(events[0]["kabul"],events)
        self.assertTrue(after[mask].all())
        self.assertTrue(after[64,58:70].all())

    def test_extra_vessel_blocks_direct_bridge(self):
        photo, mask = fixture()
        mask[58:72,64] = True
        blocked, trace = repair_vessels(photo,mask,[[58,60,70,68,.9]])
        self.assertFalse(trace[0]["kabul"],trace)
        self.assertTrue(any(a["durum"] == "ucuncu_damar_veya_eksik_temas" for a in trace[0]["adaylar"]))
        np.testing.assert_array_equal(blocked,mask)

    def test_similar_safe_alternatives_trigger_rejection(self):
        photo, mask = fixture(two=True)
        after, audit = repair_vessels(photo, mask, [[58,51,70,79,.9]])
        self.assertEqual(audit[0]["neden"], "benzer_guvenli_adaylar", audit)
        np.testing.assert_array_equal(after, mask)


if __name__=="__main__":
    unittest.main()
