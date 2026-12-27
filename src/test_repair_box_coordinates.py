import unittest

import numpy as np

from repair_box_coordinates import TileGeometry, network_to_tile, tile_to_mask


class RepairCoordinatesTests(unittest.TestCase):
    def test_rectangular_letterbox_padding(self):
        geometry = TileGeometry((512,512),(1,1),(16,16))
        tile = network_to_tile([[26,36,46,66,.7]],geometry)
        self.assertEqual(tile_to_mask(tile,(200,500),(512,512),(2048,2048)),[[210,520,230,550,.7]])

    def test_no_padding(self):
        boxes = [[10,20,30,50,.7]]
        self.assertEqual(network_to_tile(boxes,TileGeometry((512,512),(1,1),(0,0))),boxes)
        self.assertEqual(tile_to_mask(boxes,(200,500),(512,512),(2048,2048)),[[210,520,230,550,.7]])

    def test_asymmetric_scale_and_padding(self):
        matrix = [[9,52,19,112,.7]]
        geometry = TileGeometry((160,320),(2,.5),(4,12))
        self.assertEqual(network_to_tile(matrix,geometry),[[10,20,30,50,.7]])
        self.assertEqual(matrix,[[9,52,19,112,.7]])

    def test_boundary_clips_before_offset(self):
        geometry = TileGeometry((100,200),(2,2),(4,8))
        tile = network_to_tile([[0,0,500,600,.7]],geometry)
        self.assertEqual(tile_to_mask(tile,(1848,1948),(100,200),(2048,2048)),[[1848,1948,2048,2048,.7]])
        with self.assertRaises(ValueError):
            tile_to_mask(tile,(1849,1948),(100,200),(2048,2048))

    def test_predictor_and_validator_share_part_to_mask_step(self):
        original = [[2,6,9,16,.8]]
        batch = {"ori_shape":(80,172),"ratio_pad":((.5,.5),(21,24))}
        network = [[22,27,25.5,32,.8]]
        projected = network_to_tile(network,TileGeometry.from_validator(batch))
        np.testing.assert_array_equal(tile_to_mask(original,(2,3),(80,172),(2048,2048)),
                                      tile_to_mask(projected,(2,3),(80,172),(2048,2048)))

    def test_empty_and_invalid(self):
        self.assertEqual(network_to_tile([],TileGeometry((25,30),(1,1),(0,0))),[])
        with self.assertRaises(ValueError):
            network_to_tile([[1,2,3,4,.8]],TileGeometry((25,30),(0,1),(0,0)))


if __name__=="__main__":
    unittest.main()
