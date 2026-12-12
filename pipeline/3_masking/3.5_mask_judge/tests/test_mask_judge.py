"""Node 3.5: a side grows by exactly what is asked, the cube stays in TRELLIS.2's space, a cube grows around its object.

    cd pipeline/3_masking/3.5_mask_judge/tests && python -m unittest discover -s .
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import mask_judge as mj  # noqa: E402
import cube_area  # noqa: E402


class Grow(unittest.TestCase):
    def setUp(self):
        self.box = {"centre": [0, 0, 0], "size": [1, 1, 1], "turn": [0, 0, 0]}
        self.vertices = np.array([[-1, -1, -1], [1, 1, 1]], float)

    def test_one_side_moves(self):
        up = mj.grow_side(self.box, [0, 1, 0], amount=0.4)
        self.assertEqual(up["size"], [1, 1.4, 1])
        self.assertAlmostEqual(up["centre"][1], 0.2)  # the floor stays where it was
        left = mj.grow_side(self.box, [-1, 0, 0])  # a quarter by default
        self.assertEqual(left["size"], [1.25, 1, 1])
        self.assertAlmostEqual(left["centre"][0], -0.125)

    def test_turned_cube(self):
        turned = dict(self.box, turn=[0, 90, 0])  # its own x now points along the model's -z
        grown = mj.grow_side(turned, [0, 0, 1], amount=0.5)
        self.assertEqual(sorted(grown["size"]), [1, 1, 1.5])

    def test_inside_the_space(self):
        low = {"centre": [0, -0.9, 0], "size": [1, 0.6, 1], "turn": [0, 0, 0]}  # reaches below the model
        cut = mj.inside_space(low, self.vertices)
        self.assertAlmostEqual(cut["centre"][1] - cut["size"][1] / 2, -1.0)
        roomy = mj.inside_space({"centre": [0, 1.1, 0], "size": [1, 0.6, 1]}, self.vertices, room=0.2)
        self.assertLessEqual(roomy["centre"][1] + roomy["size"][1] / 2, 1.0 + 0.2 * 2 + 1e-9)

    def test_around_its_object(self):
        piece = np.array([[0.4, 0.4, 0.4], [0.9, 0.9, 0.9]])
        grown = mj.around(self.box, piece, self.vertices)
        self.assertTrue(cube_area.inside_box(piece, cube_area.corners_of(grown)).all())
        self.assertTrue(cube_area.inside_box(np.array([[-0.49, -0.49, -0.49]]), cube_area.corners_of(grown)).all())



class Limit(unittest.TestCase):
    def test_a_cut_cube_does_not_grow_past_its_cut(self):  # Furia's cape cube grew to the front again (Nov 30)
        box = {"centre": [0, 1, -0.3], "size": [2, 2, 0.6], "turn": [0, 0, 0], "limit": {"axis": 2, "high": 0.0}}
        grown = mj.grow_side(box, np.array([0, 0, 1.0]), amount=0.66)
        self.assertGreater(grown["centre"][2] + grown["size"][2] / 2, 0.3)
        kept = mj.within_limit(grown)
        self.assertAlmostEqual(kept["centre"][2] + kept["size"][2] / 2, 0.0)
        self.assertAlmostEqual(kept["centre"][2] - kept["size"][2] / 2, -0.6)

    def test_two_limits(self):
        box = {"centre": [0, 1, 0], "size": [2, 2, 2], "turn": [0, 0, 0],
               "limit": [{"axis": 2, "high": 0.0}, {"axis": 1, "high": 1.5}]}
        kept = mj.within_limit(box)
        self.assertAlmostEqual(kept["centre"][2] + kept["size"][2] / 2, 0.0)
        self.assertAlmostEqual(kept["centre"][1] + kept["size"][1] / 2, 1.5)

    def test_no_limit_no_change(self):
        box = {"centre": [0, 1, 0], "size": [1, 1, 1], "turn": [0, 0, 0]}
        self.assertIs(mj.within_limit(box), box)


if __name__ == "__main__":
    unittest.main()
