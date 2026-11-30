"""The part's height from the photos straight from the front and from behind cuts what the other photos voted in
(Furia's white shirt taken for her white trousers from the sides, Nov 30).

    cd pipeline/3_masking/3.1_points/tests && python -m unittest discover -s .
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import centre_point as cp  # noqa: E402


def straight_map(points):  # a photo 100 px high: y 0..2 from the bottom row 99 to the top row 0
    p = np.asarray(points, float)
    return np.stack([p[:, 0] * 50 + 50, 99 - p[:, 1] * 49.5, p[:, 2]], 1)


class Band(unittest.TestCase):
    def test_the_shirt_above_the_belt_drops_out(self):
        points = np.stack([np.zeros(21), np.linspace(0, 2, 21), np.zeros(21)], 1)  # trousers 0..0.75, shirt above
        front = np.zeros((100, 100), bool)
        front[int(99 - 0.75 * 49.5):, 30:70] = True  # straight from the front: only below the belt
        side = np.ones((100, 100), bool)  # from the side: everything
        kept = cp.in_straight_band(points, [front, side], [straight_map, straight_map], [(0, 0), (90, 0)], lambda *a: None)
        self.assertLessEqual(kept[:, 1].max(), 0.75 + 0.1)
        self.assertEqual(kept[:, 1].min(), 0)

    def test_not_seen_straight_nothing_cut(self):
        points = np.random.default_rng(0).random((10, 3))
        kept = cp.in_straight_band(points, [None, np.ones((100, 100), bool)], [straight_map] * 2, [(0, 0), (90, 0)])
        self.assertEqual(len(kept), 10)


if __name__ == "__main__":
    unittest.main()
