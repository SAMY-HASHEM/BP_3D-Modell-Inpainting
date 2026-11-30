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


class WhereWords(unittest.TestCase):  # the toaster's toast on its head, in its hand and on the floor (Nov 30)
    def test_words(self):
        self.assertEqual(cp.where_words("the slice of toast on its head"), "high")
        self.assertEqual(cp.where_words("the toast on the floor"), "low")
        self.assertIsNone(cp.where_words("feet"))

    def test_the_highest_piece_first(self):
        rng = np.random.default_rng(0)
        hand = rng.random((400, 3)) * 0.2 + [0.6, 0.8, 0]  # the bigger piece, lower
        head = rng.random((150, 3)) * 0.2 + [0, 1.8, 0]
        points = np.concatenate([hand, head])
        vertices = np.array([[-1, 0, -1], [1, 2, 1.0]])
        label, count = cp.split(points, vertices, expected=1, prefer="high")
        self.assertEqual(count, 1)
        self.assertGreater(points[label == 0][:, 1].mean(), 1.7)


class Pair(unittest.TestCase):
    def test_touching_feet_are_split_not_a_lump_taken(self):  # the toaster's boots (Nov 30)
        rng = np.random.default_rng(0)
        feet = rng.random((600, 3)) * [0.6, 0.2, 0.3] + [-0.3, 0, 0]  # one piece across the middle
        lump = rng.random((200, 3)) * 0.2 + [0.2, 0.6, -0.4]
        points = np.concatenate([feet, lump])
        vertices = np.array([[-1, 0, -1], [1, 2, 1.0]])
        label, count = cp.split(points, vertices, expected=2, region="feet")
        self.assertEqual(count, 2)
        self.assertTrue((label[600:] == -1).all())  # the lump is left out


class FeetLowest(unittest.TestCase):
    def test_a_bigger_lump_above_does_not_win(self):  # the toaster's boots, second try (Nov 30)
        rng = np.random.default_rng(1)
        feet = rng.random((300, 3)) * [0.6, 0.2, 0.3] + [-0.3, 0, 0]
        lump = rng.random((500, 3)) * 0.2 + [0.3, 0.6, -0.4]  # more voxels, higher
        points = np.concatenate([feet, lump])
        vertices = np.array([[-1, 0, -1], [1, 2, 1.0]])
        label, count = cp.split(points, vertices, expected=2, region="feet", prefer="low")
        self.assertEqual(count, 2)
        self.assertTrue((label[300:] == -1).all())


class OffCentre(unittest.TestCase):
    def test_feet_split_at_their_own_middle(self):  # the toaster: its middle is off to one side (Nov 30)
        rng = np.random.default_rng(2)
        feet = rng.random((1700, 3)) * [0.45, 0.35, 0.7] + [-0.21, 0, -0.28]
        lump = rng.random((240, 3)) * [0.6, 0.2, 0.3] + [-0.1, 0.6, -0.55]  # apart as on the real toaster
        points = np.concatenate([feet, lump])
        vertices = np.array([[-0.5, 0, -1], [2.5, 2, 1.0]])  # the model reaches far to one side
        label, count = cp.split(points, vertices, expected=2, region="feet", prefer="low")
        self.assertEqual(count, 2)
        self.assertTrue((label[1700:] == -1).all())
        self.assertGreater(min((label == 0).sum(), (label == 1).sum()), 500)  # both feet about half


class Clearer(unittest.TestCase):
    def test_tie_is_said_clearly(self):  # Furia's tie was found on her belt (Nov 30)
        self.assertEqual(cp.clearer("tie"), "necktie")
        self.assertEqual(cp.clearer("the red tie"), "the red necktie")
        self.assertEqual(cp.clearer("bow tie"), "bow tie")
        self.assertEqual(cp.clearer("necktie"), "necktie")
