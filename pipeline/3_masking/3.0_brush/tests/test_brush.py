"""Node 3.0 brush: colours painted in order, the cubes around the painted pieces, the mask (red and yellow and the
empty space in the cubes, never green or the unpainted surface)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import brush  # noqa: E402
import trimesh  # noqa: E402


def scene():
    """A body (tall box) with a hand (small box) on its right and a toast (thin box) next to the hand, and a second
    toast far away on the left (two pieces)."""
    body = trimesh.creation.box((0.4, 1.6, 0.3))
    hand = trimesh.creation.box((0.12, 0.12, 0.12)); hand.apply_translation((0.3, 0.1, 0))
    toast = trimesh.creation.box((0.05, 0.2, 0.15)); toast.apply_translation((0.4, 0.1, 0))
    other = trimesh.creation.box((0.05, 0.2, 0.15)); other.apply_translation((-0.45, -0.5, 0))
    m = trimesh.util.concatenate([body, hand, toast, other])
    m = m.subdivide().subdivide().subdivide()
    return np.asarray(m.vertices, float), np.asarray(m.faces)


def stroke(colour, at, radius=0.06):
    return {"colour": colour, "radius": radius, "points": [list(at)]}


class Brush(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.f = scene()
        cls.p = brush.samples(cls.v, cls.f)

    def test_later_strokes_paint_over(self):
        paint = {"strokes": [stroke("red", (0.4, 0.1, 0), 0.12), stroke("green", (0.4, 0.1, 0), 0.03)]}
        label = brush.colours(self.p, paint)
        near = np.linalg.norm(self.p - (0.4, 0.1, 0), axis=1)
        self.assertTrue((label[near < 0.03] == 3).all())
        self.assertTrue((label[(near > 0.05) & (near < 0.1)] == 1).any())
        erased = brush.colours(self.p, {"strokes": paint["strokes"] + [stroke("erase", (0.4, 0.1, 0), 0.5)]})
        self.assertFalse(erased.any())

    def test_one_cube_for_each_piece(self):
        paint = {"strokes": [stroke("red", (0.425, 0.1, 0), 0.12), stroke("red", (-0.475, -0.5, 0), 0.12)]}
        cubes = brush.cubes_from_paint(self.v, self.f, paint)
        self.assertEqual(len(cubes), 2)
        for centre, box in cubes:  # each holds its toast, and is bigger than it
            lo = np.asarray(box["centre"]) - np.asarray(box["size"]) / 2
            hi = np.asarray(box["centre"]) + np.asarray(box["size"]) / 2
            self.assertTrue(np.all(lo <= centre) and np.all(centre <= hi))

    def test_the_mask(self):
        paint = {"strokes": [stroke("red", (0.425, 0.1, 0), 0.08), stroke("yellow", (0.3, 0.1, 0.06), 0.05)]}
        cubes = brush.cubes_from_paint(self.v, self.f, paint)
        self.assertEqual(len(cubes), 1)
        boxes = [b for _, b in cubes]
        points, count = brush.mask(self.v, self.f, boxes, paint)
        self.assertGreater(count["painted"], 0)
        self.assertGreater(count["space"], 0)
        place = brush.Placement(self.v)
        cells = {tuple(c) for c in place.voxels(points)[0]}
        toast = place.voxels(np.array([[0.425, 0.1, 0.0]]))[0][0]
        self.assertIn(tuple(toast), cells)  # the red toast is made new
        far = place.voxels(np.array([[0.0, 0.79, 0.0]]))[0][0]
        self.assertNotIn(tuple(far), cells)  # the top of the body (unpainted, outside) is kept
        # green inside the cube: kept even there
        green = {"strokes": paint["strokes"] + [stroke("green", (0.3, 0.1, 0.06), 0.05)]}
        points2, _ = brush.mask(self.v, self.f, boxes, green)
        self.assertLess(len(points2), len(points))
        hand = place.voxels(np.array([[0.3, 0.1, 0.06]]))[0][0]
        self.assertNotIn(tuple(hand), {tuple(c) for c in place.voxels(points2)[0]})

    def test_nothing_painted(self):
        self.assertFalse(brush.painted({"strokes": [stroke("green", (0, 0, 0))]}))
        self.assertEqual(brush.cubes_from_paint(self.v, self.f, {"strokes": []}), [])


class LonelyYellow(unittest.TestCase):
    def test_yellow_away_from_red_gets_no_cube(self):  # a few yellow dots an eraser missed (Samy's robot, Dec 7)
        v, f = scene()
        paint = {"strokes": [stroke("red", (0.4, 0.1, 0.08)), stroke("yellow", (0.32, 0.16, 0.06)),
                             stroke("yellow", (-0.45, -0.5, 0.08))]}
        self.assertEqual(len(brush.cubes_from_paint(v, f, paint)), 1)  # the far yellow: no second cube
        alone = {"strokes": [stroke("yellow", (-0.45, -0.5, 0.08))]}
        self.assertEqual(len(brush.cubes_from_paint(v, f, alone)), 1)  # yellow only (no red at all): still used


if __name__ == "__main__":
    unittest.main()
