"""Node 3.2: the box gives the same mask as the Blender add-on's, and its judge sees the add-on's lessons.

    cd pipeline/3_masking/3.2_cubes/tests && python -m unittest discover -s .
"""
import ast
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import cube_area as ca  # noqa: E402
import cube_check  # noqa: E402

ADDON = os.path.join(HERE, "..", "..", "..", "5_front_ends", "blender", "inpaint_addon.py")


def addon_function(name):
    """One function of the add-on, taken from its source as it is (the add-on itself needs Blender)."""
    source = open(ADDON, encoding="utf-8").read()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    space = {"np": np, "GRID": ca.GRID, "BOX_TRIANGLES": ca.BOX_TRIANGLES}
    exec(compile(ast.Module([node], []), ADDON, "exec"), space)
    return space[name]


class FakeBlenderModel:
    """What the add-on's only_empty_space reads of a Blender object: its vertices and its matrix."""

    def __init__(self, vertices):
        flat = vertices.reshape(-1)

        class Vertices(list):
            def foreach_get(self, _, out):
                out[:] = flat

        self.data = type("Data", (), {"vertices": Vertices([0] * len(vertices))})()
        self.matrix_world = np.eye(4)


def to_blender(points):
    """glTF (Y up) -> Z up, as Blender has it (depth not mirrored, so voxel borders fall exactly the same)."""
    p = np.asarray(points, float)
    return np.stack([p[:, 0], p[:, 2], p[:, 1]], 1)


def body():
    """A model to put boxes on: a 1 x 2 x 1 block standing on the ground (glTF), its surface densely sampled."""
    import trimesh
    m = trimesh.creation.box(extents=(1.0, 2.0, 1.0))
    m.apply_translation([0, 1.0, 0])
    m = m.subdivide_to_size(2.0 / ca.GRID / 2)  # dense, as a generated model (a vertex every half voxel)
    return np.asarray(m.vertices, float), np.asarray(m.faces)


class CubeArea(unittest.TestCase):
    def setUp(self):
        self.vertices, self.faces = body()
        self.size = np.ptp(self.vertices, 0).max()

    def test_inside_box_is_the_addons(self):
        original = addon_function("inside_box")
        corners = ca.corners_of({"centre": [0.1, 1.2, -0.1], "size": [0.6, 0.4, 0.8], "turn": [10, 30, -5]})
        points = np.random.default_rng(1).uniform(-1, 2, (5000, 3))
        np.testing.assert_array_equal(ca.inside_box(points, corners), original(points, corners))

    def test_only_empty_space_is_the_addons(self):
        original = addon_function("only_empty_space")
        box = {"centre": [0, 2.1, 0], "size": [0.8, 0.6, 0.8]}  # on top of the block, its floor inside it
        points = ca.box_points(ca.corners_of(box), self.size)
        mine = ca.only_empty_space(self.vertices, points)
        theirs = original(FakeBlenderModel(to_blender(self.vertices)), to_blender(points))
        np.testing.assert_allclose(to_blender(mine), theirs)
        self.assertTrue(0 < len(mine) < len(points))
        self.assertGreater(mine[:, 1].min(), 2.0 - 2 * self.size / ca.GRID)  # nothing old: only above the top

    def test_box_points_fill_the_box(self):
        corners = ca.corners_of({"centre": [0, 1, 0], "size": [0.5, 0.5, 0.5], "turn": [0, 45, 0]})
        points = ca.box_points(corners, self.size)
        self.assertTrue(ca.inside_box(points, corners + (corners - corners.mean(0)) * 1e-6).all())
        self.assertGreater(len(points), (0.5 / self.size * 128) ** 3 * 0.5)

    def test_pulled_corners_win(self):
        corners = ca.corners_of({"centre": [0, 0, 0], "size": [1, 1, 1]})
        corners[6] += [0.5, 0.5, 0.5]  # one corner pulled out
        self.assertTrue(np.allclose(ca.corners_of({"corners": corners.tolist(), "centre": [9, 9, 9], "size": [1, 1, 1]}), corners))

    def test_fit_box_lies_on_the_grid(self):
        part = np.array([[0.1, 1.8, 0.2], [0.3, 2.0, 0.4]])
        box = ca.fit_box(self.vertices, part)
        cell = self.size / ca.GRID
        middle = (self.vertices.min(0) + self.vertices.max(0)) / 2
        low = np.array(box["centre"]) - np.array(box["size"]) / 2
        np.testing.assert_allclose((low - middle) / cell, np.round((low - middle) / cell), atol=1e-6)
        self.assertTrue(ca.inside_box(part, ca.corners_of(box)).all())

    def test_uses(self):
        box = {"centre": [0, 2.0, 0], "size": [0.6, 0.6, 0.6]}
        part = ca.box_points(ca.corners_of({"centre": [0, 1.95, 0], "size": [0.3, 0.1, 0.3]}), self.size)
        space, g = ca.mask((self.vertices, self.faces), {**box, "use": "space"})
        self.assertEqual(g, 0)
        everything, g = ca.mask((self.vertices, self.faces), {**box, "use": "all", "grow": 3})
        self.assertEqual(g, 3)
        self.assertGreater(len(everything), len(space))
        only, _ = ca.mask((self.vertices, self.faces), {**box, "use": "part"}, part)
        self.assertEqual(len(only), len(part))
        both, g = ca.mask((self.vertices, self.faces), {**box, "use": "part_space", "grow": 0}, part)
        self.assertEqual(g, 0)
        place = ca.Placement(self.vertices)
        cells = {tuple(c) for c in place.voxels(both)[0]}
        side = ca.Placement(self.vertices).voxels(np.array([[0.5, 1.0, 0.0]]))[0][0]  # the block's side: not in the box
        self.assertNotIn(tuple(side), cells)
        with self.assertRaises(ValueError):
            ca.mask((self.vertices, self.faces), {**box, "use": "part"})

    def test_room_moves_the_cells_like_inpaint(self):
        place = ca.Placement(self.vertices, room=0.2)
        cells, ok = place.voxels(self.vertices)
        self.assertTrue(ok.all())
        self.assertLess(cells[:, 1].max(), ca.GRID * 0.82)  # the top 20 % of the cube stays free
        back = place.centres(cells)
        self.assertLess(np.abs(back - self.vertices).max(), 1.5 * self.size / ca.GRID)


class CubeCheck(unittest.TestCase):
    def setUp(self):
        self.model = body()

    def test_a_good_box(self):
        r = cube_check.check(self.model, {"centre": [0, 2.1, 0], "size": [0.8, 0.5, 0.8], "use": "space", "room": 0.2})
        self.assertEqual(r["verdict"], "ok", r)

    def test_floating_box(self):
        r = cube_check.check(self.model, {"centre": [0, 2.5, 0], "size": [0.5, 0.3, 0.5], "use": "space", "room": 0.4})
        self.assertIn("floats", [f["what"] for f in r["findings"]])
        self.assertEqual(r["verdict"], "redo")

    def test_box_inside_the_model_is_empty_with_space(self):
        r = cube_check.check(self.model, {"centre": [0, 1.0, 0], "size": [0.3, 0.3, 0.3], "use": "space"})
        self.assertIn("empty", [f["what"] for f in r["findings"]])

    def test_box_out_of_the_cube(self):
        r = cube_check.check(self.model, {"centre": [0, 2.4, 0], "size": [0.6, 1.2, 0.6], "use": "space"})
        self.assertIn("outside", [f["what"] for f in r["findings"]])

    def test_too_big(self):
        r = cube_check.check(self.model, {"centre": [0, 1, 0], "size": [1.4, 2.4, 1.4], "use": "all"})
        self.assertEqual(r["verdict"], "redo")
        self.assertIn("too big", [f["what"] for f in r["findings"]])

    def test_never_smaller(self):
        part = np.random.default_rng(0).uniform([-0.5, 1.5, -0.5], [0.5, 2.0, 0.5], (500, 3))
        r = cube_check.check(self.model, {"centre": [0.3, 1.9, 0.3], "size": [0.3, 0.4, 0.3], "use": "all"}, part)
        self.assertIn("smaller", [f["what"] for f in r["findings"]])
        self.assertEqual(r["verdict"], "redo")


class TwoObjects(unittest.TestCase):
    """Two boots: two objects, two points, two cubes; each cube judged with its own object."""

    def setUp(self):
        self.model = body()
        rng = np.random.default_rng(3)
        self.left = rng.uniform([-0.45, 0.0, -0.2], [-0.25, 0.2, 0.2], (300, 3))
        self.right = rng.uniform([0.25, 0.0, -0.2], [0.45, 0.2, 0.2], (300, 3))
        self.part = np.concatenate([self.left, self.right])
        self.pieces = np.repeat([0, 1], 300)

    def mask(self, right_cube):
        return {"boxes": [ca.fit_box(self.model[0], self.left), right_cube], "use": "all", "grow": 0}

    def test_each_cube_its_object(self):
        box = self.mask(ca.fit_box(self.model[0], self.right))
        points, grow = ca.mask(self.model, box, self.part)
        self.assertTrue(ca.inside_box(self.left, ca.corners_of(box["boxes"][0])).all())
        r = cube_check.check(self.model, box, self.part, pieces=self.pieces)
        self.assertNotIn("smaller", [f["what"] for f in r["findings"]], r)
        whole = ca.Placement(self.model[0])
        cells = {tuple(c) for c in whole.voxels(points)[0]}
        for obj in (self.left, self.right):  # the mask covers both objects
            self.assertTrue(all(tuple(c) in cells for c in whole.voxels(obj)[0][::25]))

    def test_one_cube_too_small(self):
        small = {"centre": [0.35, 0.1, 0.0], "size": [0.1, 0.1, 0.1]}
        r = cube_check.check(self.model, self.mask(small), self.part, pieces=self.pieces)
        said = [f["say"] for f in r["findings"] if f["what"] == "smaller"]
        self.assertEqual(len(said), 1)
        self.assertIn("cube 2", said[0])
        self.assertEqual(r["verdict"], "redo")


if __name__ == "__main__":
    unittest.main()
