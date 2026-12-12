"""Node 3.3 six faces, before and after (face_pairs.py): six pairs per cube, painted once, made again when the cube
changes; the instruction says which side it sees. The photos need the GPU (nvdiffrast): without one those tests are
skipped. The picture model is a stand-in here.

    cd pipeline/3_masking/3.3_six_faces/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import face_pairs  # noqa: E402


def gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


class Directions(unittest.TestCase):
    def test_the_faces_look_along_the_cube(self):
        box = {"centre": [0, 0, 0], "size": [1, 2, 3], "turn": [0, 0, 0]}
        self.assertEqual(face_pairs.view_of(face_pairs.direction(box, "front")), (0, 0))
        self.assertEqual(face_pairs.view_of(face_pairs.direction(box, "her left")), (90, 0))
        self.assertEqual(face_pairs.view_of(face_pairs.direction(box, "top"))[1], 90)

    def test_inside_the_cube_only(self):  # the model cut at the cube's walls ("only around it", Samy, Dec 7)
        import numpy as np
        import trimesh
        m = trimesh.creation.box((2, 2, 2))
        box = {"centre": [1, 0, 0], "size": [1, 1, 1], "turn": [0, 0, 0]}
        v, f, c, n = face_pairs.inside_only(m.vertices, m.faces, np.zeros((len(m.vertices), 3)), m.vertex_normals, box)
        self.assertTrue(len(f))
        self.assertTrue(np.all(v[:, 0] >= 0.5 - 1e-9) and np.all(np.abs(v[:, 1:]) <= 0.5 + 1e-9))

    def test_from_above_said_first(self):
        text = face_pairs.whole_instruction({"part": "left boot", "change": "a red sneaker"}, {}, (0, 90))
        self.assertTrue(text.startswith("This is the figure seen straight from above"))


@unittest.skipUnless(gpu(), "needs the GPU for the photos")
class Pairs(unittest.TestCase):
    def setUp(self):
        import trimesh
        self.folder = tempfile.mkdtemp()
        model = os.path.join(self.folder, "model.glb")
        trimesh.creation.box((1, 2, 1)).subdivide().export(model)
        with open(os.path.join(self.folder, "request.json"), "w") as f:
            json.dump({"part": "top", "change": "a hat", "model": model}, f)
        cube = {"centre": [0, 0.8, 0], "size": [1.2, 0.6, 1.2], "turn": [0, 0, 0]}
        with open(os.path.join(self.folder, "points.json"), "w") as f:
            json.dump({"points": [{"centre": [0, 0.8, 0], "box": cube}], "mask": {"use": "space", "grow": 1, "room": 0}}, f)
        self.calls, self.seeds = [], []

    def paint(self, picture, text, seed, reference):
        from PIL import ImageOps
        self.calls.append(text); self.seeds.append(seed)
        return ImageOps.invert(picture)

    def judge(self, verdict=True):
        return lambda pairs, request: [{"pass": verdict, "score": 1, "say": "ok" if verdict else "off"} for _ in pairs]

    def points(self, change):
        path = os.path.join(self.folder, "points.json")
        p = json.load(open(path)); change(p); json.dump(p, open(path, "w"))

    def test_six_pairs_six_paintings_once(self):
        r = face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint, judge=self.judge())
        self.assertEqual(len(r["cubes"][0]["faces"]), 6)
        self.assertEqual(len(self.calls), 6)  # one whole figure per direction
        self.assertTrue(face_pairs.fresh(self.folder))
        self.assertEqual(r["poor"], [])
        for f in r["cubes"][0]["faces"]:
            for k in ("before", "after", "before_clean", "after_clean"):
                self.assertTrue(os.path.isfile(os.path.join(self.folder, f[k])), f[k])
        face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint, judge=self.judge())
        self.assertEqual(len(self.calls), 6)  # nothing changed: nothing painted again

    def test_two_cubes_share_the_paintings_and_a_moved_cube_costs_none(self):
        self.points(lambda p: p["points"].append({"centre": [0, -0.8, 0], "box": {"centre": [0, -0.8, 0], "size": [1.2, 0.6, 1.2], "turn": [0, 0, 0]}}))
        r = face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint, judge=self.judge())
        self.assertEqual((len(r["cubes"]), len(self.calls)), (2, 6))
        self.points(lambda p: p["points"][0]["box"].update(size=[1.3, 0.6, 1.2]))
        self.assertFalse(face_pairs.fresh(self.folder))
        face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint, judge=self.judge())
        self.assertEqual(len(self.calls), 6)  # only cut again
        self.assertTrue(face_pairs.fresh(self.folder))

    def test_a_painting_the_judge_rejects_is_painted_again(self):
        r = face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint, judge=self.judge(False))
        self.assertEqual(sorted(set(self.seeds)), [1, 101, 201])
        self.assertEqual(len(self.calls), 18)
        self.assertEqual(len(r["poor"]), 6)
        self.assertEqual(r["cubes"][0]["faces"][0]["fit"]["tries"], 3)


if __name__ == "__main__":
    unittest.main()
