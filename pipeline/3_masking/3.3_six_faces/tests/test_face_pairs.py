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


class Instruction(unittest.TestCase):
    def test_the_side_it_sees(self):
        request = {"part": "left boot", "change": "a red sneaker"}
        left = face_pairs.face_instruction(request, {}, "her left")
        self.assertIn("from the figure's own left side", left)
        self.assertIn("close-up", left)
        top = face_pairs.face_instruction(request, {}, "top")
        self.assertIn("from straight above", top)
        self.assertNotIn("left boot", top)  # above, left and right mean nothing: "the boot"

    def test_the_painted_patch_on_the_background_grey(self):  # the lighter square behind the part (Dec 7)
        import numpy as np
        from PIL import Image
        before = np.full((40, 40, 3), 128, np.uint8)
        before[10:30, 10:30] = (90, 90, 90)  # the part
        after = np.full((40, 40, 3), 128, np.uint8)
        after[5:35, 5:35] = (138, 138, 137)  # the patch: about grey
        after[10:30, 10:30] = (170, 70, 40)  # the boot
        after[30:33, 12:20] = (172, 72, 42)  # the boot reaching out over the background
        out = np.asarray(face_pairs.flat_background(Image.fromarray(after), Image.fromarray(before)))
        self.assertTrue((out[6, 6] == 128).all())
        self.assertEqual(tuple(out[20, 20]), (170, 70, 40))
        self.assertEqual(tuple(out[31, 15]), (172, 72, 42))


@unittest.skipUnless(gpu(), "needs the GPU for the photos")
class Pairs(unittest.TestCase):
    def setUp(self):
        import trimesh
        self.folder = tempfile.mkdtemp()
        model = os.path.join(self.folder, "model.glb")
        trimesh.creation.box((1, 2, 1)).export(model)
        with open(os.path.join(self.folder, "request.json"), "w") as f:
            json.dump({"part": "top", "change": "a hat", "model": model}, f)
        cube = {"centre": [0, 0.8, 0], "size": [0.6, 0.6, 0.6], "turn": [0, 0, 0]}
        with open(os.path.join(self.folder, "points.json"), "w") as f:
            json.dump({"points": [{"centre": [0, 0.8, 0], "box": cube}], "mask": {"use": "space", "grow": 1, "room": 0}}, f)
        self.calls = []

    def paint(self, picture, text, seed, reference):
        from PIL import ImageOps
        self.calls.append(text)
        return ImageOps.invert(picture)

    def test_six_pairs_once(self):
        r = face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint)
        self.assertEqual(len(r["cubes"][0]["faces"]), 6)
        self.assertEqual(len(self.calls), 6)
        self.assertTrue(face_pairs.fresh(self.folder))
        for f in r["cubes"][0]["faces"]:
            for k in ("before", "after", "before_clean", "after_clean"):
                self.assertTrue(os.path.isfile(os.path.join(self.folder, f[k])), f[k])
        self.assertTrue(os.path.isfile(os.path.join(self.folder, r["cubes"][0]["sheet"])))
        face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint)
        self.assertEqual(len(self.calls), 6)  # nothing changed: nothing painted again

    def test_a_changed_cube_is_painted_again(self):
        face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint)
        path = os.path.join(self.folder, "points.json")
        points = json.load(open(path))
        points["points"][0]["box"]["size"] = [0.8, 0.6, 0.6]
        json.dump(points, open(path, "w"))
        self.assertFalse(face_pairs.fresh(self.folder))
        face_pairs.make(self.folder, 1, lambda *a: None, paint=self.paint)
        self.assertEqual(len(self.calls), 12)
        self.assertTrue(face_pairs.fresh(self.folder))


if __name__ == "__main__":
    unittest.main()
