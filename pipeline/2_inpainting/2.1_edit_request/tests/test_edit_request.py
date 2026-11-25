"""Node 2.1: a request per edit, the loop starts each from the last accepted model, and the judge. No GPU.

    cd pipeline/2_inpainting/2.1_edit_request/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import edit_request as er  # noqa: E402
import request_check  # noqa: E402


class Request(unittest.TestCase):
    def setUp(self):
        self.project = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.project, "base_3d"))
        self.base = os.path.join(self.project, "base_3d", "shape.glb")
        open(self.base, "wb").close()

    def test_the_loop(self):
        first = er.new_request(self.project, "boots", "short red sneakers")
        self.assertTrue(first.endswith("01_boots"))
        self.assertEqual(er.read_json(os.path.join(first, "request.json"))["model"], self.base)
        made = os.path.join(first, "model.glb")
        open(made, "wb").close()
        with open(os.path.join(first, "result.json"), "w") as f:
            json.dump({"accepted": True, "model": made}, f)
        second = er.new_request(self.project, "the hat", "a straw hat")
        self.assertTrue(second.endswith("02_the_hat"))
        self.assertEqual(er.read_json(os.path.join(second, "request.json"))["model"], made)
        with open(os.path.join(first, "result.json"), "w") as f:
            json.dump({"accepted": False, "model": made}, f)
        self.assertEqual(er.current_model(self.project), self.base)  # a refused result is not built on

    def test_picture_and_judge(self):
        from PIL import Image
        picture = os.path.join(self.project, "p.png")
        Image.new("RGB", (100, 120), "red").save(picture)
        folder = er.new_request(self.project, "Stiefel", "rote Turnschuhe", picture)
        r = request_check.check(er.read_json(os.path.join(folder, "request.json")), folder)
        self.assertEqual(r["verdict"], "look")
        self.assertIn("small picture", [f["what"] for f in r["findings"]])
        r = request_check.check({"part": "größe", "change": "x", "model": self.base})
        self.assertIn("not English", [f["what"] for f in r["findings"]])
        self.assertEqual(request_check.check({"part": "", "change": "x", "model": self.base})["verdict"], "redo")

    def test_nothing_to_edit(self):
        os.remove(self.base)
        with self.assertRaises(ValueError):
            er.new_request(self.project, "boots", "sneakers")
        with self.assertRaises(ValueError):
            er.new_request(self.project, "", "sneakers")


if __name__ == "__main__":
    unittest.main()
