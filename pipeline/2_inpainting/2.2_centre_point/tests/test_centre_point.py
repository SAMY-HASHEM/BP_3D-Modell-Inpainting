"""Node 2.2: words to body regions, moving the point (the box follows), and the judge. No GPU.

    cd pipeline/2_inpainting/2.2_centre_point/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import centre_check  # noqa: E402
import centre_point as cp  # noqa: E402


class Regions(unittest.TestCase):
    def test_words(self):
        self.assertEqual(cp.region_of("boots"), "feet")
        self.assertEqual(cp.region_of("a red hat"), "head")
        self.assertEqual(cp.region_of("Left hand"), "hands")
        self.assertEqual(cp.region_of("the leather jacket"), "torso")
        self.assertIsNone(cp.region_of("sword"))
        self.assertIsNone(cp.region_of("chatterbox"))  # 'hat' inside another word is not a hat


class Move(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        json.dump({"words": "boots", "how": "found", "centre": [0, 0, 0], "ai_centre": [0, 0, 0], "moved": False,
                   "box": {"centre": [0, 0.1, 0], "size": [1, 1, 1], "use": "part_space", "grow": 1, "room": 0}},
                  open(os.path.join(self.folder, "centre.json"), "w"))

    def test_the_box_follows_the_point(self):
        r = cp.move(self.folder, centre=[0.5, 0, 0])
        self.assertEqual(r["box"]["centre"], [0.5, 0.1, 0])
        self.assertEqual(r["ai_centre"], [0, 0, 0])
        self.assertTrue(r["moved"])

    def test_a_box_of_its_own(self):
        r = cp.move(self.folder, box={"size": [2, 1, 1], "use": "space"})
        self.assertEqual(r["box"]["size"], [2, 1, 1])
        self.assertEqual(r["box"]["use"], "space")
        with self.assertRaises(ValueError):
            cp.move(self.folder, box={"colour": "red"})


class Judge(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(centre_check.check({"how": "found", "found_in": 12, "voxels": 2000, "pieces": 2})["verdict"], "ok")
        self.assertEqual(centre_check.check({"how": "found", "found_in": 2, "voxels": 2000, "pieces": 1})["verdict"], "look")
        self.assertEqual(centre_check.check({"how": "skeleton", "region": "head", "voxels": 3000})["verdict"], "look")
        self.assertEqual(centre_check.check({"how": "none", "words": "x", "voxels": 0})["verdict"], "redo")
        whole = centre_check.check({"how": "found", "found_in": 12, "voxels": 9000, "pieces": 1}, share=0.9)
        self.assertEqual(whole["verdict"], "redo")
        self.assertEqual(centre_check.check({"how": "none", "words": "x", "moved": True})["verdict"], "ok")


if __name__ == "__main__":
    unittest.main()
