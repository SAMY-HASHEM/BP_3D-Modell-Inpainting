"""Node 3.1: words to body regions, moving the point (the box follows), and the judge. No GPU.

    cd pipeline/3_masking/3.1_points/tests && python -m unittest discover -s .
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

    def test_her_side(self):  # the knife hand, Nov 26: "right hand" took her left one
        import numpy as np
        self.assertEqual(cp.side_of("right hand"), "right")
        self.assertEqual(cp.side_of("the Left boot"), "left")
        self.assertIsNone(cp.side_of("hands"))
        self.assertIsNone(cp.side_of("bright hat"))
        body = np.array([[-1.0, 0, 0], [1.0, 0, 0]])  # glTF: x is her left
        hands = np.array([[-0.8, 0, 0], [0.8, 0, 0]])
        self.assertEqual(cp.one_side(hands, body, "right")[0, 0], -0.8)
        self.assertEqual(cp.one_side(hands, body, "left")[0, 0], 0.8)


class Move(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        cube = {"centre": [0, 0.1, 0], "size": [1, 1, 1], "turn": [0, 0, 0]}
        with open(os.path.join(self.folder, "points.json"), "w") as f:
            json.dump({"words": "boots", "how": "found", "moved": False, "mask": {"use": "part_space", "grow": 1, "room": 0},
                       "points": [{"centre": [0, 0, 0], "ai_centre": [0, 0, 0], "box": cube, "ai_box": cube},
                                  {"centre": [1, 0, 0], "ai_centre": [1, 0, 0], "box": dict(cube, centre=[1, 0.1, 0]), "ai_box": cube}]}, f)

    def test_the_cube_follows_its_point(self):
        r = cp.move(self.folder, 1, centre=[1.5, 0, 0])
        self.assertEqual(r["points"][1]["box"]["centre"], [1.5, 0.1, 0])
        self.assertEqual(r["points"][0]["box"]["centre"], [0, 0.1, 0])  # the other cube stays
        self.assertEqual(r["points"][1]["ai_centre"], [1, 0, 0])
        self.assertTrue(r["moved"])

    def test_a_cube_and_the_mask(self):
        r = cp.move(self.folder, 0, box={"size": [2, 1, 1]}, mask={"use": "space"})
        self.assertEqual(r["points"][0]["box"]["size"], [2, 1, 1])
        self.assertEqual(r["mask"]["use"], "space")
        self.assertEqual(cp.boxes_of(r)["boxes"][1]["centre"], [1, 0.1, 0])
        with self.assertRaises(ValueError):
            cp.move(self.folder, 0, box={"colour": "red"})
        with self.assertRaises(ValueError):
            cp.move(self.folder, 5, centre=[0, 0, 0])


class Split(unittest.TestCase):
    def test_two_boots_two_objects(self):
        import numpy as np
        body = np.random.default_rng(0).uniform([-0.3, -0.5, -0.1], [0.3, 0.5, 0.1], (4000, 3))
        left = np.random.default_rng(1).uniform([0.1, -0.5, -0.05], [0.2, -0.4, 0.05], (300, 3))
        right = left * [-1, 1, 1]
        label, count = cp.split(np.concatenate([left, right]), body, expected=2)
        self.assertEqual(count, 2)
        self.assertEqual(len(set(label[:300])), 1)
        self.assertNotEqual(label[0], label[-1])
        joined = np.random.default_rng(2).uniform([-0.2, -0.5, -0.05], [0.2, -0.4, 0.05], (600, 3))  # feet that touch
        label, count = cp.split(joined, body, expected=2, region="feet")
        self.assertEqual(count, 2)
        self.assertTrue(((joined[:, 0] >= 0) == (label == 0)).all())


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
