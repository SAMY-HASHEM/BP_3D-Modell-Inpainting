"""The masking environment's own steps: what is put on the head keeps the face out of the mask.

    cd pipeline/3_masking/tests && python -m unittest discover -s .
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import make_mask  # noqa: E402


class TopOfHead(unittest.TestCase):
    def test_only_the_top_of_the_head_stays(self):  # Furia's bowler hat smeared the face (Nov 29)
        folder = tempfile.mkdtemp()
        head = np.random.default_rng(0).random((1000, 3)) * [1, 2, 1] + [0, 1, 0]  # y from 1 to 3
        np.save(os.path.join(folder, "part_points.npy"), head)
        np.save(os.path.join(folder, "part_piece.npy"), np.zeros(1000, int))
        make_mask.top_of_head(folder, lambda *a: None)
        kept = np.load(os.path.join(folder, "part_points.npy"))
        self.assertGreater(kept[:, 1].min(), 3 - make_mask.TOP * 2 - 0.01)
        self.assertEqual(len(np.load(os.path.join(folder, "part_piece.npy"))), len(kept))

    def test_a_helmet_reaches_further_down(self):  # Furia's helmet stayed a cap on top (Nov 30)
        folder = tempfile.mkdtemp()
        head = np.random.default_rng(0).random((1000, 3)) * [1, 2, 1] + [0, 1, 0]  # y from 1 to 3
        np.save(os.path.join(folder, "part_points.npy"), head)
        make_mask.top_of_head(folder, lambda *a: None, bottom=2.0)
        self.assertLess(np.load(os.path.join(folder, "part_points.npy"))[:, 1].min(), 2.05)

    def test_never_the_whole_head(self):  # the mushroom's wizard hat read down to its chin (Nov 30)
        folder = tempfile.mkdtemp()
        np.save(os.path.join(folder, "part_points.npy"), np.random.default_rng(0).random((1000, 3)) * [1, 2, 1] + [0, 1, 0])
        share = make_mask.top_of_head(folder, lambda *a: None, bottom=1.0)
        self.assertLessEqual(share, make_mask.REACH + 0.01)
        self.assertGreater(np.load(os.path.join(folder, "part_points.npy"))[:, 1].min(), 1.5)

    def test_the_cube_starts_at_the_cut(self):  # its empty space in front of the face is out too
        import json
        folder = tempfile.mkdtemp()
        np.save(os.path.join(folder, "part_points.npy"), np.random.default_rng(0).random((1000, 3)) * [1, 2, 1] + [0, 1, 0])
        json.dump({"points": [{"box": {"centre": [0.5, 2, 0.5], "size": [1.2, 2.2, 1.2], "turn": [0, 0, 0]}}]},
                  open(os.path.join(folder, "points.json"), "w"))
        make_mask.top_of_head(folder, lambda *a: None)
        box = json.load(open(os.path.join(folder, "points.json")))["points"][0]["box"]
        self.assertAlmostEqual(box["centre"][1] + box["size"][1] / 2, 3.1, places=5)  # the top stays
        self.assertGreater(box["centre"][1] - box["size"][1] / 2, 2.5)  # the bottom at the cut



class BackHalf(unittest.TestCase):
    def test_only_the_back_half_stays(self):  # Furia's cape smeared the face (Nov 30)
        import json
        folder = tempfile.mkdtemp()
        body = np.random.default_rng(0).random((1000, 3)) * 2 - 1  # z from -1 (back) to 1 (front)
        np.save(os.path.join(folder, "part_points.npy"), body)
        json.dump({"points": [{"box": {"centre": [0, 0, 0], "size": [2.2, 2.2, 2.2], "turn": [0, 0, 0]}}]},
                  open(os.path.join(folder, "points.json"), "w"))
        make_mask.back_half(folder, lambda *a: None)
        self.assertLess(np.load(os.path.join(folder, "part_points.npy"))[:, 2].max(), 0.01)
        box = json.load(open(os.path.join(folder, "points.json")))["points"][0]["box"]
        self.assertAlmostEqual(box["centre"][2] - box["size"][2] / 2, -1.1, places=5)  # the back stays
        self.assertLess(box["centre"][2] + box["size"][2] / 2, 0.01)  # the front at the middle

    def test_below_the_neck_with_a_rig(self):
        import json
        folder = tempfile.mkdtemp()
        np.save(os.path.join(folder, "part_points.npy"), np.random.default_rng(0).random((1000, 3)) * 2 - 1)
        json.dump({"points": [{"box": {"centre": [0, 0, 0], "size": [2.2, 2.2, 2.2], "turn": [0, 0, 0]}}]},
                  open(os.path.join(folder, "points.json"), "w"))
        make_mask.back_half(folder, lambda *a: None, neck=0.5)
        self.assertLess(np.load(os.path.join(folder, "part_points.npy"))[:, 1].max(), 0.5 + 1e-9)
        box = json.load(open(os.path.join(folder, "points.json")))["points"][0]["box"]
        self.assertAlmostEqual(box["centre"][1] + box["size"][1] / 2, 0.5)
        self.assertEqual(len(box["limit"]), 2)



class DownTo(unittest.TestCase):
    def test_the_cube_reaches_down_to_the_tie_end(self):  # the mushroom's necktie was a collar only (Dec 1)
        import json
        import trimesh
        folder = tempfile.mkdtemp()
        trimesh.creation.box(extents=[1, 2, 1]).export(os.path.join(folder, "m.glb"))  # y from -1 to 1
        json.dump({"model": os.path.join(folder, "m.glb")}, open(os.path.join(folder, "request.json"), "w"))
        json.dump({"points": [{"box": {"centre": [0, 0.6, 0], "size": [0.4, 0.2, 0.4], "turn": [0, 0, 0]}}]},
                  open(os.path.join(folder, "points.json"), "w"))
        make_mask.down_to(folder, 0.2, lambda *a: None)
        box = json.load(open(os.path.join(folder, "points.json")))["points"][0]["box"]
        self.assertAlmostEqual(box["centre"][1] - box["size"][1] / 2, 0.2)
        self.assertAlmostEqual(box["centre"][1] + box["size"][1] / 2, 0.7)  # the top stays
        self.assertEqual(json.load(open(os.path.join(folder, "points.json")))["mask"]["use"], "all")
        make_mask.down_to(folder, -5, lambda *a: None)  # never more than DOWN_MAX of the height below
        box = json.load(open(os.path.join(folder, "points.json")))["points"][0]["box"]
        self.assertAlmostEqual(box["centre"][1] - box["size"][1] / 2, 0.2 - make_mask.DOWN_MAX * 2)


class CoversHead(unittest.TestCase):
    def test_which_things_reach_down(self):  # Furia's pink bow took her eyes (Dec 1)
        self.assertTrue(make_mask.covers_head("a round steel knight helmet"))
        self.assertTrue(make_mask.covers_head("a red baseball cap"))
        self.assertFalse(make_mask.covers_head("a big pink bow on top of the head"))
        self.assertFalse(make_mask.covers_head("a small golden crown"))


class Itself(unittest.TestCase):
    def test_what_the_part_is(self):
        self.assertEqual(make_mask.itself("the slice of toast on its head").strip(), "the slice of toast")
        self.assertEqual(make_mask.itself("head"), "head")
        self.assertEqual(make_mask.itself("back"), "back")
        self.assertEqual(make_mask.itself("the hair").strip(), "the hair")


if __name__ == "__main__":
    unittest.main()
