"""The Inpainting page's scenario: a project from an own 3D model, the edit's stages, and the box the user may send.

    cd pipeline/5_front_ends/tests && python -m unittest discover -s .
"""
import base64
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import inpainting_page as page  # noqa: E402


class Scenario(unittest.TestCase):
    def setUp(self):
        self.old = page.ROOT
        page.ROOT = tempfile.mkdtemp()

    def tearDown(self):
        page.ROOT = self.old

    def glb(self):
        import trimesh
        path = os.path.join(page.ROOT, "ball.glb")
        trimesh.creation.icosphere().export(path)
        with open(path, "rb") as f:
            return {"name": "ball.glb", "data": "data:model/gltf-binary;base64," + base64.b64encode(f.read()).decode()}

    def test_an_own_model(self):
        name = page.new_model_project("My Knight", self.glb())
        self.assertEqual(name, "my_knight")
        st = page.chat_state(name)
        self.assertTrue(st["importing"])
        self.assertIsNone(st["ready"])
        self.assertIn("own 3D model", st["messages"][0]["text"])
        self.assertFalse(json.load(open(os.path.join(page.ROOT, name, "import_request.json")))["rig"])  # not rigged unless asked
        rigged = page.new_model_project("rigged_knight", self.glb(), rig=True)
        self.assertTrue(json.load(open(os.path.join(page.ROOT, rigged, "import_request.json")))["rig"])
        with self.assertRaises(ValueError):
            page.new_model_project("my_knight", self.glb())  # there already
        with self.assertRaises(ValueError):
            page.new_model_project("other", {"name": "x.png", "data": "data:,abc"})
        with self.assertRaises(ValueError):  # nothing to edit before the model is in
            page.new_edit(name, "boots", "sneakers")

    def test_an_edit_goes_through_its_stages(self):
        name = page.new_model_project("knight", self.glb())
        base = os.path.join(page.ROOT, name, "base_3d")
        os.makedirs(base)
        open(os.path.join(base, "shape.glb"), "wb").close()
        os.remove(os.path.join(page.ROOT, name, "import_request.json"))
        edit = page.new_edit(name, "boots", "red sneakers")
        self.assertEqual(page.edits_state(name)[0]["stage"], "finding")
        with self.assertRaises(ValueError):  # one edit at a time
            page.new_edit(name, "hat", "a straw hat")
        folder = page.edit_folder(name, edit)
        os.remove(os.path.join(folder, "run.json"))
        cube = {"centre": [0, 0, 0], "size": [1, 1, 1], "turn": [0, 0, 0]}
        with open(os.path.join(folder, "points.json"), "w") as f:
            json.dump({"how": "found", "mask": {"use": "space", "grow": 1, "room": 0}, "moved": False,
                       "points": [{"centre": [0, 0, 0], "box": cube}, {"centre": [1, 0, 0], "box": dict(cube, centre=[1, 0, 0])}]}, f)
        self.assertEqual(page.edits_state(name)[0]["stage"], "placed")
        moved = page.edit_box(name, edit, 1, [1.1, 0, 0], {"size": [2, 1, 1]}, {"use": "part_space", "grow": 3})
        self.assertTrue(moved["moved"])
        self.assertEqual(moved["points"][1]["box"]["size"], [2, 1, 1])
        self.assertEqual(moved["mask"]["use"], "part_space")
        for box, mask in (({"size": [0, 1, 1]}, None), ({"centre": [1, 2]}, None), (None, {"use": "everything"})):
            with self.assertRaises(ValueError):
                page.edit_box(name, edit, 0, None, box, mask)
        import trimesh  # a point or cube far off the model is refused (the robot's flew 100 units off, Dec 7)
        trimesh.creation.box((1, 2, 1)).export(os.path.join(base, "shape.glb"))
        for far in ((lambda: page.edit_box(name, edit, 0, [64, 127, 6])),
                    (lambda: page.edit_box(name, edit, 0, None, {"centre": [64, 127, 6]})),
                    (lambda: page.edit_point(name, edit, add=[0, 40, 0]))):
            with self.assertRaises(ValueError):
                far()
        # 3 Centre point: a point added and removed, then confirmed; 4 Area cube: a shaped cube kept, then confirmed
        added = page.edit_point(name, edit, add=[0, 2, 0])
        self.assertEqual(len(added["points"]), 3)
        self.assertEqual(len(page.edit_point(name, edit, remove=2)["points"]), 2)
        for bad in ({"add": [0, 2]}, {"remove": 9}, {}):
            with self.assertRaises(ValueError):
                page.edit_point(name, edit, **bad)
        with self.assertRaises(ValueError):
            page.edit_confirm(name, edit, "cubes")
        page.edit_confirm(name, edit, "points")
        corners = [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        shaped = page.edit_box(name, edit, 0, None, {"corners": corners})
        self.assertEqual(shaped["points"][0]["box"]["corners"], corners)  # kept (they were dropped before Dec 7)
        with self.assertRaises(ValueError):
            page.edit_box(name, edit, 0, None, {"corners": corners[:7]})
        page.edit_confirm(name, edit, "cubes")
        state = page.edits_state(name)[0]
        self.assertEqual({k: state["points"]["confirmed"][k] for k in ("points", "cubes")}, {"points": True, "cubes": True})
        # 5 Six faces: confirming the cubes asked the worker for them; the faces only when made for these cubes
        self.assertEqual(state["stage"], "facing")
        with self.assertRaises(ValueError):  # the worker is on it
            page.edit_confirm(name, edit, "faces")
        os.remove(os.path.join(folder, "run.json"))
        self.assertEqual(page.edits_state(name)[0]["stage"], "placed")
        with self.assertRaises(ValueError):  # not made
            page.edit_confirm(name, edit, "faces")
        from centre_point import boxes_key, mask_key
        points = json.load(open(os.path.join(folder, "points.json")))
        with open(os.path.join(folder, "faces.json"), "w") as f:
            json.dump({"key": boxes_key([o["box"] for o in points["points"]]), "made": "now", "seed": 1,
                       "cubes": [{"index": 0, "sheet": "faces/pairs_1.jpg", "faces": [
                           {"face": "front", "before": "faces/pair_1_front_before.jpg", "after": "faces/pair_1_front_after.jpg"}]}]}, f)
        self.assertTrue(page.edits_state(name)[0]["faces"]["fresh"])
        page.edit_faces(name, edit, 2)  # painted again, another seed
        self.assertEqual(json.load(open(os.path.join(folder, "run.json")))["seed"], 2)
        os.remove(os.path.join(folder, "run.json"))
        page.edit_confirm(name, edit, "faces")
        self.assertEqual(json.load(open(os.path.join(folder, "run.json")))["until"], "mask")  # 6: the mask is made
        self.assertEqual(page.edits_state(name)[0]["stage"], "masking")
        os.remove(os.path.join(folder, "run.json"))
        with self.assertRaises(ValueError):  # no mask yet
            page.edit_confirm(name, edit, "mask")
        import numpy as np
        np.save(os.path.join(folder, "mask_points.npy"), np.zeros((1, 3)))
        points = json.load(open(os.path.join(folder, "points.json")))
        with open(os.path.join(folder, "mask.json"), "w") as f:
            json.dump({"key": mask_key(points), "voxels": 1, "use": "space"}, f)
        self.assertTrue(page.edits_state(name)[0]["mask_fresh"])
        page.edit_confirm(name, edit, "mask")
        self.assertEqual(page.edits_state(name)[0]["points"]["confirmed"],
                         {"points": True, "cubes": True, "faces": True, "mask": True})
        # a cube changed: the faces and the mask are old, both taken back
        page.edit_box(name, edit, 0, None, {"size": [3, 1, 1]})
        state = page.edits_state(name)[0]
        self.assertFalse(state["faces"]["fresh"]); self.assertFalse(state["mask_fresh"])
        self.assertEqual(state["points"]["confirmed"], {"points": True, "cubes": False, "faces": False, "mask": False})
        with self.assertRaises(ValueError):  # 7 Make only once 3 to 6 are confirmed
            page.edit_go(name, edit)
        import centre_point
        for step in ("cubes", "faces", "mask"):
            centre_point.confirm(folder, step)
        with self.assertRaises(ValueError):  # confirmed, but the mask was made for the cubes before
            page.edit_go(name, edit)
        points = json.load(open(os.path.join(folder, "points.json")))
        with open(os.path.join(folder, "mask.json"), "w") as f:
            json.dump({"key": mask_key(points), "voxels": 1, "use": "space"}, f)
        page.edit_go(name, edit)
        self.assertEqual(page.edits_state(name)[0]["stage"], "working")
        with self.assertRaises(ValueError):  # nothing taken back while it is made
            page.edit_confirm(name, edit, "cubes", on=False)
        with self.assertRaises(ValueError):
            page.edit_folder(name, "../../etc")


if __name__ == "__main__":
    unittest.main()
