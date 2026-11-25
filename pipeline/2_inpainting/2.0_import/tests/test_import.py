"""Node 2.0: any model becomes one textured mesh, a skeleton is seen, and the judge knows the meeting point. No GPU.

    cd pipeline/2_inpainting/2.0_import/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import import_check  # noqa: E402
import import_model as im  # noqa: E402


def textured_box(colour, at):
    import trimesh
    from PIL import Image
    m = trimesh.creation.box(extents=(1, 1, 1))
    m.apply_translation(at)
    m.visual = trimesh.visual.TextureVisuals(
        uv=np.random.default_rng(0).random((len(m.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (32, 32), colour)))
    return m


class Import(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def test_two_textured_meshes_become_one(self):
        import trimesh
        scene = trimesh.Scene([textured_box((200, 0, 0), [0, 0, 0]), textured_box((0, 0, 200), [2, 0, 0])])
        path = os.path.join(self.folder, "two.glb")
        scene.export(path)
        ready = im.import_model(path, os.path.join(self.folder, "p"), rig_it=False, report=lambda *_: None)
        self.assertFalse(ready["rigged"])
        out = trimesh.load(os.path.join(self.folder, "p", "base_3d", "shape.glb"), process=False)
        meshes = list(out.geometry.values())
        self.assertEqual(len(meshes), 1)
        self.assertIsNotNone(meshes[0].visual.material.baseColorTexture)
        self.assertAlmostEqual(np.ptp(meshes[0].vertices[:, 0]), 3.0, places=4)  # both in their places
        self.assertTrue(any("joined" in n for n in ready["notes"]))

    def test_colours_without_texture(self):
        import trimesh
        plain = trimesh.creation.icosphere()
        plain.visual = trimesh.visual.ColorVisuals(plain, vertex_colors=np.tile([10, 200, 30, 255], (len(plain.vertices), 1)))
        _, how = im.textured(plain)
        self.assertEqual(how, "one colour")
        mixed = trimesh.creation.icosphere()
        colours = np.zeros((len(mixed.vertices), 4), np.uint8) + 255
        colours[: len(colours) // 2, :3] = [255, 0, 0]
        mixed.visual = trimesh.visual.ColorVisuals(mixed, vertex_colors=colours)
        mesh, how = im.textured(mixed)
        self.assertIn("vertex colours", how)
        self.assertIsNotNone(mesh.visual.material.baseColorTexture)
        grey = trimesh.creation.icosphere()
        grey.visual = trimesh.visual.ColorVisuals(grey)
        self.assertIn(im.textured(grey)[1], ("no colours (grey)", "one colour"))

    def test_skeleton_is_seen(self):
        rigged = {"asset": {"version": "2.0"}, "nodes": [{"name": "Hips"}, {"name": "Spine"}, {"name": "Body"}],
                  "meshes": [{"primitives": []}], "skins": [{"joints": [0, 1]}]}
        path = os.path.join(self.folder, "rigged.gltf")
        with open(path, "w") as out_:
            json.dump(rigged, out_)
        info = im.inspect(path)
        self.assertTrue(info["rigged"])
        self.assertEqual(info["joints"], 2)
        self.assertEqual(info["joint_names"], ["Hips", "Spine"])
        del rigged["skins"]
        with open(path, "w") as out_:
            json.dump(rigged, out_)
        self.assertFalse(im.inspect(path)["rigged"])

    def test_not_a_model(self):
        with self.assertRaises(ValueError):
            im.import_model(os.path.join(self.folder, "x.png"), self.folder)

    def test_judge(self):
        import trimesh
        path = os.path.join(self.folder, "one.glb")
        trimesh.Scene([textured_box((90, 90, 90), [0, 0, 0])]).export(path)
        project = os.path.join(self.folder, "q")
        im.import_model(path, project, rig_it=False, report=lambda *_: None)
        r = import_check.check(project)
        self.assertEqual(r["verdict"], "look")  # a 12-face box: coarse, and not rigged
        self.assertEqual({f["what"] for f in r["findings"]}, {"coarse", "not rigged"})
        os.remove(os.path.join(project, "base_3d", "shape.glb"))
        self.assertEqual(import_check.check(project)["verdict"], "redo")


if __name__ == "__main__":
    unittest.main()
