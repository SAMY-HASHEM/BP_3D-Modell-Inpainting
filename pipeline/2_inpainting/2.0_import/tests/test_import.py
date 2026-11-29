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
        v = meshes[0].vertices  # both in their places (3 wide, 1 high and deep), brought to the project's size: 2 wide
        self.assertAlmostEqual(np.ptp(v[:, 0]), 2.0, places=4)
        self.assertAlmostEqual(np.ptp(v[:, 1]), 2.0 / 3, places=4)
        self.assertTrue(any("joined" in n for n in ready["notes"]))

    def test_a_giant_far_away_model_comes_to_the_project_size(self):  # the Among Us upload: 66,433 tall, 13,000 away
        import trimesh
        big = textured_box((90, 90, 200), [0, 0, 0])
        big.apply_scale([30000, 60000, 30000])
        big.apply_translation([5000, -4000, 13000])
        path = os.path.join(self.folder, "big.glb")
        big.export(path)
        im.import_model(path, os.path.join(self.folder, "g"), rig_it=False, report=lambda *_: None)
        out = trimesh.load(os.path.join(self.folder, "g", "base_3d", "shape.glb"), process=False)
        low, high = out.bounds
        self.assertAlmostEqual(float(max(high - low)), im.SIZE, places=3)  # largest side 2
        self.assertAlmostEqual(float(low[1]), 0.0, places=3)  # on the ground
        self.assertAlmostEqual(float((low[0] + high[0]) / 2), 0.0, places=3)  # centred
        self.assertAlmostEqual(float((low[2] + high[2]) / 2), 0.0, places=3)
        import import_check
        self.assertNotIn("size", [f["what"] for f in import_check.check(os.path.join(self.folder, "g"))["findings"]])

    def test_old_specular_glossiness_colours_are_read(self):  # Furia: red skin, white in the page's 3D view
        import json, struct, trimesh
        box = trimesh.creation.box()
        path = os.path.join(self.folder, "old.glb")
        box.export(path)
        data = open(path, "rb").read()
        n = struct.unpack("<I", data[12:16])[0]
        doc = json.loads(data[20:20 + n])
        doc["materials"] = [{"name": "Piel", "extensions": {"KHR_materials_pbrSpecularGlossiness": {
            "diffuseFactor": [0.77, 0.03, 0.03, 1.0], "glossinessFactor": 0.5}}}]
        doc["meshes"][0]["primitives"][0]["material"] = 0
        doc["extensionsUsed"] = doc["extensionsRequired"] = ["KHR_materials_pbrSpecularGlossiness"]
        body = json.dumps(doc).encode(); body += b" " * (-len(body) % 4)
        rest = data[20 + n:]
        out = struct.pack("<II", len(body), 0x4E4F534A) + body + rest
        open(path, "wb").write(struct.pack("<III", 0x46546C67, 2, 12 + len(out)) + out)
        self.assertEqual(im.standard_materials(path), 1)
        mesh, how = im.textured(trimesh.load(path, force="mesh"))  # a colour without UVs: one colour, not grey
        self.assertEqual(how, "one colour")
        colour = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))[0, 0]
        self.assertGreater(int(colour[0]), 150)
        self.assertLess(int(colour[1]), 30)

    def test_giant_far_props_are_left_out(self):  # the Among Us file: arms and glasses 100x the body, far away
        body = textured_box((200, 80, 120), [0, 0, 0])
        prop = textured_box((20, 20, 20), [5000, 0, 0])
        prop.apply_scale(300)
        kept, left = im.without_strays([body, prop])
        self.assertEqual((len(kept), left), (1, 1))
        near = textured_box((20, 20, 200), [1.2, 0, 0])  # a part beside the body stays
        self.assertEqual(im.without_strays([body, near])[1], 0)

    def test_the_placed_copy_lies_where_shape_glb_lies(self):
        import trimesh
        box = textured_box((90, 90, 200), [0, 0, 0])
        box.apply_scale(1000)
        box.apply_translation([300, 500, -200])
        path = os.path.join(self.folder, "box.glb")
        box.export(path)
        mesh, _ = im.one_mesh(path)
        scale, move = im.placement(mesh)
        placed = os.path.join(self.folder, "placed.glb")
        im.glb_placed(path, placed, scale, move)
        low, high = trimesh.load(placed).bounds  # the new top node applied
        self.assertAlmostEqual(float(max(high - low)), im.SIZE, places=3)
        self.assertAlmostEqual(float(low[1]), 0.0, places=3)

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
