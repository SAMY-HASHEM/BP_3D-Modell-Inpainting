"""After VoxHammer: the original outside the mask, the new model only inside it, as one mesh with one texture.

    cd pipeline/2_inpainting/2.3b_inversion/tests && python -m unittest discover -s .
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import keep_outside as ko  # noqa: E402


def textured(mesh, colour):
    import trimesh
    from PIL import Image
    from trimesh.visual.material import PBRMaterial
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.random.default_rng(0).random((len(mesh.vertices), 2)),
                                                material=PBRMaterial(baseColorTexture=Image.new("RGB", (64, 32), colour)))
    return mesh


class KeepOutside(unittest.TestCase):
    def test_original_outside_new_inside(self):
        import trimesh
        folder = tempfile.mkdtemp()
        original = textured(trimesh.creation.box(extents=[2, 2, 2], ).subdivide().subdivide(), (200, 0, 0))
        made = textured(trimesh.creation.box(extents=[2, 2, 2]).subdivide().subdivide(), (0, 0, 200))
        top_of_made = made.vertices[:, 1] > 0.9  # its top made narrower (TRELLIS.2 makes nothing outside the cube)
        made.vertices[top_of_made] *= [0.9, 1, 0.9]
        original.export(os.path.join(folder, "o.glb"))
        made.export(os.path.join(folder, "m.glb"))
        top = np.argwhere(np.ones((16, 4, 16))) / [15, 3, 15] * [2, 0.4, 2] - [1, -0.8, 1]  # the mask: the box's top
        out = os.path.join(folder, "k.glb")
        r = ko.keep_outside(os.path.join(folder, "o.glb"), os.path.join(folder, "m.glb"), top, out)
        self.assertGreater(r["kept_faces"], 0)
        self.assertGreater(r["new_faces"], 0)
        self.assertLess(r["kept_faces"], r["original_faces"])  # the top went
        self.assertLess(r["new_faces"], r["made_faces"])  # only the top came in
        joined = trimesh.load(out, process=False)
        meshes = list(joined.geometry.values())
        self.assertEqual(len(meshes), 1)
        atlas = meshes[0].visual.material.baseColorTexture.convert("RGB")
        left, right = np.asarray(atlas)[:, : atlas.width // 2].mean((0, 1)), np.asarray(atlas)[:, atlas.width // 2:].mean((0, 1))
        self.assertGreater(left[0], 150)  # the original's red on the left
        self.assertGreater(right[2], 150)  # the new blue on the right


if __name__ == "__main__":
    unittest.main()
