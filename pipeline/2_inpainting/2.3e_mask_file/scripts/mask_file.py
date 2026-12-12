"""Node 2.3e mask file: a VoxHammer mask for Blender (remade red, kept grey, the voxels).

(Split out of the Inpainting page's picture_steps.py, Nov 25.)
"""
import os
import sys
import time

import numpy as np
from PIL import Image

import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
HERE = os.path.dirname(os.path.realpath(__file__))
import inpainting_page as page  # noqa: E402  (the project's chat and pictures)


def mask_glb(model_path, points, out, grid=64):
    """A VoxHammer mask for Blender: the model split into the part that is remade (red, `body_remade_red`) and the part
    kept (grey, `body_kept_grey`), and the mask's voxels as see-through red cubes (`mask_voxels`), all in the model's
    own coordinates (the voxels exactly as inpaint.py places them on its 64^3 grid)."""
    import trimesh
    sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
    from inpaint import Placement, load_model
    model = load_model(model_path)
    place = Placement(model.vertices)
    idx = np.unique(np.clip(((place.to_cube(points) + 0.5) * grid).astype(int), 0, grid - 1), axis=0)
    g = np.zeros((grid,) * 3, bool)
    g[tuple(idx.T)] = True
    m = trimesh.Trimesh(model.vertices, model.faces, process=False)
    ci = np.clip(((place.to_cube(m.triangles_center) + 0.5) * grid).astype(int), 0, grid - 1)
    inside = g[ci[:, 0], ci[:, 1], ci[:, 2]]
    def part(mask, colour):
        q = trimesh.Trimesh(m.vertices, m.faces[mask], process=False)
        q.remove_unreferenced_vertices()
        q.visual = trimesh.visual.ColorVisuals(q, face_colors=np.tile(colour, (len(q.faces), 1)))
        return q
    cube = (idx + 0.5) / grid - 0.5
    centres = np.stack([cube[:, 0], cube[:, 2] - place.lift, -cube[:, 1]], 1) / place.scale + place.center
    box = trimesh.creation.box(extents=[0.97 / grid / place.scale] * 3)
    cubes = trimesh.Trimesh(np.concatenate([box.vertices + c for c in centres]),
                            np.concatenate([box.faces + 8 * k for k in range(len(centres))]), process=False)
    cubes.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[0.9, 0.2, 0.15, 0.35], alphaMode="BLEND", doubleSided=True))
    scene = trimesh.Scene()
    scene.add_geometry(part(inside, [225, 45, 35, 255]), node_name="body_remade_red", geom_name="body_remade_red")
    scene.add_geometry(part(~inside, [175, 175, 180, 255]), node_name="body_kept_grey", geom_name="body_kept_grey")
    scene.add_geometry(cubes, node_name="mask_voxels", geom_name="mask_voxels")
    scene.export(out)
    return int(inside.sum()), len(idx)
