"""Node 2.2a views: photos of a 3D model (rasterised, not generated) from the 12 views: the 4 main directions level,
4 diagonals from 45 degrees above and 4 from 45 degrees below; every camera known exactly.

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


# the 12 views: the 4 main directions level, and 4 diagonals from 45 degrees above and from 45 degrees below
# (azimuth: 0 her front, 90 her left; elevation: up +); from below they see between the legs, under the bottom
TWELVE = ([(az, 0) for az in (0, 90, 180, 270)] + [(az, 45) for az in (45, 135, 225, 315)] +
          [(az, -45) for az in (45, 135, 225, 315)])


def camera(az, el):
    """World -> camera axes (x right, y up, z towards the camera) for a camera at azimuth az, elevation el."""
    a, e = np.radians(az), np.radians(el)
    z = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def photograph(mesh_path, views=TWELVE, size=1024, colours=False, frame=None):
    """Photos of a 3D model (not generated: rasterised, an orthographic camera per view, all at one scale so every
    view shows the body the same size), in plain grey clay on #808080. Returns the pictures and, per view, the
    function from model points to picture pixels. colours: the model's own colours (its texture, sampled per
    vertex), softly shaded, instead of clay: a part is found by its name far better in colour (2.2 centre point).
    frame: (centre, scale) of another model's photos (photograph.frame after photographing it), so an edited model is
    seen exactly where the original was: by its own size a sword sticking out shrank and moved the whole figure, and
    the result judge compared misplaced photos ("kept 0" for a well-made sword, night of Dec 11)."""
    import nvdiffrast.torch as dr
    import torch
    import trimesh
    m = trimesh.load(mesh_path, force="mesh")
    v, f, vn = np.asarray(m.vertices), np.asarray(m.faces), np.asarray(m.vertex_normals)
    tint = None
    if colours:
        try:
            tint = np.asarray(m.visual.to_color().vertex_colors, np.float32)[:, :3] if hasattr(m.visual, "to_color") \
                else np.asarray(m.visual.vertex_colors, np.float32)[:, :3]
        except Exception:  # no colours on it: clay
            tint = None
    if frame is None:
        centre = (v.min(0) + v.max(0)) / 2
        scale = 0.92 / np.linalg.norm(v - centre, axis=1).max()  # the whole body fits every view
    else:
        centre, scale = np.asarray(frame[0], float), float(frame[1])
    photograph.frame = (centre, scale)
    ctx = dr.RasterizeCudaContext()
    ft = torch.tensor(f, dtype=torch.int32, device="cuda")
    pics, maps, depths = [], [], []
    for az, el in views:
        R = camera(az, el)
        p = (v - centre) @ R.T * scale
        clip = torch.tensor(np.stack([p[:, 0], p[:, 1], -p[:, 2] * 0.5, np.ones(len(p))], 1), dtype=torch.float32, device="cuda")
        rast, _ = dr.rasterize(ctx, clip[None], ft, (size, size))
        n, _ = dr.interpolate(torch.tensor(vn @ R.T, dtype=torch.float32, device="cuda")[None], rast, ft)
        n = torch.nn.functional.normalize(n[0], dim=-1).cpu().numpy()
        hit = rast[0, ..., 3].cpu().numpy() > 0
        dz, _ = dr.interpolate(torch.tensor(-p[:, 2:3], dtype=torch.float32, device="cuda")[None], rast, ft)
        depths.append(np.flipud(np.where(hit, dz[0, ..., 0].cpu().numpy(), np.inf)))  # nearest surface per pixel
        light = np.clip(0.35 + 0.65 * np.clip(n @ np.array([0.3, 0.5, 0.81]), 0, 1), 0, 1)  # soft clay shading
        img = np.full((size, size, 3), 128.0)
        if tint is not None:
            c, _ = dr.interpolate(torch.tensor(tint, device="cuda")[None], rast, ft)
            img[hit] = c[0].cpu().numpy()[hit] * (0.55 + 0.45 * light[hit][:, None])
        else:
            img[hit] = (np.array([200, 200, 202]) * light[hit][:, None])
        pics.append(Image.fromarray(np.flipud(img).astype(np.uint8)))
        maps.append(lambda q, R=R: np.stack([((q - centre) @ R.T * scale)[..., 0] * size / 2 + size / 2,
                                             size / 2 - ((q - centre) @ R.T * scale)[..., 1] * size / 2,
                                             -((q - centre) @ R.T * scale)[..., 2]], -1))  # x, y pixels; depth
    photograph.depths = depths  # per view: the depth of the nearest surface at every pixel (as maps' third value)
    return pics, maps
