"""Node 3.3 six faces: every cube photographed from its six faces: front, back, her left, her right, top and bottom.

The photos show what is in and around the cube (the model's surface within half the cube's size around it, so the
other boot or the body does not stand in the way), in the model's own colours, with the cube's outline in blue. They
are what the mask judge (3.5) looks at: is the object whole inside the cube from every side, and is there room in it
for what it should become?

    python pipeline/3_masking/3.3_six_faces/scripts/six_faces.py model.glb points.json --out <edit folder>

Writes faces_<n>.jpg (one sheet per cube: 3 x 2 photos, named) and returns per cube the photos and, per photo, the
directions of the picture's right and up in the model (to turn "more room at the top of this photo" into a side
of the cube).
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cube_area  # noqa: E402  (3.2: the cubes)

FACES = {  # name: (the camera's right, up, towards the camera), glTF axes: x her left, y up, z her front
    "front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "her left": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "her right": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "top": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "bottom": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}
AROUND = 0.5  # the model's surface within this share of the cube's size around it is shown
FRAME = 1.7   # the photo shows this many times the cube's size


def photograph_cube(mesh, colours, box, size=384, outline=True, faces=None, cull=False):
    """The six photos of one cube: [(name, picture, right, up)]. outline: the cube's edges drawn (blue). faces: other
    cameras than FACES ({name: (right, up, towards the camera)}). cull: only the triangles that face the camera (the
    body around the cube is cut open: seen from the far side, its inside covered the part, Dec 7)."""
    import nvdiffrast.torch as dr
    import torch
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    corners = cube_area.corners_of(box)
    centre = corners.mean(0)
    reach = np.ptp(corners, 0)
    near = np.all(np.abs(v[f].mean(1) - centre) <= reach / 2 * (1 + AROUND) + 1e-9, axis=1)  # only around the cube
    f = f[near]
    vn = mesh.vertex_normals
    ctx = dr.RasterizeCudaContext()
    out = []
    if not len(f):
        f = np.zeros((1, 3), int)
    ft_all = torch.tensor(f, dtype=torch.int32, device="cuda")
    for name, (right, up, toward) in (faces or FACES).items():
        R = np.array([right, up, toward], float)
        span = np.abs((corners - centre) @ R[:2].T).max() * FRAME
        p = (v - centre) @ R.T / span
        ft = ft_all
        keep = np.ones(len(f), bool)
        if cull:
            a, b, c_ = p[f[:, 0], :2], p[f[:, 1], :2], p[f[:, 2], :2]
            keep &= (b[:, 0] - a[:, 0]) * (c_[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c_[:, 0] - a[:, 0]) > 0
        if not keep.all():
            ft = torch.tensor(f[keep] if keep.any() else f[:1], dtype=torch.int32, device="cuda")
        clip = torch.tensor(np.stack([p[:, 0], p[:, 1], -p[:, 2] * 0.25, np.ones(len(p))], 1), dtype=torch.float32, device="cuda")
        rast, _ = dr.rasterize(ctx, clip[None], ft, (size, size))
        hit = rast[0, ..., 3].cpu().numpy() > 0
        n, _ = dr.interpolate(torch.tensor(vn @ R.T, dtype=torch.float32, device="cuda")[None], rast, ft)
        n = torch.nn.functional.normalize(n[0], dim=-1).cpu().numpy()
        light = np.clip(0.45 + 0.55 * np.clip(n @ np.array([0.3, 0.5, 0.81]), 0, 1), 0, 1)
        c, _ = dr.interpolate(torch.tensor(colours, dtype=torch.float32, device="cuda")[None], rast, ft)
        img = np.full((size, size, 3), 128.0)
        img[hit] = c[0].cpu().numpy()[hit] * light[hit][:, None]
        picture = Image.fromarray(np.flipud(img).clip(0, 255).astype(np.uint8))
        d = ImageDraw.Draw(picture)
        xy = (corners - centre) @ R.T / span
        px = np.stack([(xy[:, 0] + 1) * size / 2, (1 - xy[:, 1]) * size / 2], 1)
        for a, b in cube_area.BOX_EDGES if outline else ():
            d.line([tuple(px[a]), tuple(px[b])], fill=(110, 180, 230), width=3)
        out.append((name, picture, R[0], R[1]))
    return out


def sheet(photos, path, label=""):
    cell = photos[0][1].width
    s = Image.new("RGB", (3 * cell, 2 * cell + 28), (40, 43, 48))
    d = ImageDraw.Draw(s)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    d.text((8, 4), label, fill=(220, 224, 230), font=font)
    for k, (name, picture, _, _) in enumerate(photos):
        x, y = (k % 3) * cell, 28 + (k // 3) * cell
        s.paste(picture, (x, y))
        d.text((x + 8, y + 6), name, fill=(245, 210, 80), font=font)
    s.save(path, quality=90)
    return path


def six_faces(model_path, boxes, out, labels=None, size=384):
    """Every cube's six photos; writes faces_<n>.jpg into out. Returns [[(name, picture, right, up)] per cube]."""
    import trimesh
    mesh = trimesh.load(model_path, force="mesh")
    try:
        colours = np.asarray(mesh.visual.to_color().vertex_colors, np.float32)[:, :3]
    except Exception:  # no colours: clay
        colours = np.full((len(mesh.vertices), 3), 200, np.float32)
    every = []
    for k, box in enumerate(boxes):
        photos = photograph_cube(mesh, colours, box, size)
        sheet(photos, os.path.join(out, f"faces_{k + 1}.jpg"), (labels or {}).get(k, f"cube {k + 1}"))
        every.append(photos)
    return every


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("points", help="points.json (3.1)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.points, encoding="utf-8") as f:
        result = json.load(f)
    six_faces(a.model, [o["box"] for o in result["points"]], a.out)
    print("faces_*.jpg in", a.out)


if __name__ == "__main__":
    main()
