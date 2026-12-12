"""Put the region models (slicer_regions.py + make_model) together into one character.

1. Every region is placed by where its picture sits on the A-pose (frame.json): scale from its height,
   x/y from its box. Units: A-pose picture heights (2048 px = 1), y up = -pixel/2048.
2. Neighbouring regions overlap (the torso picture also shows the upper thighs, the legs picture the top
   of the boots). That band is the same surface in both models, so the lower region is moved (and scaled
   a little) until its band lies on the upper region's band: ICP on points sampled in the band.
   This removes the step and the depth offset at the joins.
3. Each region keeps only its own band (cut at the borders), so no surface is doubled.

usage: python slicer_assemble.py <folder> torso:1054 legs:1368 boots
       (each region with the A-pose pixel row where the next region takes over; the last has none)
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import json
import os
import sys

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree


MODEL = "shape.glb"  # painted.glb after slicer_albedo.py


def placed(folder, r):
    f = f"{folder}/{r}_3d/{MODEL}"
    if not os.path.exists(f):
        f = f"{folder}/{r}_3d/shape.glb"
    m = trimesh.load(f, force="mesh")
    box = json.load(open(f"{folder}/{r}_frame.json"))["box"]
    a = np.asarray(Image.open(f"{folder}/{r}_colour.png").getchannel("A")) > 128
    ys, xs = np.nonzero(a)
    s = (box[2] - box[0]) / 2048
    x0, x1, y0, y1 = box[0] + xs.min() * s, box[0] + xs.max() * s, box[1] + ys.min() * s, box[1] + ys.max() * s
    b = m.bounds
    m.apply_scale((y1 - y0) / 2048 / (b[1, 1] - b[0, 1]))
    b = m.bounds
    c = (b[0] + b[1]) / 2
    m.apply_translation([(x0 + x1) / 2 / 2048 - c[0], -(y0 + y1) / 2 / 2048 - c[1], -c[2]])
    return m


def rows(m):
    """y of the mesh in A-pose pixel rows."""
    return -m.bounds[1, 1] * 2048, -m.bounds[0, 1] * 2048


def band_points(m, lo, hi, n=40000):
    p, _ = trimesh.sample.sample_surface(m, n * 4, seed=0)
    y = -p[:, 1] * 2048
    return p[(y >= lo) & (y <= hi)][:n]


def line_up(upper, lower, lo, hi, steps=40):
    """Move/scale `lower` so its surface in rows lo..hi lies on `upper`'s. Returns (before, after) mm-free
    median distances in A-pose pixels."""
    target = band_points(upper, lo, hi)
    src = band_points(lower, lo, hi)
    if len(target) < 200 or len(src) < 200:
        print(f"  overlap {lo:.0f}-{hi:.0f}: too few points, not moved")
        return None
    tree = cKDTree(target)
    centre = src.mean(0)
    t, k = np.zeros(3), 1.0
    before = np.median(tree.query(src)[0]) * 2048
    for i in range(steps):
        p = (src - centre) * k + centre + t
        d, j = tree.query(p)
        keep = d < max(3 * np.median(d), 2 / 2048)
        q, p0 = target[j[keep]], src[keep]
        # least squares for uniform scale k and translation t: q ≈ (p0 - centre) * k + centre + t
        a = p0 - centre
        a_c, q_c = a - a.mean(0), q - q.mean(0)
        k = float(np.clip((a_c * q_c).sum() / (a_c * a_c).sum(), 0.9, 1.1))
        t = q.mean(0) - a.mean(0) * k - centre
    p = (src - centre) * k + centre + t
    after = np.median(tree.query(p)[0]) * 2048
    m = np.eye(4)
    m[:3, :3] *= k
    m[:3, 3] = centre - centre * k + t
    lower.apply_transform(m)
    print(f"  overlap rows {lo:.0f}-{hi:.0f}: moved {t * 2048} px, scale {k:.3f}, "
          f"distance {before:.1f} -> {after:.1f} px")
    return before, after


def speckles(model, size=500):
    """How much of a model looks speckled dark in plain grey clay (front and back, Blender). TRELLIS.2
    sometimes folds the surface over itself in patches (demon's legs, seed 0): those render dark in any
    light and with any colours, and nothing done to the finished mesh helped. Such a model is remade
    with another seed. Returns the share of the model's pixels that are dark specks (much darker than
    what is around them; broad shadows do not count)."""
    import subprocess
    import tempfile
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    out = tempfile.mkdtemp() + "/s.jpg"
    subprocess.run([os.path.join(root, "blender", "blender"), "-b", "--python",
                    _paths.script("clay_views.py"), "--", out, model],
                   env={**os.environ, "CLAY_SIZE": str(size)}, capture_output=True, check=True)
    share = []
    for view in ("front", "back"):
        g = np.asarray(Image.open(f"{out}_0_{view}.png").convert("L")).astype(float)
        background = np.median(np.r_[g[0], g[-1], g[:, 0], g[:, -1]])
        body = np.abs(g - background) > 6
        from scipy.ndimage import median_filter, binary_erosion
        around = median_filter(g, 11)  # broad shadows stay, small dark specks stand out from it
        dark = binary_erosion(body, iterations=4) & (g < 0.6 * around)
        share.append(dark.sum() / max(body.sum(), 1))
    return float(np.mean(share))


def assemble(folder, regions, out_stacked=None, out_cut=None, align=True):
    names = [r for r, _ in regions]
    meshes = {r: placed(folder, r) for r in names}
    if align:
        for (up, _), (low, _) in zip(regions, regions[1:]):
            u0, u1 = rows(meshes[up])
            l0, l1 = rows(meshes[low])
            lo, hi = max(u0, l0), min(u1, l1)
            pad = (hi - lo) * 0.1  # the very ends of a region are its least sure part
            print(f"{up} -> {low}")
            line_up(meshes[up], meshes[low], lo + pad, hi - pad)
    if out_stacked:
        s = trimesh.Scene()
        for r in names:
            s.add_geometry(meshes[r].copy(), node_name=r)
        s.export(out_stacked)
    s = trimesh.Scene()
    top = -1
    for r, border in regions:
        m = meshes[r].copy()
        y = m.triangles_center[:, 1] * -2048
        m.update_faces((y >= top) & (y < (border if border is not None else 1e9)))
        m.remove_unreferenced_vertices()
        s.add_geometry(m, node_name=r)
        top = border
    if out_cut:
        s.export(out_cut)
    return s


if __name__ == "__main__":
    folder = sys.argv[1]
    MODEL = os.environ.get("REGION_MODEL", MODEL)
    regions = []
    for a in sys.argv[2:]:
        r, _, b = a.partition(":")
        regions.append((r, float(b) if b else None))
    assemble(folder, regions, f"{folder}/aligned.glb", f"{folder}/aligned_cut.glb")
    print("wrote", f"{folder}/aligned.glb", f"{folder}/aligned_cut.glb")
