"""Node 3.4a voxel mask: the mask VoxHammer uses, on TRELLIS.2's 64^3 grid: from the views (each votes for what it
sees) or from whole smooth body sections by the skeleton; the skeleton's joints and the picture mapping.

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
from picture_steps import rows, silhouette  # noqa: E402
from views12 import TWELVE, photograph  # noqa: E402


def joints(name):
    """The rigged base body's 22 joints (glTF: x her left, y up, z front) by name."""
    sys.path.insert(0, os.path.join(HERE, "..", "rigging"))
    from rig_data import BONES
    r = np.load(os.path.join(page.ROOT, name, "base_3d", "rig.npz"))
    return dict(zip(BONES, r["gltf_joints"]))


def to_picture(name, picture, view):
    """Model coordinates -> this view's picture pixels: the base model's height spans the figure's rows in the
    picture (the base body was made from these pictures, in the same frame). front: x to the right; side (her
    left): z (her front) to the left; back: x to the left."""
    import trimesh
    m = trimesh.load(os.path.join(page.ROOT, name, "base_3d", "shape.glb"), force="mesh")
    lo, hi = m.bounds
    top, bottom = rows(picture)
    k = (bottom - top) / (hi[1] - lo[1])
    sil = silhouette(picture)
    cols = np.nonzero(sil[top + int(0.1 * (bottom - top)):top + int(0.5 * (bottom - top))].any(0))[0]
    centre_px = (cols.min() + cols.max()) / 2  # the shoulders/arms band: symmetric
    centre = (lo + hi) / 2
    def f(p):
        p = np.asarray(p, float)
        h = {"front": p[..., 0] - centre[0], "back": -(p[..., 0] - centre[0]), "side": -(p[..., 2] - centre[2])}[view]
        return np.stack([centre_px + h * k, top + (hi[1] - p[..., 1]) * k], -1)
    return f


def solid_mask(name, bones, room=0.02, grid=160):
    """The area VoxHammer makes new, as a solid: every point of a grid through the base body and the space around it
    (up to `room` of the body's height outside the skin: where the outfit sits) that belongs to one of `bones`
    (its nearest skin point's main bone). Solid, not a surface: the outfit and what is under it (the user, Nov 25:
    a mask from the pictures' few sides missed the arms' sides). Returns the points (model coordinates)."""
    import trimesh
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.join(HERE, "..", "rigging"))
    from rig_data import BONES
    base = os.path.join(page.ROOT, name, "base_3d")
    m = trimesh.load(os.path.join(base, "shape.glb"), force="mesh")
    w = np.load(os.path.join(base, "rig_weights.npz"))
    lo, hi = m.bounds
    H = hi[1] - lo[1]
    pad = room * H
    axes = [np.linspace(lo[k] - pad, hi[k] + pad, int(grid * (hi[k] - lo[k] + 2 * pad) / H) + 2) for k in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    # inside the body: filled voxels of the mesh; near it: within `room` of the skin
    vox = m.voxelized(H / grid).fill()
    inside = vox.is_filled(pts)
    tree = cKDTree(w["points"])
    dist, idx = tree.query(pts, workers=-1)
    near = inside | (dist < pad)
    main_bone = w["bones"][idx, np.argmax(w["weights"][idx], 1)]
    ids = [BONES.index(b) for b in bones]
    return pts[near & np.isin(main_bone, ids)]


def voxel_mask_from_views(model_path, masks, views=TWELVE, share=0.6, grid=64, near=2.5, one_piece=True, least=3,
                          weights=None):
    """The mask VoxHammer uses, on its own grid: TRELLIS.2's 64^3 voxels around the model, placed exactly as
    inpaint.py places the model (Placement). Each view votes only for the voxels it can see (on the body's surface
    and in front of it, by the photo's depth): yes when the voxel falls on the outfit's 2D mask there. A voxel is in
    the mask when at least `share` of the views that see it say yes. (Asking every view, also those where the voxel
    is hidden, left out the bottom and the crotch: from the front they lie behind the thighs, Nov 25.) Then the
    inside is filled: a solid, the outfit and the body under it. Returns the voxel centres (model coordinates),
    their grid indices and the cube scale. one_piece: only the biggest piece (an outfit; False for a part that comes in
    several, two boots); least: a voxel needs at least this many views that see it; weights: per view, how much its
    vote counts (None: all the same)."""
    from scipy import ndimage
    sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
    from inpaint import Placement, load_model
    place = Placement(load_model(model_path).vertices)
    idx = np.stack(np.meshgrid(*[np.arange(grid)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = (idx + 0.5) / grid - 0.5  # cube: x, -z, y + lift (Z up)
    model = np.stack([cube[:, 0], cube[:, 2] - place.lift, -cube[:, 1]], 1) / place.scale + place.center
    size = masks[0].shape[0]
    _, maps = photograph(model_path, views, size=size)
    depths = photograph.depths
    voxel_px = size * 0.92 / grid  # about how wide a voxel is in these pictures
    voxel_depth = 2 * 0.92 / grid  # and how deep, in the photos' depth units
    yes = np.zeros(len(model))
    seen = np.zeros(len(model))
    count = np.zeros(len(model), int)
    weights = [1.0] * len(masks) if weights is None else list(weights)
    for m, f, d, w in zip(masks, maps, depths, weights):
        m = ndimage.binary_dilation(m, iterations=max(1, int(voxel_px / 2)))
        q = f(model)
        xy = np.round(q[:, :2]).astype(int)
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < size) & (xy[:, 1] >= 0) & (xy[:, 1] < size)
        # the nearest surface around the voxel's spot (a voxel covers several pixels): its smallest depth there
        dmin = ndimage.minimum_filter(np.where(np.isfinite(d), d, 1e9), size=int(voxel_px) | 1)
        visible = np.zeros(len(model), bool)
        # on the surface this camera sees: at its depth (within a voxel or so), not in the empty space in front of it
        # (counting the space in front too gave whole rays of red in front of every view)
        visible[ok] = np.abs(q[ok, 2] - dmin[xy[ok, 1], xy[ok, 0]]) <= near * voxel_depth
        hit = np.zeros(len(model), bool)
        hit[ok] = m[xy[ok, 1], xy[ok, 0]]
        count += visible
        seen += w * visible
        yes += w * (visible & hit)
    surface = (count >= least) & (yes >= share * np.maximum(seen, 1e-9))
    g = np.zeros((grid,) * 3, bool)
    g[tuple(idx[surface].T)] = True
    # close gaps in the outfit's surface (a voxel or two where too few views agreed left square holes of bare body
    # in the torso), then fill: a solid, the outfit and the body under it
    g = ndimage.binary_closing(np.pad(g, 3), structure=ndimage.generate_binary_structure(3, 2), iterations=2)[3:-3, 3:-3, 3:-3]
    g = ndimage.binary_fill_holes(g)
    lab, k = ndimage.label(g)  # one piece: loose specks (a strip along a leg in two or three views) fall away
    if k > 1 and one_piece:
        g = lab == 1 + np.argmax(ndimage.sum(g, lab, range(1, k + 1)))
    elif k > 1:  # every piece at least a tenth of the biggest (specks still fall away)
        sizes = ndimage.sum(g, lab, range(1, k + 1))
        g = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max()))
    keep = g[tuple(idx.T)]
    return model[keep], idx[keep], place.scale


# the body's sections as bone segments (joint names of rig_data.BONES: a joint is where its bone starts)
SEGMENTS = {
    "pelvis": [("hips", "spine"), ("hips", "upper_leg_l"), ("hips", "upper_leg_r")],
    "torso": [("spine", "chest"), ("chest", "upper_chest")],
    "upper_torso": [("upper_chest", "neck")],  # the top of the chest up to the neck's base
    "shoulders": [("upper_chest", "shoulder_l"), ("shoulder_l", "upper_arm_l"), ("upper_chest", "shoulder_r"),
                  ("shoulder_r", "upper_arm_r")],
    "upper_arms": [("upper_arm_l", "lower_arm_l"), ("upper_arm_r", "lower_arm_r")],
    "forearms": [("lower_arm_l", "hand_l"), ("lower_arm_r", "hand_r")],
    "hands": [("hand_l", "hand_l+"), ("hand_r", "hand_r+")],
    "neck": [("neck", "head")],
    "head": [("head", "head+")],
    "thighs": [("upper_leg_l", "lower_leg_l"), ("upper_leg_r", "lower_leg_r")],
    "shins": [("lower_leg_l", "foot_l"), ("lower_leg_r", "foot_r")],
    "feet": [("foot_l", "toe_l"), ("foot_r", "toe_r")],
}


VEST = ["pelvis", "torso", "upper_torso<0.6", "shoulders", "upper_arms", "forearms", "thighs<0.2"]  # a bodysuit with sleeves: a vest, its


def section_mask(name, model_path, sections, room=2, grid=64, smooth=1.0):
    """A mask of whole body sections (the user, Nov 25: whole smooth sections, the torso like a vest with its open
    places inside, the legs as columns; an object's exact outline left masked places that never got generated).
    On TRELLIS.2's 64^3 grid: the body's voxels (filled) and `room` voxels around them; each goes to its nearest bone
    segment (straight, smooth borders between sections); the sections' voxels taken, then smoothed (a blur of
    `smooth` voxels, half kept) and filled. Returns the voxel centres (model coordinates) and grid indices."""
    import trimesh
    from scipy import ndimage
    sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
    from inpaint import Placement, load_model
    J = joints(name)
    r = np.load(os.path.join(page.ROOT, name, "base_3d", "rig.npz"))
    fingers = r["gltf_fingers"]
    for s in ("l", "r"):  # the hand's far end: its fingers' middle; the head's top: above the head joint
        J[f"hand_{s}+"] = fingers[:15].mean(0) if s == "l" else fingers[15:].mean(0)
    if np.linalg.norm(J["hand_l+"] - J["hand_l"]) > np.linalg.norm(J["hand_r+"] - J["hand_l"]):
        J["hand_l+"], J["hand_r+"] = J["hand_r+"], J["hand_l+"]
    J["head+"] = J["head"] + (J["head"] - J["neck"]) * 2.5
    mesh = load_model(model_path)
    place = Placement(mesh.vertices)
    idx = np.stack(np.meshgrid(*[np.arange(grid)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = (idx + 0.5) / grid - 0.5
    model = np.stack([cube[:, 0], cube[:, 2] - place.lift, -cube[:, 1]], 1) / place.scale + place.center
    vsize = 1 / grid / place.scale
    m = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    filled = m.voxelized(vsize / 2).fill().is_filled(model).reshape((grid,) * 3)
    body = ndimage.binary_dilation(filled, iterations=room)  # the body and the room around it for the outfit
    names, segs = [], []
    for sec, pairs in SEGMENTS.items():
        for a, b in pairs:
            names.append(sec); segs.append((J[a], J[b]))
    A = np.array([a for a, _ in segs]); B = np.array([b for _, b in segs])
    pts = model[body.reshape(-1)]
    d = np.full((len(pts), len(segs)), np.inf)
    tt = np.zeros((len(pts), len(segs)))
    for k, (a, b) in enumerate(zip(A, B)):  # distance to each segment, and how far along it
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d[:, k] = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        tt[:, k] = t
    best = d.argmin(1)
    nearest = np.array(names)[best]
    along = tt[np.arange(len(pts)), best]
    chosen = np.zeros(len(pts), bool)
    for sec in sections:  # "thighs<0.2": the first fifth of the section's bones (from the joint nearer the body's
        # centre: hip, knee, shoulder, elbow); "shins>0.4": from 40 % on (the lower part of the shin, at the ankle)
        if ">" in sec:
            name_, _, frm = sec.partition(">")
            chosen |= (nearest == name_) & (along >= float(frm))
        else:
            name_, _, upto = sec.partition("<")
            chosen |= (nearest == name_) & (along <= (float(upto) if upto else 1.0))
    take = np.zeros(grid ** 3, bool)
    take[np.nonzero(body.reshape(-1))[0][chosen]] = True
    g = take.reshape((grid,) * 3)
    g = ndimage.gaussian_filter(g.astype(float), smooth) > 0.5  # smooth: no steps, no frayed edges
    g = ndimage.binary_fill_holes(g)
    lab, k = ndimage.label(g)
    if k > 1:  # loose specks go; real pieces stay (two boots are two pieces: keeping only the largest lost one)
        sizes = ndimage.sum(g, lab, range(1, k + 1))
        g = np.isin(lab, 1 + np.nonzero(sizes >= 0.2 * sizes.max())[0])
    keep = g.reshape(-1)
    return model[keep], idx[keep]
