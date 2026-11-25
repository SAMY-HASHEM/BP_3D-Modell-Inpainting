"""Node 2.4b put on: what helps putting an object on the photos: trim (grey over what is not the object, by the
skeleton) and worn_only (an object put on the grey base body, cut off it).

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
from picture_steps import silhouette  # noqa: E402
from voxel_mask import joints, to_picture  # noqa: E402


def trim(name, picture, view, neck=True, hands=True, below=None):
    """Grey over what is not this object, by the base body's joints: the head above the neck, the hands beyond the
    wrists, the legs below a height (model y). So the edit model only has to take off what lies over the object,
    and keeps its size and place (asked to "show only" it, it redrew the whole figure smaller and freely, Nov 25)."""
    J = joints(name)
    f = to_picture(name, picture, view)
    a = np.asarray(picture.convert("RGB")).copy()
    a[~silhouette(picture)] = 128  # the edit model's background is not exactly #808080: the edit's crop took it all
    # in, and the model drew the torso larger to fill that band
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    gone = np.zeros((H, W), bool)
    if neck:
        nx, ny = f(J["neck"]) if view != "side" else f(J["neck"])
        width = abs(f(J["upper_arm_l"])[0] - f(J["upper_arm_r"])[0]) * 0.32 if view != "side" else 0.12 * H
        gone |= (yy < ny) & (np.abs(xx - nx) < max(width, 0.04 * H))
        gone |= yy < f(J["head"])[1]
    if hands:
        for s in ("l", "r"):
            w, e = f(J[f"hand_{s}"]), f(J[f"lower_arm_{s}"])
            d = (w - e) / np.linalg.norm(w - e)
            past = ((xx - w[0]) * d[0] + (yy - w[1]) * d[1]) > -0.004 * H  # past the wrist, along the forearm
            gone |= past & (np.hypot(xx - w[0], yy - w[1]) < 0.09 * H)  # and near it: the hand only
    if below is not None:
        gone |= yy > f([0, below, 0])[1]
    a[gone] = 128
    return Image.fromarray(a)


def worn_only(dressed, base, grow=3):
    """What was put on the grey base body, alone: the dressed picture minus the bare base picture (same frame, the
    mannequin plain grey), so no head, hands or legs come with it (the user: they would confuse the 3D, Nov 25).
    A pixel is the garment where it differs clearly from the base; small specks dropped, holes in it closed."""
    from scipy import ndimage
    a = np.asarray(dressed.convert("RGB")).astype(int)
    b = np.asarray(base.convert("RGB").resize(dressed.size)).astype(int)
    diff = np.abs(a - b).max(-1) > 38
    # the edit model moves the mannequin a little, so its edges differ too: the garment must also not look like the
    # mannequin (light, colourless grey): darker than it, or coloured (a gold zip)
    lum, sat = a.mean(-1), a.max(-1) - a.min(-1)
    mannequin = np.median(lum[np.abs(b - 128).max(-1) > 14])
    diff &= (lum < mannequin - 45) | (sat > 40)
    diff = ndimage.binary_closing(diff, iterations=4)  # lace: the mannequin shows through its holes
    diff = ndimage.binary_opening(diff, iterations=2)
    diff = ndimage.binary_closing(diff, iterations=grow)
    lab, n = ndimage.label(diff)
    if n:
        sizes = ndimage.sum(diff, lab, range(1, n + 1))
        diff = np.isin(lab, 1 + np.nonzero(sizes > 0.02 * sizes.max())[0])
    diff = ndimage.binary_fill_holes(diff)
    out = dressed.convert("RGBA")
    out.putalpha(Image.fromarray((diff * 255).astype(np.uint8)))
    return out
