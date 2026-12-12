"""Node 2.4d line up: an after picture moved and scaled onto its before picture by the outline.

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


def line_up(before, after):
    """The after picture moved and scaled (height and width apart) onto the before picture: the picture model
    stretches some views (the side views came back 7-10 % taller) and shifts the body a little. Fitted on the
    outlines (the bodysuit is tight, so after's outline is nearly the body's): a coarse search, small pictures."""
    from scipy import ndimage
    b = np.abs(np.asarray(before.convert("RGB")).astype(int) - 128).max(-1) > 6
    a_rgb = np.asarray(after.convert("RGB").resize(before.size)).astype(int)
    # the figure by BiRefNet (the edit model's background is a slightly different grey: a colour test took the whole
    # background around the body in, and the fit went wrong)
    a = silhouette(Image.fromarray(a_rgb.astype(np.uint8)))
    a &= ndimage.binary_dilation(b, iterations=40)  # a floor shadow away from the body does not count
    k = 256 / b.shape[0]
    bs = np.asarray(Image.fromarray(b.astype(np.uint8) * 255).resize((256, 256))) > 127
    ys, xs = np.nonzero(a)
    cy, cx = ys.mean(), xs.mean()
    best = (-1, None)
    for sy in np.arange(0.88, 1.03, 0.01):
        for sx in np.arange(0.9, 1.11, 0.02):
            ty0, tx0 = np.nonzero(bs)[0].mean() / k, np.nonzero(bs)[1].mean() / k
            for dy in range(-12, 13, 3):
                for dx in range(-12, 13, 3):
                    # after pixel (y, x) -> before: ((y - cy) * sy + ty0 + dy, (x - cx) * sx + tx0 + dx)
                    yy = ((ys - cy) * sy + ty0 + dy) * k
                    xx = ((xs - cx) * sx + tx0 + dx) * k
                    ok = (yy >= 0) & (yy < 256) & (xx >= 0) & (xx < 256)
                    m = np.zeros((256, 256), bool)
                    m[yy[ok].astype(int), xx[ok].astype(int)] = True
                    score = (m & bs).sum() / max((m | bs).sum(), 1)
                    if score > best[0]:
                        best = (score, (sy, sx, ty0 + dy - cy * sy, tx0 + dx - cx * sx))
    sy, sx, oy, ox = best[1]
    # inverse map for warping: before (y, x) <- after ((y - oy) / sy, (x - ox) / sx)
    moved = Image.fromarray(a_rgb.astype(np.uint8)).transform(
        before.size, Image.AFFINE, (1 / sx, 0, -ox / sx, 0, 1 / sy, -oy / sy), Image.BILINEAR, fillcolor=(128, 128, 128))
    return moved, best[0], (sy, sx)
