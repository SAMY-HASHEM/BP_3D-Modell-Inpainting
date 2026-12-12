"""Node 2.2e marking: where the object is in one view: marked flat green by the picture model (light and shadow
cannot pass for it), or the change from before to after.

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
from line_up import line_up  # noqa: E402
from picture_steps import silhouette  # noqa: E402



def change_mask(before, after, band=5, near=30, dark=78, coloured=45):
    """Where the outfit is in one view: what changed from the photo of the bare base body (before) to the same photo
    with the outfit put on (after), after lining the two up (line_up). Light and shadow are NOT a change (the user,
    Nov 25: "why are you masking light and shadow"): the picture model lights the after picture its own way, and
    "darker than the mannequin" marked every shadowed inner thigh and underarm. So:
      colour   clearly dark (below `dark` of 255: black and dark cloth; a shadow on light grey clay stays far above)
               or clearly coloured (saturation above `coloured`: the clay is colourless, shading keeps it so)
      shape    outside the body's old outline, but close to it, and itself dark or coloured (a collar, a jacket)
      surface  fine pattern that is not on the bare body (lace, seams): the high frequencies only, never the soft
               change of light
    Only on the body or within `near` pixels of it: a shadow on the floor is not the outfit."""
    from scipy import ndimage
    after, fit, _ = line_up(before, after)
    a = np.asarray(after.convert("RGB")).astype(float)
    b = np.asarray(before.convert("RGB")).astype(float)
    body = np.abs(b - 128).max(-1) > 6
    around = ndimage.binary_dilation(body, iterations=near)
    figure = silhouette(after) & around
    lum, sat = a.mean(-1), a.max(-1) - a.min(-1)
    cloth = (lum < dark) | (sat > coloured)
    colour = cloth & ndimage.binary_dilation(body, iterations=band)
    shape = figure & ~ndimage.binary_dilation(body, iterations=band) & cloth
    detail = lambda x: np.abs(x.mean(-1) - ndimage.gaussian_filter(x.mean(-1), 3))  # fine pattern, not light
    surface = (ndimage.uniform_filter(np.maximum(detail(a) - detail(b), 0), 9) > 9) & ndimage.binary_erosion(body, iterations=band)
    change = (colour | shape | surface) & figure
    change = ndimage.binary_opening(change, iterations=2)
    change = ndimage.binary_closing(change, iterations=4)  # lace: the mannequin shows through its holes
    lab, k = ndimage.label(change)
    if k:
        sizes = ndimage.sum(change, lab, range(1, k + 1))
        change = np.isin(lab, 1 + np.nonzero(sizes > 0.01 * sizes.max())[0])
    return ndimage.binary_fill_holes(change), after, fit


GREEN = ("Paint the {thing} in one flat pure bright green colour #00FF00, exactly where it is and exactly its shape, "
         "every part of it, with no shading, no pattern, no shine. Everything else stays exactly as it is: the bare grey "
         "body, the head, the hands, the legs, the background, the pose and the camera.")


def marked(after, thing):
    """The outfit marked by the picture model itself: the after picture with the outfit painted flat green.
    Light and shadow cannot pass for the outfit then (by brightness they could: the picture model shades the far
    side of a leg nearly black, as dark as black cloth; Nov 25)."""
    import picture_tools as sp
    return sp.edit(after, GREEN.format(thing=thing), seed=1).resize(after.size)


def green_mask(before, green):
    """The green-marked outfit as a mask in the before picture's frame (lined up first, like change_mask)."""
    from scipy import ndimage
    lined, fit, _ = line_up(before, green)
    a = np.asarray(lined.convert("RGB")).astype(int)
    g = (a[..., 1] > a[..., 0] + 60) & (a[..., 1] > a[..., 2] + 60)
    g = ndimage.binary_opening(g, iterations=1)
    g = ndimage.binary_closing(g, iterations=3)  # lace left a few grey holes in the green
    lab, k = ndimage.label(g)
    if k:
        sizes = ndimage.sum(g, lab, range(1, k + 1))
        g = np.isin(lab, 1 + np.nonzero(sizes > 0.01 * sizes.max())[0])
    return ndimage.binary_fill_holes(g), lined, fit
