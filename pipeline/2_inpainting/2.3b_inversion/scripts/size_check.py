"""The judge's size check: how much bigger a new model is than the old one, height by height.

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



def size_check(before_path, after_path, steps=24, limit=0.04):
    """How much bigger the new model is than the old one, height by height (the user, Nov 25: "the new part is
    bigger, the head swims inside it"): at each height the body's width (across the torso, arms left out by keeping
    near the middle) and depth, before and after, in shares of the model's height. Returns the rows and the heights
    where the new one is bigger than `limit` (outfit room included) in width or depth."""
    import trimesh
    a = trimesh.load(before_path, force="mesh"); b = trimesh.load(after_path, force="mesh")
    lo, hi = a.bounds
    H = hi[1] - lo[1]
    rows_, big = [], []
    for k in range(steps):
        y = lo[1] + (k + 0.5) / steps * H
        def size(m):
            v = m.vertices[np.abs(m.vertices[:, 1] - y) < 0.004 * H]
            v = v[np.abs(v[:, 0] - (lo[0] + hi[0]) / 2) < 0.12 * H] if len(v) else v
            return (np.ptp(v[:, 0]) / H, np.ptp(v[:, 2]) / H) if len(v) > 10 else (0.0, 0.0)
        (wa, da), (wb, db) = size(a), size(b)
        rows_.append(((k + 0.5) / steps, wa, da, wb, db))
        if wb - wa > limit or db - da > limit:
            big.append(round((k + 0.5) / steps, 2))
    return rows_, big
