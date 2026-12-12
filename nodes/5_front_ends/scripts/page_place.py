"""Where a part sits on the base body in the page's 3D view (place.json).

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


def place_on_base(name, part_id, base_front_i=4):
    """Where a part goes on the base body in the 3D view (the page's place.json: its height, and its centre from the
    base's centre, in base heights; the page lines up the depth): from its front picture, which shares the base
    body's frame. Also copies the model in as the part's model.glb."""
    import json
    import shutil
    folder = os.path.join(page.ROOT, name, "parts", part_id)
    base = Image.open(os.path.join(page.PROJECT, page.state(name)["sources"][base_front_i])).convert("RGB")
    bt, bb = rows(base)
    bcols = np.nonzero(silhouette(base).any(0))[0]
    bx, by, H = (bcols.min() + bcols.max()) / 2, (bt + bb) / 2, bb - bt
    a = np.asarray(Image.open(os.path.join(folder, "colour_clear.png")).getchannel("A")) > 128
    ys, xs = np.nonzero(a)
    place = {"h": (ys.max() - ys.min()) / H, "cx": ((xs.min() + xs.max()) / 2 - bx) / H,
             "cy": ((ys.min() + ys.max()) / 2 - by) / H}
    json.dump(place, open(os.path.join(folder, "place.json"), "w"))
    shutil.copy(os.path.join(folder, "3d", "shape.glb"), os.path.join(folder, "model.glb"))
    return place
