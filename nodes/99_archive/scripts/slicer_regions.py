"""The character cut into regions (the user's idea, Nov 24): no base body; the A-pose itself cut where the body and its
clothes belong together (the torso with the corset down to where the leggings start, the legs with the leggings
down to the boots, the boots, ...). Every region comes from the one picture, so they meet at their borders and fit
together by themselves.

    python nodes/99_archive/scripts/slicer_regions.py <project> <out folder> "name=words" ...
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402  (the other folders and the nodes' scripts)
import slicer_pictures as sp  # noqa: E402
import slicer_worker as w  # noqa: E402

REGION = ("This picture shows {region} cut out of a character: the parts of it that were hidden behind other things "
          "are missing. Complete only those hidden parts in the same style, colours and materials, and keep every "
          "visible part exactly as it is, at the same size and position. Nothing else in the picture. Plain flat "
          "#808080 grey background, soft even studio light, no shadow, no text.")


def all_boxes(apose, specs):
    """Every region's boxes, found once; a box found for several regions stays with the one it makes up the largest
    share of (the boot boxes came with the torso too)."""
    on_grey = Image.new("RGB", apose.size, sp.GREY)
    on_grey.paste(apose, (0, 0), apose)
    found = {name: w.boxes_for(on_grey, [words]) for name, words in specs}
    same = lambda a, b: all(abs(x - y) < 0.02 * apose.width for x, y in zip(a, b))
    kept = {}
    for name, boxes in found.items():
        keep = []
        for box in boxes:
            share = {q: sum(same(o, box) for o in other) / max(len(other), 1) for q, other in found.items()
                     if any(same(o, box) for o in other)}
            if max(share, key=share.get) == name:
                keep.append(box)
        kept[name] = keep or boxes[:1]
    w.let_go(quiet=False)
    print("boxes", kept, flush=True)
    return kept


def box_cut(apose, boxes):
    """Everything of the character inside the boxes (skin and clothes together: SAM cut only the corset from the
    torso's box, the skin above it was lost), the largest connected parts kept."""
    from scipy import ndimage
    a = np.asarray(apose.getchannel("A")) > 128
    inside = np.zeros_like(a)
    for x0, y0, x1, y1 in boxes:
        inside[int(y0):int(y1), int(x0):int(x1)] = True
    mask = a & inside
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    mask = np.isin(labels, 1 + np.flatnonzero(sizes >= 0.15 * sizes.max()))
    out = Image.new("RGBA", apose.size, (0, 0, 0, 0))
    out.paste(apose, (0, 0), Image.fromarray(mask.astype(np.uint8) * 255))
    return out


def region(apose, words, name, out, boxes, seed=1):
    cut = box_cut(apose, boxes)
    if cut is None:
        print("not found:", name, flush=True)
        return None
    cut.save(os.path.join(out, f"{name}_cut.png"))
    colour_frame, _ = sp.redo(cut, REGION.format(region=words), seed, match="colour", room=1.3)
    grey_frame, _ = sp.redo(colour_frame, sp.GREY_CLAY, seed, match="shape", room=1.2)
    g = ImageOps.grayscale(grey_frame.convert("RGB")).convert("RGBA"); g.putalpha(grey_frame.getchannel("A"))
    colour, _, grey, _, box = sp.fill(colour_frame, g)
    back, _ = sp.back(colour, words, seed)
    back_grey, _ = sp.redo(back, sp.GREY_CLAY, seed, match="shape", room=1.2)
    bg = ImageOps.grayscale(back_grey.convert("RGB")).convert("RGBA"); bg.putalpha(back_grey.getchannel("A"))
    for n, im in (("colour", colour), ("grey", grey), ("colour_back", back), ("grey_back", bg), ("colour_frame", colour_frame)):
        im.save(os.path.join(out, f"{name}_{n}.png"))
    json.dump({"box": box, "words": words}, open(os.path.join(out, f"{name}_frame.json"), "w"))
    print("made", name, box, flush=True)
    return box


if __name__ == "__main__":
    project, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    apose = Image.open(os.path.join(w.ROOT, project, "parts", "00_apose", "colour_clear.png")).convert("RGBA")
    specs = [tuple(spec.split("=", 1)) for spec in sys.argv[3:]]
    boxes = all_boxes(apose, specs)
    for name, words in specs:
        region(apose, words, name, out, boxes[name])
    sp.stop()
