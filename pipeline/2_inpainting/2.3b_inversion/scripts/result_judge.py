"""Node 2.3b's judge after inpainting: the made model next to the expected photo (2.2c), from the same side.

edit_judge.py's measures (the inpainting flow's judge of the Blender add-on's edits), on this edit's photos:
    kept   outside the mask the model must be as it was: nothing appeared or went, the colours stayed
    part   inside where the new thing is on the expected photo, the model changed
    like   around it, how close the model is to the expected photo (the shape: where there is something in one and
           nothing in the other; the colours where both have something)
pass when kept >= 85 and like (or part) >= 55; the numbers are written down either way.

    python pipeline/2_inpainting/2.3b_inversion/scripts/result_judge.py <edit folder> model_seed1.glb
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os

import numpy as np

KEEP_MIN, LIKE_MIN = 85, 55  # (part >= 30 as well was tried on Nov 26: part is not reliable yet, it was 0 for the
# night's shoulder plates and 26 for the straw hat, both made well; a model where nothing was made stays not accepted
# through change_check)
BACKGROUND = 128  # the photos' #808080


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rgba(model, view, size):
    """A photo of a model (its own colours) with its outline as alpha."""
    from PIL import Image
    from views12 import photograph
    pictures, maps = photograph(model, [tuple(view)], size, colours=True)
    alpha = (np.isfinite(photograph.depths[0]) * 255).astype(np.uint8)
    out = pictures[0].convert("RGBA")
    out.putalpha(Image.fromarray(alpha))
    return out, maps[0]


def judge(folder, model, finder=None):
    from PIL import Image
    from scipy import ndimage
    from edit_judge import measure_side
    request = read_json(os.path.join(folder, "request.json"))
    judged = read_json(os.path.join(folder, "prompt_judge.json")) if os.path.isfile(os.path.join(folder, "prompt_judge.json")) else {}
    photos = read_json(os.path.join(folder, "photos.json"))
    v = photos["views"][0]
    after = Image.open(os.path.join(folder, v["after"])).convert("RGB")
    size = after.width
    before, f = rgba(request["model"], v["view"], size)
    made, _ = rgba(model, v["view"], size)
    a = np.asarray(after, int)
    wish = Image.fromarray(np.asarray(after)).convert("RGBA")
    wish.putalpha(Image.fromarray(((np.abs(a - BACKGROUND).sum(-1) > 30) * 255).astype(np.uint8)))
    own = finder is None
    if own:
        from find_part import PartFinder, pick_device
        finder = PartFinder(pick_device(False))
    try:
        new, _ = finder.find(after, judged.get("new") or request["change"], [])
    finally:
        if own:
            del finder
            import torch
            torch.cuda.empty_cache()
    points = np.load(os.path.join(folder, "mask_points.npy"))
    xy = np.round(f(points)[:, :2]).astype(int)
    area = np.zeros((size, size), bool)
    ok = (xy >= 0).all(1) & (xy < size).all(1)
    area[xy[ok, 1], xy[ok, 0]] = True
    area = ndimage.binary_dilation(area, iterations=max(2, size // 64))
    if new is None:  # not found on the expected photo: where it differs from the photo before, inside the mask
        b = np.asarray(before.convert("RGB"), int)
        new = (np.abs(a - b).sum(-1) > 60) & area
    # where the expected photo has the figure: the model as it was (the photo keeps it) and all that is not background
    figure = (np.asarray(before)[..., 3] > 128) | (np.abs(a - BACKGROUND).sum(-1) > 24)
    m = measure_side(before, made, new, wish, area, wish_on=figure, reach=max(3, size // 100))
    like = m.get("like", m["part"])
    verdict = "pass" if m["kept"] >= KEEP_MIN and like >= LIKE_MIN else "redo"
    return {"verdict": verdict, "kept": m["kept"], "part": m["part"], "like": like, "like_shape": m.get("like_shape"),
            "like_colour": m.get("like_colour"), "psnr": m["psnr"], "view": v["view"],
            "say": f"next to the expected photo: kept {m['kept']}, like {like} ({'pass' if verdict == 'pass' else 'redo'})"}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder")
    p.add_argument("model")
    a = p.parse_args()
    print(json.dumps(judge(a.folder, a.model), indent=1))


if __name__ == "__main__":
    main()
