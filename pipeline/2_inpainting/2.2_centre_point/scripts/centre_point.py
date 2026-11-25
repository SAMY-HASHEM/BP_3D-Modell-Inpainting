"""Node 2.2 centre point: the AI puts the point where the part to edit is; the user can move it; the box follows.

The part is named in words (2.1 edit request: "boots", "the hat", "left hand"). Found like the Blender add-on's
Find part, but on the whole model and from every side:
    1. 12 photos of the model in its own colours from known cameras (2.4a views: 4 level, 4 from above, 4 from below)
    2. Grounding DINO + SAM 2.1 find the words in each photo (2.3c find_part.py, the add-on's mask AI)
    3. the photos vote: a voxel of TRELLIS.2's 64 grid is the part when most of the photos that see it say so
       (2.3b voxel_mask_from_views; every piece kept: two boots are two pieces)
    4. the centre point is the middle of the part; the box (2.3a) is fitted around it on the grid's lines, one voxel
       of room, use "part_space" (the part and the empty space around it are regenerated, everything else stays)
When the words are not found but name a region of the body (boots: the feet, a hat: the head), the rigged base
body's skeleton gives the section instead (every model is rigged before inpainting: the scenario's meeting point).

    python pipeline/2_inpainting/2.2_centre_point/scripts/centre_point.py model.glb "boots" --out <edit folder>
    python pipeline/2_inpainting/2.2_centre_point/scripts/centre_point.py --move <edit folder> --centre x y z
Writes into the edit folder:
    centre.json       the words, the centre, how it was found, the box (with use, grow, room), "moved" by the user
    part_points.npy   the part's voxels (model coordinates): for the box's "part" and "part_space"
    centre.jpg        the 12 photos: the part in red, the centre as a yellow dot, the box in blue (to check by eye)
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import re
import time

import numpy as np
from PIL import Image, ImageDraw

import cube_area  # noqa: E402  (2.3a: the box)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


SIZE = 768  # photo size: Grounding DINO and SAM see parts well at this size, 12 photos take seconds
WHOLE_FIGURE = 0.6  # a find covering more of the figure than this is the whole model, not a part: "a hat" on the bald
                    # base body was the whole body in every photo (Nov 25); such a photo does not vote
# words that mean a region of the body (the skeleton's sections, 2.3b SEGMENTS): the fallback when a part is not seen
REGIONS = {
    "head": ["head", "hat", "helmet", "cap", "crown", "hair", "hood", "face", "mask", "tiara", "ears", "horns"],
    "neck": ["neck", "collar", "scarf", "necklace", "choker"],
    "torso": ["torso", "chest", "shirt", "vest", "jacket", "coat", "top", "armour", "armor", "belly", "breastplate"],
    "shoulders": ["shoulders", "shoulder", "pauldrons", "cape"],
    "upper_arms": ["upper arms", "arms", "sleeves", "biceps"],
    "forearms": ["forearms", "forearm", "bracers", "wrists"],
    "hands": ["hands", "hand", "gloves", "glove", "fingers", "rings", "gauntlets"],
    "pelvis": ["pelvis", "hips", "belt", "waist", "skirt", "shorts"],
    "thighs": ["thighs", "thigh", "trousers", "pants", "legs"],
    "shins": ["shins", "shin", "knees", "socks", "greaves"],
    "feet": ["feet", "foot", "boots", "boot", "shoes", "shoe", "sneakers", "sandals", "toes", "heels"],
}


def region_of(words):
    """The body section the words mean, or None ("boots" -> feet, "a red hat" -> head)."""
    text = " " + re.sub(r"[^a-z ]", " ", words.lower()) + " "
    for section, names in REGIONS.items():
        if any(f" {n} " in text for n in names):
            return section
    return None


def photos(model_path, size=SIZE):
    from views12 import TWELVE, photograph
    pictures, maps = photograph(model_path, TWELVE, size, colours=True)
    return pictures, maps, TWELVE


def find_in_photos(pictures, words, figures=None, report=print):
    """The part's mask in each photo (None where it is not seen, or where the whole figure was taken for it), and a
    note per photo. figures: per photo, where the model is (its silhouette). Frees the GPU afterwards."""
    import torch
    from find_part import PartFinder, pick_device
    finder = PartFinder(pick_device(False))
    masks, notes = [], []
    for k, picture in enumerate(pictures):
        mask, note = finder.find(picture, words, [])
        if mask is not None and figures is not None:
            share = (mask & figures[k]).sum() / max(figures[k].sum(), 1)
            if share > WHOLE_FIGURE:
                mask, note = None, f"the whole figure ({share:.0%}): not a part, does not vote"
        masks.append(mask)
        notes.append(note)
    del finder
    torch.cuda.empty_cache()
    report(f"found in {sum(m is not None for m in masks)} of {len(masks)} photos")
    return masks, notes


def pieces(points, vertices):
    """How many separate pieces the part is in (two boots: 2)."""
    from scipy import ndimage
    if not len(points):
        return 0
    cells, ok = cube_area.Placement(vertices).voxels(points)
    g = np.zeros((cube_area.GRID,) * 3, bool)
    g[tuple(cells[ok].T)] = True
    return int(ndimage.label(ndimage.binary_dilation(g))[1])


def overview(pictures, masks, maps, centre, box, path, columns=4, cell=320):
    """The 12 photos in a sheet: the part red, the centre a yellow dot, the box's edges blue."""
    rows = (len(pictures) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell, rows * cell), (40, 43, 48))
    corners = cube_area.corners_of(box) if box else None
    for k, (picture, mask, f) in enumerate(zip(pictures, masks, maps)):
        im = picture.convert("RGB")
        if mask is not None:
            a = np.asarray(im).astype(float)
            a[mask] = a[mask] * 0.45 + np.array([220, 60, 50]) * 0.55
            im = Image.fromarray(a.astype(np.uint8))
        d = ImageDraw.Draw(im)
        w = im.width / 160
        if corners is not None:
            xy = f(corners)[:, :2]
            for a_, b_ in cube_area.BOX_EDGES:
                d.line([tuple(xy[a_]), tuple(xy[b_])], fill=(110, 180, 230), width=max(2, int(w)))
        if centre is not None:
            x, y = f(np.asarray([centre]))[0, :2]
            d.ellipse([x - 3 * w, y - 3 * w, x + 3 * w, y + 3 * w], fill=(245, 210, 80), outline=(30, 30, 30), width=2)
        sheet.paste(im.resize((cell, cell)), ((k % columns) * cell, (k // columns) * cell))
    sheet.save(path, quality=90)


def find(model_path, words, out, project=None, report=print):
    """The centre point of the part named by `words` on the model; writes centre.json, part_points.npy, centre.jpg
    into `out` and returns centre.json's content. project: the Inpainting project's name (its skeleton, the fallback)."""
    from voxel_mask import voxel_mask_from_views
    os.makedirs(out, exist_ok=True)
    start = time.time()
    vertices, faces = cube_area.load(model_path)
    pictures, maps, views = photos(model_path)
    from views12 import photograph
    figures = [np.isfinite(d) for d in photograph.depths]
    masks, notes = find_in_photos(pictures, words, figures, report)
    seen = sum(m is not None for m in masks)
    points, how = np.zeros((0, 3)), "none"
    if seen >= 2:
        # only the photos where it was found vote (as the add-on's Find part: a photo that missed it may just have
        # missed it); a voxel needs two of them that see it, and half of those saying yes
        voting = [k for k, m in enumerate(masks) if m is not None]
        points, _, _ = voxel_mask_from_views(model_path, [masks[k] for k in voting], [views[k] for k in voting],
                                             share=0.5, one_piece=False, least=2)
        how = "found" if len(points) else "none"
    section = region_of(words)
    rig = os.path.join(_paths.PROJECT, "playground", "outputs", "inpainting", project or "", "base_3d", "rig.npz")
    if not len(points) and section and project and os.path.isfile(rig):
        from voxel_mask import section_mask
        points, _ = section_mask(project, model_path, [section])
        how = "skeleton"
        report(f"not seen in the photos: the skeleton's {section} instead")
    result = {"words": words, "how": how, "found_in": seen, "of": len(masks), "region": section,
              "notes": notes, "moved": False, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    if len(points):
        centre = points.mean(0)
        cell = np.ptp(vertices, 0).max() / cube_area.GRID
        if how == "found":  # a part that is there: it and the empty space around it are made new, the rest stays
            box = {**cube_area.fit_box(vertices, points), "use": "part_space", "grow": 1, "room": 0.0}
        else:  # not there yet (a hat on a bald head): something is added onto the region, the region stays
            box = {**cube_area.fit_box(vertices, points, room=2), "use": "space", "grow": 0, "room": 0.0}
        if box["centre"][1] + box["size"][1] / 2 > vertices[:, 1].max() - cell:  # at the top (a hat): room above it
            box["room"] = 0.15
            if how != "found":  # and the box reaches up into it, half the region's height
                grow_up = 0.5 * np.ptp(points[:, 1])
                box["size"][1] += grow_up
                box["centre"][1] += grow_up / 2
        result.update(centre=centre.round(5).tolist(), ai_centre=centre.round(5).tolist(), box=box,
                      voxels=int(len(points)), pieces=pieces(points, vertices))
        np.save(os.path.join(out, "part_points.npy"), points)
    else:  # nothing: the middle of the model, for the user to move
        middle = (vertices.min(0) + vertices.max(0)) / 2
        size = np.ptp(vertices, 0) * 0.25
        result.update(centre=middle.round(5).tolist(), ai_centre=None, voxels=0, pieces=0,
                      box={"centre": middle.tolist(), "size": size.tolist(), "turn": [0, 0, 0], "use": "space",
                           "grow": 2, "room": 0.0})
    overview(pictures, masks, maps, result["centre"], result["box"], os.path.join(out, "centre.jpg"))
    result["seconds"] = round(time.time() - start)
    with open(os.path.join(out, "centre.json"), "w") as out_:
        json.dump(result, out_, indent=1)
    report(f"centre {result['how']}: {result['voxels']} voxels in {result['pieces']} piece(s), {result['seconds']} s")
    return result


def move(out, centre=None, box=None):
    """The user moved the point (and/or changed the box): centre.json keeps the AI's point as ai_centre. A moved
    point takes the box along (the same offset) unless a box is given."""
    path = os.path.join(out, "centre.json")
    result = read_json(path)
    if centre is not None:
        shift = np.asarray(centre, float) - np.asarray(result["centre"], float)
        result["centre"] = [float(c) for c in centre]
        if box is None:
            b = dict(result["box"])
            b["centre"] = (np.asarray(b["centre"], float) + shift).tolist()
            if b.get("corners") is not None:
                b["corners"] = (np.asarray(b["corners"], float) + shift).tolist()
            result["box"] = b
    if box is not None:
        unknown = set(box) - {"centre", "size", "turn", "corners", "use", "grow", "room"}
        if unknown:
            raise ValueError(f"a box has no {', '.join(sorted(unknown))}")
        result["box"] = {**result["box"], **box}
    result["moved"] = True
    with open(path, "w") as out_:
        json.dump(result, out_, indent=1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model", nargs="?")
    p.add_argument("words", nargs="?", help="the part to edit, in English (boots, the hat, left hand)")
    p.add_argument("--out", help="the edit's folder")
    p.add_argument("--project", help="the Inpainting project (its skeleton is the fallback)")
    p.add_argument("--move", metavar="FOLDER", help="the user moved the point: the edit's folder")
    p.add_argument("--centre", type=float, nargs=3)
    a = p.parse_args()
    if a.move:
        print(json.dumps(move(a.move, a.centre), indent=1))
        return
    if not (a.model and a.words and a.out):
        p.error("give the model, the words and --out (or --move)")
    find(a.model, a.words, a.out, a.project)


if __name__ == "__main__":
    main()
