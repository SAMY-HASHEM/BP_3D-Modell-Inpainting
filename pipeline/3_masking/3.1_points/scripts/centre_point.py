"""Node 3.1 points: one point for every object of the edit (two boots: two points), each with its own cube.

The part is named in words (2.1 edit request: "boots", "the hat", "left hand"). Found like the Blender add-on's
Find part, but on the whole model and from every side:
    1. 12 photos of the model in its own colours from known cameras (2.4a views: 4 level, 4 from above, 4 from below)
    2. SAM 3.1 find the words in each photo (2.3c find_part.py, the add-on's mask AI)
    3. the photos vote: a voxel of TRELLIS.2's 64 grid is the part when most of the photos that see it say so
       (2.3b voxel_mask_from_views; every piece kept: two boots are two pieces)
    4. the part is split into its pieces (two boots are two pieces; feet that touch are split at the body's middle);
       as many as the prompt judge counted (2.1) are kept, each gets a point in its middle and its own cube (3.2),
       fitted on the grid's lines with one voxel of room; the mask's use "part_space" (the part and the empty space
       around it are made new, everything else stays)
When the words are not found but name a region of the body (boots: the feet, a hat: the head), the rigged base
body's skeleton gives the section instead (every model is rigged before inpainting: the scenario's meeting point).

    python pipeline/3_masking/3.1_points/scripts/centre_point.py model.glb "boots" --out <edit folder> [--objects 2]
    python pipeline/3_masking/3.1_points/scripts/centre_point.py --move <edit folder> --point 0 --centre x y z
Writes into the edit folder:
    points.json       the words, how they were found, every object's point and cube, the mask's settings (use, grow,
                      room), "moved" by the user
    part_points.npy   the part's voxels (model coordinates), part_piece.npy which object each belongs to
    points.jpg        the 12 photos: the part in red, the points yellow, the cubes blue (to check by eye)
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

import cube_area  # noqa: E402  (3.2: the cubes)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


SIZE = 768  # photo size: SAM 3.1 sees parts well at this size, 12 photos take seconds
WHOLE_FIGURE = 0.6  # a find covering more of the figure than this is the whole model, not a part: "a hat" on the bald
                    # base body was the whole body in every photo (Nov 25); such a photo does not vote
# words that mean a region of the body (the skeleton's sections, 2.3b SEGMENTS): the fallback when a part is not seen
REGIONS = {
    "head": ["head", "hat", "helmet", "cap", "crown", "hair", "hood", "face", "mask", "tiara", "ears", "horns"],
    "neck": ["neck", "collar", "scarf", "necklace", "choker"],
    "torso": ["torso", "chest", "shirt", "vest", "jacket", "coat", "top", "armour", "armor", "belly", "breastplate",
              "back", "backpack", "spine"],  # the night's backpack: "back" was no region, the point fell in the middle
    "shoulders": ["shoulders", "shoulder", "pauldrons", "cape"],
    "upper_arms": ["upper arms", "arms", "sleeves", "biceps"],
    "forearms": ["forearms", "forearm", "bracers", "wrists"],
    "hands": ["hands", "hand", "gloves", "glove", "fingers", "rings", "gauntlets"],
    "pelvis": ["pelvis", "hips", "belt", "waist", "skirt", "shorts"],
    "thighs": ["thighs", "thigh", "trousers", "pants", "legs"],
    "shins": ["shins", "shin", "knees", "socks", "greaves"],
    "feet": ["feet", "foot", "boots", "boot", "shoes", "shoe", "sneakers", "sandals", "toes", "heels"],
}
PAIRS = {"feet", "hands", "forearms", "upper_arms", "shins", "thighs", "shoulders"}  # left and right: two objects


def region_of(words):
    """The body section the words mean, or None ("boots" -> feet, "a red hat" -> head)."""
    text = " " + re.sub(r"[^a-z ]", " ", words.lower()) + " "
    for section, names in REGIONS.items():
        if any(f" {n} " in text for n in names):
            return section
    return None


def side_of(words):
    """"left" or "right" when the words name one side ("right hand"), else None: the character's own side (glTF: x
    is her left, so her right hand is at -x and on the left of a photo from the front)."""
    text = " " + re.sub(r"[^a-z ]", " ", words.lower()) + " "
    sides = [s for s in ("left", "right") if f" {s} " in text]
    return sides[0] if len(sides) == 1 else None


def one_side(points, vertices, side):
    """Only the points on the character's `side` of the body's middle."""
    middle = (vertices.min(0)[0] + vertices.max(0)[0]) / 2
    return points[points[:, 0] >= middle] if side == "left" else points[points[:, 0] < middle]


def photos(model_path, size=SIZE):
    from views12 import TWELVE, photograph
    pictures, maps = photograph(model_path, TWELVE, size, colours=True)
    return pictures, maps, TWELVE


def in_straight_band(points, masks, maps, views, report=print, margin=0.03):
    """Only the points within the height the part has on the photos straight from the front and from behind (where
    those found it): the photos from the sides and from above took Furia's white shirt for her white trousers too, so
    the jeans' mask held the whole shirt (Nov 30); straight from the front the trousers end at the belt. margin: a
    share of the photo's height."""
    if not len(points):
        return points
    keep, used = np.zeros(len(points), bool), 0
    for k, v in enumerate(views):
        if tuple(v) not in ((0, 0), (180, 0)) or masks[k] is None:
            continue
        rows = np.flatnonzero(masks[k].any(1))
        if not len(rows):
            continue
        size = masks[k].shape[0]
        y = maps[k](points)[:, 1]
        keep |= (y >= rows.min() - margin * size) & (y <= rows.max() + margin * size)
        used += 1
    if not used or keep.all():
        return points
    report(f"3.1 {int((~keep).sum())} of {len(points)} points outside the part's height on the straight photos: dropped")
    return points[keep]


CLEARER = [(r"\b(?<!bow )tie\b", "necktie")]  # words the part finder mixes up: Furia's "tie" was found on her belt
# and the back of her trousers, and most of the torso was made again (Nov 30)


def clearer(words):
    """The words for the part finder, with the ones it mixes up said clearly."""
    for pattern, better in CLEARER:
        words = re.sub(pattern, better, words)
    return words


def find_in_photos(pictures, words, figures=None, report=print):
    """The part's mask in each photo (None where it is not seen, or where the whole figure was taken for it), and a
    note per photo. figures: per photo, where the model is (its silhouette). Frees the GPU afterwards."""
    import torch
    from find_part import finder, pick_device
    finder = finder(pick_device(False))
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


def where_words(words):
    """"high" when the words put the part on the head or on top ("the slice of toast on its head"), "low" on the feet or
    the floor, else None: which of several found pieces is meant (the toaster has toast on its head, in its hand and on
    the floor; the biggest, in the hand, was taken for the one on its head, Nov 30)."""
    m = re.search(r"\b(?:on|in|at|under|around)\s+(?:its|his|her|their|the)\s+(.*)", words.lower())
    if not m:
        return None
    place = region_of(m.group(1)) or ("high" if re.search(r"\btop\b", m.group(1)) else
                                       "low" if re.search(r"\b(floor|ground)\b", m.group(1)) else None)
    return {"head": "high", "high": "high", "feet": "low", "low": "low"}.get(place)


PAIR_BIGGER = 3  # a pair's first piece this many times the next: the two touching as one, split


def split(points, vertices, expected=None, region=None, prefer=None):
    """The part's points as pieces (labels per point, -1 for specks and pieces beyond the expected number), biggest
    first. Feet that touch are one piece: when the prompt judge expects two of a left-right pair, it is split at the
    body's middle."""
    from scipy import ndimage
    label = np.full(len(points), -1)
    if not len(points):
        return label, 0
    place = cube_area.Placement(vertices)
    cells, ok = place.voxels(points)
    g = np.zeros((cube_area.GRID,) * 3, bool)
    g[tuple(cells[ok].T)] = True
    lab, k = ndimage.label(ndimage.binary_dilation(g))
    per_point = np.where(ok, lab[tuple(np.clip(cells, 0, cube_area.GRID - 1).T)], 0)
    sizes = np.bincount(per_point, minlength=k + 1)[1:]
    order = [i + 1 for i in np.argsort(-sizes) if sizes[i] >= max(8, 0.1 * sizes.max())]
    if prefer and len(order) > 1:  # the words say where: the highest (or lowest) piece first
        height = {i: float(np.median(points[per_point == i][:, 1])) for i in order}
        order.sort(key=lambda i: -height[i] if prefer == "high" else height[i])
    if expected == 2 and region in PAIRS and len(order) > 1:  # the pair touching as one piece, far bigger than the
        # next (the toaster's feet: 1,691 points, a lump behind its body 244, taken as the second foot, Nov 30): split it
        first, second = points[per_point == order[0]], points[per_point == order[1]]
        apart = abs(float(np.median(second[:, 1]) - np.median(first[:, 1])))  # a pair's two sit at one height
        if len(first) >= PAIR_BIGGER * len(second) or apart > float(np.ptp(first[:, 1])):
            order = order[:1]
    if expected and len(order) < expected and (region in PAIRS or expected == 2) and order:
        whole = per_point == order[0]  # one piece for a pair: her left and her right, at the piece's own middle (the
        x = points[whole][:, 0]        # model's middle is off to one side when it holds something: the toaster)
        middle = (x.min() + x.max()) / 2
        for n, side in enumerate((points[:, 0] >= middle, points[:, 0] < middle)):
            label[whole & side] = n
        return label, 2
    for n, piece in enumerate(order[:expected] if expected else order):
        label[per_point == piece] = n
    return label, int(label.max() + 1)


def overview(pictures, masks, maps, centres, boxes, path, columns=4, cell=320):
    """The 12 photos in a sheet: the part red, the points yellow dots, the cubes' edges blue."""
    rows = (len(pictures) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell, rows * cell), (40, 43, 48))
    for k, (picture, mask, f) in enumerate(zip(pictures, masks, maps)):
        im = picture.convert("RGB")
        if mask is not None:
            a = np.asarray(im).astype(float)
            a[mask] = a[mask] * 0.45 + np.array([220, 60, 50]) * 0.55
            im = Image.fromarray(a.astype(np.uint8))
        d = ImageDraw.Draw(im)
        w = im.width / 160
        for box in boxes:
            xy = f(cube_area.corners_of(box))[:, :2]
            for a_, b_ in cube_area.BOX_EDGES:
                d.line([tuple(xy[a_]), tuple(xy[b_])], fill=(110, 180, 230), width=max(2, int(w)))
        for centre in centres:
            x, y = f(np.asarray([centre]))[0, :2]
            d.ellipse([x - 3 * w, y - 3 * w, x + 3 * w, y + 3 * w], fill=(245, 210, 80), outline=(30, 30, 30), width=2)
        sheet.paste(im.resize((cell, cell)), ((k % columns) * cell, (k // columns) * cell))
    sheet.save(path, quality=90)


def cube_for(vertices, piece, how):
    """One object's cube: around it on the grid's lines (one voxel of room for a part that is there, two for one to
    add); at the model's top (a hat) it reaches up by half its height."""
    box = cube_area.fit_box(vertices, piece, room=1 if how == "found" else 2)
    cell = np.ptp(vertices, 0).max() / cube_area.GRID
    top = box["centre"][1] + box["size"][1] / 2 > vertices[:, 1].max() - cell
    if top and how != "found":
        up = 0.5 * float(np.ptp(piece[:, 1]))
        box["size"][1] += up
        box["centre"][1] += up / 2
    return box, top


def find(model_path, words, out, project=None, expected=None, report=print):
    """Every object of the part named by `words` on the model: its point and its cube. expected: how many objects the
    prompt judge counted (2.1; two boots: 2). Writes points.json, part_points.npy, part_piece.npy, points.jpg into
    `out` and returns points.json's content. project: the Inpainting project's name (its skeleton, the fallback)."""
    from voxel_mask import voxel_mask_from_views
    os.makedirs(out, exist_ok=True)
    start = time.time()
    vertices, faces = cube_area.load(model_path)
    pictures, maps, views = photos(model_path)
    from views12 import photograph
    figures = [np.isfinite(d) for d in photograph.depths]
    masks, notes = find_in_photos(pictures, clearer(words), figures, report)
    seen = sum(m is not None for m in masks)
    points, how = np.zeros((0, 3)), "none"
    if seen >= 2:
        # only the photos where it was found vote (as the add-on's Find part: a photo that missed it may just have
        # missed it); a voxel needs two of them that see it, and half of those saying yes
        voting = [k for k, m in enumerate(masks) if m is not None]
        points, _, _ = voxel_mask_from_views(model_path, [masks[k] for k in voting], [views[k] for k in voting],
                                             share=0.5, one_piece=False, least=2)
        points = in_straight_band(points, masks, maps, views, report)
        how = "found" if len(points) else "none"
    section = region_of(words)
    rig = os.path.join(_paths.PROJECT, "playground", "outputs", "inpainting", project or "", "base_3d", "rig.npz")
    if not len(points) and section and project and os.path.isfile(rig):
        from voxel_mask import section_mask
        points, _ = section_mask(project, model_path, [section])
        how = "skeleton"
        report(f"not seen in the photos: the skeleton's {section} instead")
    side = side_of(words) if section in PAIRS else None
    if side and len(points):  # "right hand": the skeleton (and a find on the photos) has both; keep her right one
        points = one_side(points, vertices, side)
        report(f"only her {side} side")
    prefer = where_words(words) or {"feet": "low", "head": "high"}.get(section)  # the feet are the lowest piece (a
    # lump behind the toaster's body had more voxels than its feet and was taken as one foot, Nov 30)
    label, count = split(points, vertices, expected, section, prefer)
    if prefer and count:
        report(f"3.1 the words say where: the {'highest' if prefer == 'high' else 'lowest'} piece first")
    result = {"words": words, "how": how, "found_in": seen, "of": len(masks), "region": section, "notes": notes,
              "expected": expected, "found_objects": count, "moved": False, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    objects, at_top = [], False
    for n in range(count):
        piece = points[label == n]
        box, top = cube_for(vertices, piece, how)
        at_top |= top
        centre = piece.mean(0).round(5).tolist()
        objects.append({"centre": centre, "ai_centre": centre, "box": box, "ai_box": box, "voxels": int(len(piece))})
    if not objects:  # nothing: one point in the model's middle, for the user to move
        middle = ((vertices.min(0) + vertices.max(0)) / 2).round(5).tolist()
        box = {"centre": middle, "size": (np.ptp(vertices, 0) * 0.25).tolist(), "turn": [0, 0, 0]}
        objects = [{"centre": middle, "ai_centre": None, "box": box, "ai_box": box, "voxels": 0}]
    result["points"] = objects
    # found: the part and the space around it; from the skeleton (not seen, its outline unknown): all in the cube, so
    # the part itself is made new too (the knife hand, Nov 26: "space" kept the hand and nothing changed). Something
    # added onto the body (a hat) gets "space" in make_mask.
    result["mask"] = {"use": "part_space" if how == "found" else "all", "grow": 1 if how == "found" else 0,
                      "room": 0.0}  # not 0.15 at the top (at_top): with room VoxHammer emptied the head and made no hat;
                                      # with none the straw hat came out right, a little lower (night of Nov 26)
    np.save(os.path.join(out, "part_points.npy"), points[label >= 0] if len(points) else points)
    np.save(os.path.join(out, "part_piece.npy"), label[label >= 0] if len(points) else label)
    overview(pictures, masks, maps, [o["centre"] for o in objects], [o["box"] for o in objects],
             os.path.join(out, "points.jpg"))
    result["seconds"] = round(time.time() - start)
    write_json(os.path.join(out, "points.json"), result)
    report(f"points: {count} object(s) {how}" + (f" of {expected} expected" if expected else "") + f", {result['seconds']} s")
    return result


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


# The Studio's two steps (Samy, Dec 7): 3 Centre point (the points alone, confirmed), then 4 Area cube (the cube around
# each confirmed point, confirmed), then Make. points.json's "confirmed": {"points": bool, "cubes": bool}; a point moved
# alone, added or removed takes both back; a cube changed (its point moved with it: point and cube are one body, Samy,
# Dec 7) or the mask's settings changed take only the cubes back. Then (Samy, Dec 7) 5 Six faces (before and after
# from every side of every cube, confirmed) and 6 Mask (the mask made and shown red, confirmed); a step taken back takes
# every step after it back too. Kept by the mask judge
# (it rewrites the whole file), so a Make that has to be redone starts from what was confirmed.
STEPS = ("points", "cubes", "faces", "mask")


def unconfirm(result, step):
    """`step` and every step after it are no longer confirmed."""
    confirmed = dict(result.get("confirmed") or {})
    for s in STEPS[STEPS.index(step):]:
        confirmed[s] = False
    result["confirmed"] = confirmed


def confirm(out, step, on=True):
    """The user confirmed (on) or took back (not on) a step (STEPS); each only after the one before it."""
    if step not in STEPS:
        raise ValueError(f"confirm one of {', '.join(STEPS)}")
    path = os.path.join(out, "points.json")
    result = read_json(path)
    if not on:
        unconfirm(result, step)
    else:
        confirmed = dict(result.get("confirmed") or {})
        before = STEPS[STEPS.index(step) - 1] if STEPS.index(step) else None
        if before and not confirmed.get(before):
            raise ValueError({"points": "confirm the centre points first (3)", "cubes": "confirm the area cubes first (4)",
                              "faces": "confirm the six faces first (5)"}[before])
        confirmed[step] = True
        result["confirmed"] = confirmed
    write_json(path, result)
    return result


def boxes_key(boxes):
    """A fingerprint of the cubes (rounded: a cube saved again unchanged is the same cube): what the six faces and the
    mask were made for."""
    import hashlib
    def r(v):
        return None if v is None else np.round(np.asarray(v, float), 4).tolist()
    plain = [{k: r(b.get(k)) for k in ("centre", "size", "turn", "corners")} for b in boxes]
    return hashlib.sha1(json.dumps(plain, sort_keys=True).encode()).hexdigest()[:16]


def mask_key(result):
    """The cubes and the mask's settings: what a mask was made from (make_mask: the same key, the mask is not made
    again; a confirmation rewriting points.json does not count)."""
    import hashlib
    return hashlib.sha1((boxes_key([o["box"] for o in result["points"]]) +
                         json.dumps(result.get("mask"), sort_keys=True) +
                         str(result.get("paint_key") or "")).encode()).hexdigest()[:16]  # the paint too (3.0 brush)


def size_of(box):
    """A cube's size along x, y, z (a shaped one: what its corners span)."""
    if box.get("corners") is not None:
        return np.ptp(np.asarray(box["corners"], float), 0).tolist()
    return [float(v) for v in box["size"]]


def add(out, centre):
    """The user added a point (an object the AI missed: the second boot). Its cube: as big as the nearest point's,
    unturned, around it; the AI has no point of its own for it (ai_centre None), its cube is that first cube."""
    centre = [float(c) for c in centre]
    if len(centre) != 3:
        raise ValueError("a point is three numbers")
    path = os.path.join(out, "points.json")
    result = read_json(path)
    near = min(result["points"], key=lambda o: float(np.linalg.norm(np.subtract(o["centre"], centre))), default=None)
    box = {"centre": centre, "size": size_of(near["box"]) if near else [0.2, 0.2, 0.2], "turn": [0, 0, 0], "corners": None}
    result["points"].append({"centre": centre, "ai_centre": None, "box": box, "ai_box": box, "voxels": 0, "added": True})
    result["moved"] = True
    unconfirm(result, "points")
    write_json(path, result)
    return result


def remove(out, index):
    """The user removed point `index` and its cube (one the AI found twice). The last one stays: move it instead."""
    path = os.path.join(out, "points.json")
    result = read_json(path)
    if not 0 <= int(index) < len(result["points"]):
        raise ValueError(f"there is no object {index}")
    if len(result["points"]) == 1:
        raise ValueError("the last point stays: move it instead")
    result["points"].pop(int(index))
    result["moved"] = True
    unconfirm(result, "points")
    write_json(path, result)
    return result


def move(out, index=0, centre=None, box=None, mask=None):
    """The user moved object `index`'s point and/or changed its cube, or changed the mask's settings. points.json keeps
    the AI's point and cube (ai_centre, ai_box). A moved point takes its cube along unless a cube is given. A point
    moved alone takes back the confirmed points (and cubes); a cube changed (with its point: one body) or the mask
    changed, only the confirmed cubes."""
    path = os.path.join(out, "points.json")
    result = read_json(path)
    if not 0 <= int(index) < len(result["points"]):
        raise ValueError(f"there is no object {index}")
    one = result["points"][int(index)]
    if centre is not None:
        shift = np.asarray(centre, float) - np.asarray(one["centre"], float)
        if np.abs(shift).max() > 1e-6:
            unconfirm(result, "points" if box is None else "cubes")
        one["centre"] = [float(c) for c in centre]
        if box is None:
            b = dict(one["box"])
            b["centre"] = (np.asarray(b["centre"], float) + shift).tolist()
            if b.get("corners") is not None:
                b["corners"] = (np.asarray(b["corners"], float) + shift).tolist()
            one["box"] = b
    if box is not None:
        unknown = set(box) - {"centre", "size", "turn", "corners"}
        if unknown:
            raise ValueError(f"a cube has no {', '.join(sorted(unknown))}")
        if {**one["box"], **box} != one["box"]:
            unconfirm(result, "cubes")
        one["box"] = {**one["box"], **box}
    if mask is not None:
        unknown = set(mask) - {"use", "grow", "room"}
        if unknown:
            raise ValueError(f"the mask has no {', '.join(sorted(unknown))}")
        if {**result["mask"], **mask} != result["mask"]:
            unconfirm(result, "cubes")
        result["mask"] = {**result["mask"], **mask}
    result["moved"] = True
    write_json(path, result)
    return result


def boxes_of(result):
    """The cubes of points.json with the mask's settings, as cube_area.mask takes them."""
    return {"boxes": [o["box"] for o in result["points"]], **result["mask"]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model", nargs="?")
    p.add_argument("words", nargs="?", help="the part to edit, in English (boots, the hat, left hand)")
    p.add_argument("--out", help="the edit's folder")
    p.add_argument("--objects", type=int, help="how many objects the prompt judge counted")
    p.add_argument("--project", help="the Inpainting project (its skeleton is the fallback)")
    p.add_argument("--move", metavar="FOLDER", help="the user moved a point: the edit's folder")
    p.add_argument("--point", type=int, default=0)
    p.add_argument("--centre", type=float, nargs=3)
    a = p.parse_args()
    if a.move:
        print(json.dumps(move(a.move, a.point, a.centre), indent=1))
        return
    if not (a.model and a.words and a.out):
        p.error("give the model, the words and --out (or --move)")
    find(a.model, a.words, a.out, a.project, a.objects)


if __name__ == "__main__":
    main()
