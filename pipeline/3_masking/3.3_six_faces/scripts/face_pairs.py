"""Node 3.3 six faces, before and after (Samy, Dec 7): every cube from its six faces (front, back, her left, her right,
top, bottom), each face twice side by side: BEFORE, the model as it is now, and AFTER, the same photo painted by the
picture model the way the model should look after the inpainting. Together they say exactly what the mask is for:
what changes from every side, and so where the mask has to go (for the AI that will judge the mask from them, and for
the user, who confirms them in the Studio's node 5 before the mask is made).

The photos are six_faces.py's (only the model around the cube, in its own colours, on #808080), painted by the same
picture model and instruction as the expected photos (2.2c expected_photo.py), told which side of the figure it sees.
The cube's outline (blue) is drawn on both for the eye; the clean photos are kept too.

Top and bottom are photographed tilted (TILT degrees: from above-front, from below-front), not straight down and up:
tried on the two boots (Dec 7), the picture model never painted a straight top or bottom view (a cut-off leg seen end
on): it drew a boot from the front, or a whole figure, wherever in the picture; tilted, it keeps the leg's shape and
puts the boot on it. And every painted face is checked (fit): the painting must stay on the part and still cover it;
else it is painted again with another seed (TRIES in all), the best one kept.

    python pipeline/3_masking/3.3_six_faces/scripts/face_pairs.py <edit folder> [--seed 1]

Writes into the edit folder: faces.json (every cube, every face: its pictures, the camera's right and up in the model,
the instruction, the fit; "key": the cubes it was made for) and faces/: pair_<cube>_<face>_{before,after}.jpg (with
the outline), pair_<cube>_<face>_{before,after}_clean.png, pair_<cube>_<face>_after_raw.png (as the picture model
painted it, before the outside was put back), pairs_<cube>.jpg (the six pairs on one sheet).
A face whose cube and instruction did not change is not painted again.
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cube_area  # noqa: E402  (3.2: the cubes)
import six_faces  # noqa: E402

SIZE = 512
FILE_NAME = {"front": "front", "back": "back", "her left": "left", "her right": "right", "top": "top", "bottom": "bottom"}
AZIMUTH = {"front": 0, "her left": 90, "back": 180, "her right": 270}  # as expected_photo's views (her left: 90)
SEEN = {"front": "from the front", "back": "from behind", "her left": "from the figure's own left side",
        "her right": "from the figure's own right side", "top": "from above and a little in front (looking down at it)",
        "bottom": "from below and a little in front (looking up at it)"}
TILT = 50  # degrees: top and bottom seen from above-front and below-front (straight on, the picture model fails)
_t = np.radians(TILT)
CAMERAS = dict(six_faces.FACES, top=((1, 0, 0), (0, np.cos(_t), -np.sin(_t)), (0, np.sin(_t), np.cos(_t))),
               bottom=((1, 0, 0), (0, np.cos(_t), np.sin(_t)), (0, -np.sin(_t), np.cos(_t))))
TRIES = 3     # paintings at most for one face, when the fit is bad
INSIDE, COVERED = 0.97, 0.6  # a good painting: this much of it on or near the part, this much of the part covered
# Outside the cube nothing can change (the mask is inside it), so the after picture keeps the before there (keep_outside):
# the picture model recoloured the model all over (the sword, Dec 7: the whole shirt steel-blue; the boots: the grey leg
# skin-coloured, from the reference picture). What it paints out over the empty background stays: a blade reaching out
# of the cube shows that the cube is too small. How much it had recoloured outside is kept as "recoloured".


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


from centre_point import boxes_key  # noqa: E402  (3.1: what the cubes were when the faces were made)


def no_side(part):
    return " ".join(w for w in part.split() if w.lower() not in ("left", "right"))


def face_instruction(request, judged, face):
    """expected_photo's instruction for this face: the side it sees for the four around (her left hand: on which side
    of the picture), a plain one from above and below (left and right mean nothing there), and what the picture is: a
    close-up of the figure's part, so the model does not draw a whole figure into it."""
    from expected_photo import instruction
    text = instruction(request, judged, (AZIMUTH.get(face, 0), 0))  # top and bottom: tilted from the front
    return (f"This is a close-up photo of one part of a 3D figure, seen {SEEN[face]}; only the figure's surface "
            f"near that part is shown, on a plain grey background. {text} Keep the close-up framing: do not draw a "
            "whole figure, do not move or zoom the camera.")


def outline(picture, box, right, up, toward):
    """The cube's outline (blue) on a copy of the picture, as six_faces draws it."""
    corners = cube_area.corners_of(box)
    centre = corners.mean(0)
    R = np.array([right, up, toward], float)
    span = np.abs((corners - centre) @ R[:2].T).max() * six_faces.FRAME
    xy = (corners - centre) @ R.T / span
    size = picture.width
    px = np.stack([(xy[:, 0] + 1) * size / 2, (1 - xy[:, 1]) * size / 2], 1)
    out = picture.copy()
    d = ImageDraw.Draw(out)
    for a, b in cube_area.BOX_EDGES:
        d.line([tuple(px[a]), tuple(px[b])], fill=(110, 180, 230), width=3)
    return out


GREY = 128  # six_faces' background


def flat_background(after, before, near=16):
    """The picture model paints its patch on a slightly other grey (a lighter square behind the part, found Dec 7):
    where the before photo is background and the after is still about grey, the after gets the background's grey
    exactly. What it painted in colour there (the new part reaching out) stays."""
    a = np.asarray(after.convert("RGB")).astype(np.int16)
    b = np.asarray(before.convert("RGB").resize(after.size)).astype(np.int16)
    background = (np.abs(b - GREY) <= 3).all(2)
    greyish = (np.abs(a - GREY) <= near).all(2) & (a.max(2) - a.min(2) <= 10)
    a[background & greyish] = GREY
    return Image.fromarray(a.astype(np.uint8))


def cube_outline(box, right, up, toward, size):
    """The cube's outline in a face photo (as six_faces frames it): a picture of size x size, True inside."""
    from scipy.spatial import ConvexHull
    corners = cube_area.corners_of(box)
    centre = corners.mean(0)
    R = np.array([right, up, toward], float)
    span = np.abs((corners - centre) @ R[:2].T).max() * six_faces.FRAME
    xy = (corners - centre) @ R.T / span
    px = np.stack([(xy[:, 0] + 1) * size / 2, (1 - xy[:, 1]) * size / 2], 1)
    hull = px[ConvexHull(px).vertices]
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in hull], fill=255)
    return np.asarray(m) > 0


def keep_outside(before, after, inside_cube):
    """The after picture with the before outside the cube's outline (a soft edge), except what is painted out over the
    empty background. inside_cube: True inside the outline, the pictures' size."""
    from PIL import ImageFilter
    from scipy import ndimage
    A = np.asarray(after.convert("RGB")).astype(np.float32)
    B = np.asarray(before.convert("RGB").resize(after.size)).astype(np.float32)
    grow = max(2, after.width // 64)
    cube = Image.fromarray((ndimage.binary_dilation(inside_cube, iterations=grow) * 255).astype(np.uint8))
    alpha = np.asarray(cube.filter(ImageFilter.GaussianBlur(grow / 2)), np.float32) / 255
    over_background = (np.abs(B - GREY) <= 3).all(2) & ~(np.abs(A - GREY) <= 12).all(2)
    alpha = np.maximum(alpha, over_background)[..., None]
    return Image.fromarray((B * (1 - alpha) + A * alpha).round().clip(0, 255).astype(np.uint8))


def fit(before, after, inside_cube=None):
    """How well a painting keeps to the part: (inside, covered, kept). inside: the share of what is painted that lies
    on or near (12 of 256 pixels) the part in the before photo; covered: the share of the part still painted over; kept:
    the share of the model outside the cube's outline (inside_cube: True inside it, 256 x 256) whose colour stayed. A
    whole figure drawn into the picture, or a boot somewhere else, has little inside or covers little; the whole model
    recoloured keeps little."""
    from scipy import ndimage
    A = np.asarray(after.convert("RGB").resize((256, 256))).astype(int)
    B = np.asarray(before.convert("RGB").resize((256, 256))).astype(int)
    b, a = ~((np.abs(B - GREY) <= 12).all(2)), ~((np.abs(A - GREY) <= 12).all(2))
    near = ndimage.binary_dilation(b, iterations=12)
    inside = round(float(1 - (a & ~near).sum() / max(1, a.sum())), 3)
    covered = round(float((b & a).sum() / max(1, b.sum())), 3)
    kept = 1.0
    if inside_cube is not None:
        out = b & ~ndimage.binary_dilation(inside_cube, iterations=6)  # the model outside the cube (a little room)
        if out.sum() > 200:
            kept = round(float((np.abs(A - B).mean(2)[out] <= 40).mean()), 3)
    return inside, covered, kept


def clean_photos(mesh, colours, box, size=SIZE):
    """six_faces' photos of one cube without the outline (top and bottom tilted), only the triangles that face the
    camera (the body around the cube is cut open: seen from the far side its dark inside confused the picture model,
    the gloves Dec 7): [(face, picture, right, up, toward)]."""
    photos = six_faces.photograph_cube(mesh, colours, box, size, outline=False, faces=CAMERAS, cull=True)
    return [(name, picture, right, up, np.cross(right, up)) for name, picture, right, up in photos]


def font(size=18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def pair_sheet(rows, path, label, cell=256):
    """The six pairs of one cube on one sheet: per row a face, before | after."""
    head = 62
    s = Image.new("RGB", (2 * cell + 120, head + len(rows) * cell), (40, 43, 48))
    d = ImageDraw.Draw(s)
    label = label if len(label) <= 58 else label[:57] + "…"  # one line: the sheet is narrow
    d.text((8, 8), label, fill=(220, 224, 230), font=font(16))
    d.text((120 + cell // 2 - 26, 36), "before", fill=(245, 210, 80), font=font(16))
    d.text((120 + cell + cell // 2 - 20, 36), "after", fill=(245, 210, 80), font=font(16))
    for k, (face, before, after) in enumerate(rows):
        y = head + k * cell
        d.text((8, y + cell // 2 - 10), face, fill=(220, 224, 230), font=font(16))
        if face in ("top", "bottom"):
            d.text((8, y + cell // 2 + 12), f"tilted {TILT}°", fill=(150, 156, 165), font=font(13))
        s.paste(before.resize((cell, cell)), (120, y))
        s.paste(after.resize((cell, cell)), (120 + cell, y))
    s.save(path, quality=90)
    return path


def make(folder, seed=1, report=print, paint=None):
    """The before / after pairs of every cube of the edit in `folder`. Returns faces.json's content.
    paint(picture, instruction, seed, reference) -> picture: the picture model (picture_tools.edit); a test gives its
    own."""
    import trimesh
    request = read_json(os.path.join(folder, "request.json"))
    judged = read_json(os.path.join(folder, "prompt_judge.json")) if os.path.isfile(os.path.join(folder, "prompt_judge.json")) else {}
    points = read_json(os.path.join(folder, "points.json"))
    boxes = [o["box"] for o in points["points"]]
    out_dir = os.path.join(folder, "faces")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(folder, "faces.json")
    old = read_json(path) if os.path.isfile(path) else {}
    done_before = {f["id"]: f for c in old.get("cubes", []) for f in c.get("faces", [])}
    reference = Image.open(os.path.join(folder, request["picture"])).convert("RGB") if request.get("picture") else None
    mesh = trimesh.load(request["model"], force="mesh")
    try:
        colours = np.asarray(mesh.visual.to_color().vertex_colors, np.float32)[:, :3]
    except Exception:  # noqa: BLE001 (no colours: clay)
        colours = np.full((len(mesh.vertices), 3), 200, np.float32)
    result = {"key": boxes_key(boxes), "seed": seed, "cubes": [], "made": None, "part": request["part"],
              "change": request["change"]}
    painted = 0
    start = time.time()
    total = 6 * len(boxes)
    for k, box in enumerate(boxes):
        cube = {"index": k, "box": box, "faces": []}
        result["cubes"].append(cube)
        rows = []
        for face, picture, right, up, toward in clean_photos(mesh, colours, box):
            name = f"pair_{k + 1}_{FILE_NAME[face]}"
            text = face_instruction(request, judged, face)
            fid = f"{k}:{face}"
            key = hashlib.sha1(json.dumps([boxes_key([box]), text, seed, TILT, TRIES, "cull", "outside"]).encode()).hexdigest()[:16]
            files = {w: f"faces/{name}_{w}.jpg" for w in ("before", "after")}
            files.update({w + "_clean": f"faces/{name}_{w}_clean.png" for w in ("before", "after")})
            files["after_raw"] = f"faces/{name}_after_raw.png"
            was = done_before.get(fid)
            how = (was or {}).get("fit")
            if not (was and was.get("key") == key and all(os.path.isfile(os.path.join(folder, f)) for f in files.values())):
                picture.save(os.path.join(folder, files["before_clean"]))
                report(f"3.3 cube {k + 1}, {face}: painting the after ({len(cube['faces']) + 1 + 6 * k} of {total})")
                if paint is None:
                    import picture_tools as pt
                    paint = pt.edit
                best = None
                for t in range(TRIES):  # another seed while the painting does not keep to the part
                    s_ = seed + 100 * t
                    after = paint(picture, text, s_, reference)
                    raw = flat_background(after.convert("RGB").resize(picture.size, Image.LANCZOS), picture)
                    after = keep_outside(picture, raw, cube_outline(box, right, up, toward, picture.width))
                    inside, covered, kept = fit(picture, raw, cube_outline(box, right, up, toward, 256))
                    inside, covered, _ = fit(picture, after)
                    good = inside >= INSIDE and covered >= COVERED
                    score = inside * covered
                    if best is None or (good, score) > (best[1]["good"], best[1]["score"]):
                        best = (after, {"inside": inside, "covered": covered, "recoloured": round(1 - kept, 3),
                                        "good": good, "score": round(score, 3), "seed": s_, "tries": t + 1}, raw)
                    best[1]["tries"] = t + 1
                    if good:
                        break
                    report(f"   {face}: the painting does not keep to the part (inside {inside}, covered {covered}): again")
                after, how, raw = best
                after.save(os.path.join(folder, files["after_clean"]))
                raw.save(os.path.join(folder, files["after_raw"]))  # as the picture model painted it
                outline(picture, box, right, up, toward).save(os.path.join(folder, files["before"]), quality=92)
                outline(after, box, right, up, toward).save(os.path.join(folder, files["after"]), quality=92)
                painted += 1
            before_img = Image.open(os.path.join(folder, files["before"])).convert("RGB")
            after_img = Image.open(os.path.join(folder, files["after"])).convert("RGB")
            rows.append((face, before_img, after_img))
            cube["faces"].append({"id": fid, "face": face, "key": key, "instruction": text, "fit": how, **files,
                                  "right": [float(v) for v in right], "up": [float(v) for v in up]})
            result["made"] = None
            write_json(path, result)  # face by face: the Studio shows them as they come
        cube["sheet"] = f"faces/pairs_{k + 1}.jpg"
        pair_sheet(rows, os.path.join(folder, cube["sheet"]), f"cube {k + 1}: {request['part']} -> {request['change']}")
    if painted and paint is not None and getattr(paint, "__module__", "") == "picture_tools":
        import picture_tools as pt
        pt.stop()  # the GPU free again for the mask judge and VoxHammer
    result["made"] = time.strftime("%Y-%m-%d %H:%M:%S")
    result["painted"] = painted
    result["tilt"] = TILT
    result["poor"] = [f["id"] for c in result["cubes"] for f in c["faces"] if f.get("fit") and not f["fit"]["good"]]
    result["seconds"] = round(time.time() - start)
    write_json(path, result)
    report(f"3.3 six faces: {len(boxes)} cube(s), {painted} painted, {result['seconds']} s")
    return result


def fresh(folder):
    """faces.json is there, finished, and made for the cubes as they are now."""
    path = os.path.join(folder, "faces.json")
    if not os.path.isfile(path):
        return False
    faces = read_json(path)
    points = read_json(os.path.join(folder, "points.json"))
    return bool(faces.get("made")) and faces.get("key") == boxes_key([o["box"] for o in points["points"]])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="the edit's folder")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(make(a.folder, a.seed), indent=1)[:2000])


if __name__ == "__main__":
    main()
