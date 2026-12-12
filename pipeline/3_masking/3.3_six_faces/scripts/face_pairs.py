"""Node 3.3 six faces, before and after (Samy, Dec 7): every cube seen through its six faces (front, back, her left,
her right, top, bottom), each face twice side by side: BEFORE, what is inside the cube now, and AFTER, what it should
look like after the inpainting. Together they say exactly what the mask is for: what changes, seen from every side
(for the AI that will judge the mask from them, and for the user, who confirms them in the Studio's node 5).

"Like I have the cube in my hand and look only at it" (Samy, Dec 7 morning): the BEFORE is the model cut at the
cube's six walls (every triangle clipped, inside_only), seen straight through one face, the picture exactly that
face's square (orthographic: no perspective, the same scale on every face).

The AFTER is painted on the WHOLE figure, not on the close-up. Tried on sad_toaster123 (toast -> knife), the picture
model could not read a close-up of a cube: the toast there is a pale blue slab, and it drew a new hand with real toast,
or pasted a small figure in. A whole figure it understands. So for each face's direction the whole figure is drawn
(orthographic, along the cube's own axes), painted the way it should look (2.2c expected_photo's instruction), checked
by the photo judge (Qwen3-VL: changed where asked, into what was asked, on the right side of the picture), painted
again with another seed when not (TRIES in all, the best kept), and cut to the cube face's square. Cubes that are not
turned share the six directions: six paintings per edit however many cubes, and a cube moved or resized costs no
painting at all (only the cut). What stands in front of the cube from a side (the head over a hand, seen from above)
is in the whole figure's painting: those pixels are hatched in the after ("in front of the cube").

    python pipeline/3_masking/3.3_six_faces/scripts/face_pairs.py <edit folder> [--seed 1]

Writes into the edit folder: faces.json (every cube, every face: its pictures, the camera's right and up in the model,
the direction's painting and its check; "key": the cubes it was made for) and faces/:
pair_<cube>_<face>_{before,after}.jpg, pair_<cube>_<face>_{before,after}_clean.png (the same, PNG), pairs_<cube>.jpg
(the six pairs on one sheet), whole_<direction>_before.png and whole_<direction>_after.png (the whole figure, as painted
and kept), whole.json (each direction's painting: its key, seed, tries, the check).
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cube_area  # noqa: E402  (3.2: the cubes)

SIZE = 512    # the before / after pictures: this many pixels on their longer side
WHOLE = 1024  # the whole figure's picture, painted
MARGIN = 0.04  # around the face's square
FILE_NAME = {"front": "front", "back": "back", "her left": "left", "her right": "right", "top": "top", "bottom": "bottom"}
# each face: the picture's right, the picture's up and the way to the camera, as (cube axis, sign); cube axes x her
# left, y up, z her front (glTF), turned with the cube
FACES = {"front": ((0, 1), (1, 1), (2, 1)), "back": ((0, -1), (1, 1), (2, -1)),
         "her left": ((2, -1), (1, 1), (0, 1)), "her right": ((2, 1), (1, 1), (0, -1)),
         "top": ((0, 1), (2, -1), (1, 1)), "bottom": ((0, 1), (2, 1), (1, -1))}
TRIES = 3     # paintings at most for one direction, while the photo judge says it is off
GREY = (128, 128, 128)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


from centre_point import boxes_key  # noqa: E402  (3.1: what the cubes were when the faces were made)


# ---------------------------------------------------------------- the cube and its directions

def cube_axes(box):
    """The cube's middle, its three axes (unit, turned with it) and half its size along them."""
    c = cube_area.corners_of(box)
    centre = c.mean(0)
    ax = np.array([c[4] - c[0], c[3] - c[0], c[1] - c[0]], float)  # x, y, z (cube_area.CORNER_SIGNS)
    length = np.linalg.norm(ax, axis=1)
    return centre, ax / np.maximum(length, 1e-12)[:, None], length / 2


def direction(box, face):
    """The camera of a face: rows right, up, toward the camera."""
    _, ax, _ = cube_axes(box)
    (ri, rs), (ui, us), (ti, ts) = FACES[face]
    return np.array([ax[ri] * rs, ax[ui] * us, ax[ti] * ts])


def view_of(R):
    """The camera's (azimuth, elevation) in degrees, as expected_photo's views: azimuth 0 the front, 90 her left."""
    t = R[2]
    return (round(math.degrees(math.atan2(t[0], t[2]))) % 360, round(math.degrees(math.asin(max(-1, min(1, t[1]))))))


def face_rect(box, R, origin):
    """The cube seen along R: its rectangle (x0, y0, x1, y1) in the picture's units around `origin`, and the depth
    of its face nearest to the camera."""
    p = (cube_area.corners_of(box) - origin) @ R.T
    return (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()), p[:, 2].max()


# ---------------------------------------------------------------- drawing

def inside_only(vertices, faces, colours, normals, box):
    """The model cut at the cube's six walls: every triangle that reaches into the cube clipped to it (Sutherland-
    Hodgman), with its colours and normals. Returns (vertices, faces, colours, normals) of what is inside."""
    centre, ax, half = cube_axes(box)
    q = (np.asarray(vertices) - centre) @ ax.T
    f = np.asarray(faces)
    tq = q[f]
    near = np.all(tq.max(1) >= -half, 1) & np.all(tq.min(1) <= half, 1)
    attrs = np.concatenate([q, colours, normals], 1)
    out = []
    for tri in f[near]:
        poly = [attrs[i] for i in tri]
        if np.all(np.abs(q[tri]) <= half):  # wholly inside: as it is
            out.append(poly)
            continue
        for i in range(3):
            for s in (1, -1):
                d = [s * a[i] - half[i] for a in poly]  # <= 0: inside this wall
                new = []
                for k in range(len(poly)):
                    a, b, da, db = poly[k], poly[(k + 1) % len(poly)], d[k], d[(k + 1) % len(poly)]
                    if da <= 0:
                        new.append(a)
                    if (da <= 0) != (db <= 0):
                        new.append(a + (b - a) * (da / (da - db)))
                poly = new
                if not poly:
                    break
            if not poly:
                break
        for k in range(1, len(poly) - 1):
            out.append((poly[0], poly[k], poly[k + 1]))
    if not out:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)), np.zeros((0, 3))
    arr = np.array(out, float).reshape(-1, attrs.shape[1])
    return centre + arr[:, :3] @ ax, np.arange(len(arr)).reshape(-1, 3), arr[:, 3:6], arr[:, 6:9]


def draw(vertices, faces, colours, normals, R, origin, rect, size, depth_from=None):
    """Orthographic picture along R of the rectangle `rect` (around `origin`), `size` (w, h); flat, even light, on
    #808080. depth_from: also the depth of what is seen (in R's units, more is nearer the camera)."""
    import nvdiffrast.torch as dr
    import torch
    w, h = size
    img = np.full((h, w, 3), 128.0)
    depth = np.full((h, w), -np.inf)
    if len(faces):
        p = (np.asarray(vertices) - origin) @ R.T
        x0, y0, x1, y1 = rect
        near, far = p[:, 2].max() + 1e-6, p[:, 2].min() - 1e-6
        clip = np.stack([(p[:, 0] - x0) / (x1 - x0) * 2 - 1, (p[:, 1] - y0) / (y1 - y0) * 2 - 1,
                         (near - p[:, 2]) / (near - far) * 2 - 1, np.ones(len(p))], 1)
        ctx = dr.RasterizeCudaContext()
        ft = torch.tensor(np.asarray(faces), dtype=torch.int32, device="cuda")
        rast, _ = dr.rasterize(ctx, torch.tensor(clip, dtype=torch.float32, device="cuda")[None], ft, (h, w))
        hit = rast[0, ..., 3].cpu().numpy() > 0
        n, _ = dr.interpolate(torch.tensor(np.asarray(normals) @ R.T, dtype=torch.float32, device="cuda")[None], rast, ft)
        n = torch.nn.functional.normalize(n[0], dim=-1).cpu().numpy()
        light = np.clip(0.55 + 0.45 * np.abs(n @ np.array([0.3, 0.5, 0.81])), 0, 1)  # both sides lit: cut open
        c, _ = dr.interpolate(torch.tensor(np.asarray(colours), dtype=torch.float32, device="cuda")[None], rast, ft)
        img[hit] = c[0].cpu().numpy()[hit] * light[hit][:, None]
        if depth_from is not None:
            z, _ = dr.interpolate(torch.tensor(p[:, 2:3], dtype=torch.float32, device="cuda")[None], rast, ft)
            depth[hit] = z[0, ..., 0].cpu().numpy()[hit]
    picture = Image.fromarray(np.flipud(img).clip(0, 255).astype(np.uint8))
    return (picture, np.flipud(depth)) if depth_from is not None else picture


def pixels(rect, long=SIZE):
    """The picture's size for a rectangle: `long` on its longer side, multiples of 8."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    W, H = (long, long * h / w) if w >= h else (long * w / h, long)
    return max(8, int(round(W / 8)) * 8), max(8, int(round(H / 8)) * 8)


def grown(rect, by=MARGIN):
    x0, y0, x1, y1 = rect
    dx, dy = (x1 - x0) * by / 2, (y1 - y0) * by / 2
    return x0 - dx, y0 - dy, x1 + dx, y1 + dy


def whole_rect(vertices, R, origin):
    """The whole figure along R: a square around it (the picture model wants a square canvas)."""
    p = (np.asarray(vertices) - origin) @ R.T
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.08
    return mid[0] - half, mid[1] - half, mid[0] + half, mid[1] + half


def cut(picture, whole, rect, size):
    """The part of a whole-figure picture (drawn over `whole`) inside `rect`, at `size`; grey where it runs off."""
    W, H = picture.size
    x0, y0, x1, y1 = whole
    to_px = lambda x, y: ((x - x0) / (x1 - x0) * W, (y1 - y) / (y1 - y0) * H)
    a, b = to_px(rect[0], rect[3]), to_px(rect[2], rect[1])
    box = tuple(int(round(v)) for v in (a[0], a[1], b[0], b[1]))
    canvas = Image.new("RGB", (max(1, box[2] - box[0]), max(1, box[3] - box[1])), GREY)
    inner = (max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H))
    if inner[2] > inner[0] and inner[3] > inner[1]:
        canvas.paste(picture.crop(inner), (max(-box[0], 0), max(-box[1], 0)))
    return canvas.resize(size, Image.LANCZOS)


def hatch(picture, mask):
    """Diagonal stripes over the pixels in `mask` (what stands in front of the cube from this side)."""
    if not mask.any():
        return picture
    a = np.asarray(picture).copy()
    yy, xx = np.indices(mask.shape)
    stripe = mask & (((xx + yy) // 6) % 2 == 0)
    a[stripe] = (a[stripe] * 0.45 + np.array([40, 43, 48]) * 0.55).astype(np.uint8)
    return Image.fromarray(a)


# ---------------------------------------------------------------- painting and checking

SEEN = {"top": "This is the figure seen straight from above, looking down on it. ",
        "bottom": "This is the figure seen straight from below, looking up at it. "}


def whole_instruction(request, judged, view):
    """expected_photo's instruction for a whole figure from `view`; from above or below, said first."""
    from expected_photo import instruction
    lead = SEEN["top"] if view[1] > 45 else SEEN["bottom"] if view[1] < -45 else ""
    return lead + instruction(request, judged, (view[0], 0))


def ai_judge(pairs, request):
    """The photo judge (2.2c photo_check's question to Qwen3-VL) on [(before, after, view)]: per pair
    {"pass", "score", "say"}. Loaded once for all of them, let go after."""
    import organise_pictures as vision
    from photo_check import QUESTION, measured_side, picture_side
    model = vision.load(vision.MODELS[0], cpu=False)
    out = []
    try:
        for before, after, view in pairs:
            data, text = vision.ask(model[0], model[1], [vision.shrink(before, 896), vision.shrink(after, 896)],
                                    QUESTION.format(part=request["part"], change=request["change"]), max_tokens=300)
            data = data if isinstance(data, dict) else {}
            want = picture_side(request["part"], view) if abs(view[1]) <= 45 else None
            seen = measured_side(before, after) or str(data.get("picture_side", "")).lower()
            checks = {"changed": data.get("changed_where_asked") is True, "what": data.get("matches_request") is True,
                      "side": want is None or seen == want}
            failed = [k for k, ok in checks.items() if not ok]
            out.append({"pass": not failed, "score": sum(checks.values()) + 0.5 * (data.get("rest_kept") is True),
                        "say": "shows what was asked" if not failed else "off: " + ", ".join(
                            {"changed": "not changed where asked", "what": f"not {request['change']}",
                             "side": f"on the wrong side (should be the picture's {want})"}[k] for k in failed)
                        + (f" ({data.get('problem')})" if data.get("problem") else "")})
    finally:
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return out


def font(size=18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def fitted(picture, cell):
    """The picture inside a cell x cell square, its shape kept, on the sheet's colour."""
    p = picture.copy()
    p.thumbnail((cell, cell))
    s = Image.new("RGB", (cell, cell), (40, 43, 48))
    s.paste(p, ((cell - p.width) // 2, (cell - p.height) // 2))
    return s


def pair_sheet(rows, path, label, cell=256):
    """The six pairs of one cube on one sheet: per row a face, before | after (a face whose painting is off marked)."""
    head = 62
    s = Image.new("RGB", (2 * cell + 130, head + len(rows) * cell), (40, 43, 48))
    d = ImageDraw.Draw(s)
    label = label if len(label) <= 58 else label[:57] + "…"
    d.text((8, 8), label, fill=(220, 224, 230), font=font(16))
    d.text((130 + cell // 2 - 26, 36), "before", fill=(245, 210, 80), font=font(16))
    d.text((130 + cell + cell // 2 - 20, 36), "after", fill=(245, 210, 80), font=font(16))
    for k, (face, before, after, good) in enumerate(rows):
        y = head + k * cell
        d.text((8, y + cell // 2 - 10), face, fill=(220, 224, 230), font=font(16))
        if not good:
            d.text((8, y + cell // 2 + 12), "check it", fill=(230, 150, 120), font=font(13))
        s.paste(fitted(before, cell), (130, y))
        s.paste(fitted(after, cell), (130 + cell, y))
    s.save(path, quality=90)
    return path


# ---------------------------------------------------------------- the pairs

def load_model(path):
    import trimesh
    mesh = trimesh.load(path, force="mesh")
    try:
        colours = np.asarray(mesh.visual.to_color().vertex_colors, np.float32)[:, :3]
    except Exception:  # noqa: BLE001 (no colours: clay)
        colours = np.full((len(mesh.vertices), 3), 200, np.float32)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces), colours, np.asarray(mesh.vertex_normals)


def make(folder, seed=1, report=print, paint=None, judge=None):
    """The before / after pairs of every cube of the edit in `folder`. Returns faces.json's content.
    paint(picture, instruction, seed, reference) -> picture: the picture model (picture_tools.edit); judge(pairs,
    request) -> [{"pass", "score", "say"}]: the photo judge (ai_judge). A test gives its own."""
    request = read_json(os.path.join(folder, "request.json"))
    judged = read_json(os.path.join(folder, "prompt_judge.json")) if os.path.isfile(os.path.join(folder, "prompt_judge.json")) else {}
    points = read_json(os.path.join(folder, "points.json"))
    boxes = [o["box"] for o in points["points"]]
    out_dir = os.path.join(folder, "faces")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(folder, "faces.json")
    whole_path = os.path.join(out_dir, "whole.json")
    kept = read_json(whole_path) if os.path.isfile(whole_path) else {}
    reference = Image.open(os.path.join(folder, request["picture"])).convert("RGB") if request.get("picture") else None
    V, F, C, N = load_model(request["model"])
    origin = (V.min(0) + V.max(0)) / 2
    stamp = [request["model"], os.path.getmtime(request["model"]), request["part"], request["change"],
             request.get("picture"), TRIES, WHOLE]
    start = time.time()
    result = {"key": boxes_key(boxes), "seed": seed, "cubes": [], "made": None, "part": request["part"],
              "change": request["change"], "how": "before: inside the cube; after: the whole figure painted, cut to the face"}

    # 1. the directions every face is seen along (cubes not turned share them), each painted once
    dirs = {}
    for box in boxes:
        for face in FACES:
            R = direction(box, face)
            rkey = json.dumps(np.round(R, 3).tolist())
            if rkey not in dirs:
                taken = {d["name"] for d in dirs.values()}
                name = FILE_NAME[face] if FILE_NAME[face] not in taken else f"{FILE_NAME[face]}_{len(dirs)}"
                view = view_of(R)
                text = whole_instruction(request, judged, view)
                key = hashlib.sha1(json.dumps([rkey, text, seed, *stamp]).encode()).hexdigest()[:16]
                dirs[rkey] = {"name": name, "R": R, "view": view, "text": text, "key": key, "face": face}
    painted = 0
    todo = []
    for d in dirs.values():
        d["rect"] = whole_rect(V, d["R"], origin)
        d["files"] = {w: f"faces/whole_{d['name']}_{w}.png" for w in ("before", "after")}
        was = kept.get(d["name"])
        if was and was.get("key") == d["key"] and all(os.path.isfile(os.path.join(folder, f)) for f in d["files"].values()):
            d["check"] = was["check"]
            continue
        before = draw(V, F, C, N, d["R"], origin, d["rect"], (WHOLE, WHOLE))
        before.save(os.path.join(folder, d["files"]["before"]))
        d["before"], d["best"], d["check"] = before, None, None
        todo.append(d)
    for t in range(TRIES):  # paint every direction still off, then check them all (one model on the GPU at a time)
        now = [d for d in todo if not (d["check"] and d["check"]["pass"])]
        if not now:
            break
        for i, d in enumerate(now):
            report(f"3.3 painting the whole figure from {d['face']} ({i + 1} of {len(now)}){' again' if t else ''}")
            if paint is None:
                import picture_tools as pt
                paint = pt.edit
            d["try"] = paint(d["before"], d["text"], seed + 100 * t, reference).convert("RGB").resize((WHOLE, WHOLE), Image.LANCZOS)
            painted += 1
        if getattr(paint, "__module__", "") == "picture_tools":
            import picture_tools as pt
            pt.stop()  # the GPU free for the photo judge
        report(f"3.3 the photo judge checks {len(now)} painting(s)")
        verdicts = (judge or ai_judge)([(d["before"], d["try"], d["view"]) for d in now], request)
        for d, v in zip(now, verdicts):
            v = dict(v, seed=seed + 100 * t, tries=t + 1)
            if d["check"] is None or (v["pass"], v["score"]) > (d["check"]["pass"], d["check"]["score"]):
                d["check"], d["best"] = v, d["try"]
            d["check"]["tries"] = t + 1
            if not v["pass"]:
                report(f"   {d['face']}: {v['say']}" + (": painted again" if t + 1 < TRIES else ""))
    for d in todo:
        d["best"].save(os.path.join(folder, d["files"]["after"]))
        kept[d["name"]] = {"key": d["key"], "view": list(d["view"]), "check": d["check"], **d["files"]}
    write_json(whole_path, kept)

    # 2. every cube: each face's before (inside the cube only) and after (its square cut from the painting)
    for k, box in enumerate(boxes):
        cube = {"index": k, "box": box, "faces": []}
        result["cubes"].append(cube)
        inside = inside_only(V, F, C, N, box)
        rows = []
        for face in FACES:
            R = direction(box, face)
            d = dirs[json.dumps(np.round(R, 3).tolist())]
            rect, near = face_rect(box, R, origin)
            rect = grown(rect)
            size = pixels(rect)
            name = f"pair_{k + 1}_{FILE_NAME[face]}"
            files = {w: f"faces/{name}_{w}.jpg" for w in ("before", "after")}
            files.update({w + "_clean": f"faces/{name}_{w}_clean.png" for w in ("before", "after")})
            before = draw(*inside, R, origin, rect, size)
            after = cut(Image.open(os.path.join(folder, d["files"]["after"])).convert("RGB"), d["rect"], rect, size)
            _, depth = draw(V, F, C, N, R, origin, rect, size, depth_from=True)
            after = hatch(after, depth > near + 1e-4)  # in front of the cube from this side
            for w, img in (("before", before), ("after", after)):
                img.save(os.path.join(folder, files[w + "_clean"]))
                img.save(os.path.join(folder, files[w]), quality=92)
            check = d["check"] or {}
            rows.append((face, before, after, check.get("pass", True)))
            cube["faces"].append({"id": f"{k}:{face}", "face": face, "direction": d["name"], "instruction": d["text"],
                                  "fit": {"good": check.get("pass", True), "say": check.get("say", ""),
                                          "seed": check.get("seed"), "tries": check.get("tries")},
                                  **files, "right": [float(v) for v in R[0]], "up": [float(v) for v in R[1]]})
        cube["sheet"] = f"faces/pairs_{k + 1}.jpg"
        pair_sheet(rows, os.path.join(folder, cube["sheet"]), f"cube {k + 1}: {request['part']} -> {request['change']}")
        write_json(path, result)  # cube by cube: the Studio shows them as they come
    result["made"] = time.strftime("%Y-%m-%d %H:%M:%S")
    result["painted"] = painted
    result["directions"] = len(dirs)
    result["poor"] = [f["id"] for c in result["cubes"] for f in c["faces"] if not f["fit"]["good"]]
    result["seconds"] = round(time.time() - start)
    write_json(path, result)
    report(f"3.3 six faces: {len(boxes)} cube(s), {len(dirs)} direction(s), {painted} painting(s), {result['seconds']} s")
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
