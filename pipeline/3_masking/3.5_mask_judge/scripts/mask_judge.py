"""Node 3.5 mask judge: is the mask good enough for the goal? It may be bigger than the expected place, never smaller.

The judge after masking, inside the masking environment: what it finds wrong is corrected here, before anything goes
on (the user, Nov 26: "correct the masking in its own environment").

    1. every object whole inside its own cube (3.1 found it); else the cube grows around it (one voxel of room)
    2. the expected place: the new thing (prompt judge's "new": boots) is found on the expected photos (2.2c, two sides
       at a right angle) by SAM 3.1; every cube grows by exactly as far as the new thing reaches out
       of it in a photo, plus one voxel. Then once more, to see that nothing sticks out any more.
    3. measured (3.2's cube_check): as many cubes as objects counted (2.1), inside TRELLIS.2's space, not floating
    4. a second opinion: the vision AI (Qwen4) looks at every cube's six faces (3.3): does the new thing fit?
       Only advice ("look"); it moves no cube, except when there is no expected photo, and then only from the four
       side photos (on Nov 26 it called a fitting boot a misfit and grew a cube backwards from the top photo).

    python pipeline/3_masking/3.5_mask_judge/scripts/mask_judge.py model.glb <edit folder> --change "short red boots" --part boots [--new boots] [--objects 2] [--no-ai]

Reads and corrects points.json (3.1), writes mask_judge.json (the verdict, every round, every correction), the six
faces of the corrected cubes (faces_<n>.jpg) and expected_place.jpg (the new thing found on the expected photos, with
the cubes).
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import time

import numpy as np

import cube_area  # noqa: E402  (3.2)

ROUNDS = 3
MORE = 0.25  # a side that is too small grows by this share of the cube's size along it
QUESTION = """These six photos show one place on a 3D figure, from the front, the back, her left, her right, the top
and the bottom (each photo is named in yellow). The blue box is the space that will be made new: there, the {part}
will become: {change}.
Will the whole new {thing} fit inside the blue box in every photo? Be strict: no piece of it may stick out of the box
anywhere (think of its full height, width and length, also of parts that reach up or out, like a boot's shaft or a
hat's brim). If it would stick out, name each photo and the edge of the blue box where it sticks out: top, bottom,
left or right of that photo.
Answer only with JSON, no other text:
{{"fits": true or false, "sticks_out": [{{"photo": "front", "edge": "top"}}], "why": "a few words"}}"""


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


def grow_side(box, direction, share=MORE, amount=None):
    """The cube's side that faces `direction` (model coordinates) moves out by `share` of the cube's size along it;
    the opposite side stays. Works on a turned cube too (its own axis nearest the direction)."""
    turn = cube_area.turn_matrix(box.get("turn") or (0, 0, 0))
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    along = turn.T @ direction
    k = int(np.argmax(np.abs(along)))
    sign = np.sign(along[k]) or 1.0
    size = np.asarray(box["size"], float)
    amount = share * size[k] if amount is None else float(amount)
    size[k] += amount
    centre = np.asarray(box["centre"], float) + turn[:, k] * sign * amount / 2
    return {**box, "size": size.tolist(), "centre": centre.tolist(), "corners": None}


def inside_space(box, vertices, room=0.0):
    """The cube cut to TRELLIS.2's space (the model's cube, with room above): growing never leaves it (boot soles
    painted below the ground grew a cube 9 % out of it, Nov 26)."""
    if any(abs(a) > 1e-6 for a in box.get("turn") or (0, 0, 0)) or box.get("corners") is not None:
        return box
    low, high = vertices.min(0), vertices.max(0)
    middle, extent = (low + high) / 2, (high - low).max()
    lo, hi = middle - extent / 2, middle + extent / 2
    hi = hi + np.array([0, room * extent, 0])
    c, s = np.asarray(box["centre"], float), np.asarray(box["size"], float)
    a, b = np.maximum(c - s / 2, lo), np.minimum(c + s / 2, hi)
    return {**box, "centre": ((a + b) / 2).tolist(), "size": (b - a).tolist()}


def within_limit(box):
    """A cube cut by make_mask (a hat: only above the head's top; a cape: only behind the body's middle) stays cut: its
    "limit" {"axis": 0-2, "low" or "high": value} is a side the corrections may not grow past (the expected side photo
    showed Furia's cape billowing forward; the cube grew 0.66 to the front and the shirt front was made again, Nov 30)."""
    limits = box.get("limit")
    if not limits or any(box.get("turn", [0, 0, 0])):
        return box
    box = dict(box, centre=list(box["centre"]), size=list(box["size"]), corners=None)
    for limit in ([limits] if isinstance(limits, dict) else limits):  # one or several (a cape: behind, below the neck)
        a = int(limit["axis"])
        low, high = box["centre"][a] - box["size"][a] / 2, box["centre"][a] + box["size"][a] / 2
        if "low" in limit:
            low = max(low, float(limit["low"]))
        if "high" in limit:
            high = min(high, float(limit["high"]))
        if high > low:
            box["centre"][a], box["size"][a] = (low + high) / 2, high - low
    return box


def around(box, piece, vertices):
    """The smallest grown cube that holds the cube and the whole object (one voxel of room around the object)."""
    fitted = cube_area.fit_box(vertices, piece)
    corners = np.concatenate([cube_area.corners_of(box), cube_area.corners_of(fitted)])
    low, high = corners.min(0), corners.max(0)
    return {"centre": ((low + high) / 2).tolist(), "size": (high - low).tolist(), "turn": [0, 0, 0]}


class Looker:
    """Qwen4, loaded once for all cubes and rounds, let go at the end."""

    def __init__(self):
        self.model = self.processor = None

    def ask(self, picture, question):
        import organise_pictures as ai
        if self.model is None:
            self.model, self.processor = ai.load(ai.MODELS[0], cpu=False)
        answer, _ = ai.ask(self.model, self.processor, [picture], question, 300)
        return answer

    def close(self):
        if self.model is not None:
            import torch
            self.model = self.processor = None
            torch.cuda.empty_cache()


def expected_place(model_path, folder, boxes, new_words, vertices, report=print):
    """How far the new thing reaches out of each cube on the expected photos: [(cube, direction, amount, why)] and a
    picture of what was found. Each piece of the new thing goes to the cube nearest to it."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    from views12 import camera, photograph
    from find_part import finder, pick_device
    photos = read_json(os.path.join(folder, "photos.json"))
    cell = np.ptp(vertices, 0).max() / cube_area.GRID
    finder = finder(pick_device(False))
    needs, shown = [], []
    try:
        for v in photos["views"]:
            after = Image.open(os.path.join(folder, v["after"])).convert("RGB")
            view = tuple(v["view"])
            _, maps = photograph(model_path, [view], size=after.width)
            figure = np.isfinite(photograph.depths[0])
            f, R = maps[0], camera(*view)
            mask, _ = finder.find(after, new_words, [])
            if mask is None or (mask & figure).sum() > 0.6 * figure.sum():  # nothing, or the whole figure
                continue
            lab, n = ndimage.label(mask)
            boxes_px = [f(cube_area.corners_of(b))[:, :2] for b in boxes]
            spans = [(p.min(0), p.max(0)) for p in boxes_px]
            mine = [np.zeros_like(mask) for _ in boxes]
            for i in range(1, n + 1):
                piece = lab == i
                if piece.sum() < 0.0003 * mask.size:
                    continue
                ys, xs = np.nonzero(piece)
                c = np.array([xs.mean(), ys.mean()])
                dist = [np.linalg.norm(np.clip(c, lo, hi) - c) for lo, hi in spans]
                k = int(np.argmin(dist))
                lo, hi = spans[k]
                if dist[k] > 1.0 * (hi - lo).max():  # far from every cube: something else was found
                    continue
                mine[k] |= piece
            picture = after.copy()
            d = ImageDraw.Draw(picture)
            for k, (lo, hi) in enumerate(spans):
                d.rectangle([*lo, *hi], outline=(110, 180, 230), width=4)
                if not mine[k].any():
                    continue
                ys, xs = np.nonzero(mine[k])
                t_lo, t_hi = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
                d.rectangle([*t_lo, *t_hi], outline=(230, 90, 70), width=3)
                corners = cube_area.corners_of(boxes[k])
                per_px = [np.ptp(corners @ R[0]) / max(hi[0] - lo[0], 1), np.ptp(corners @ R[1]) / max(hi[1] - lo[1], 1)]
                for edge, over, direction, unit in (("left", lo[0] - t_lo[0], -R[0], per_px[0]),
                                                    ("right", t_hi[0] - hi[0], R[0], per_px[0]),
                                                    ("top", lo[1] - t_lo[1], R[1], per_px[1]),
                                                    ("bottom", t_hi[1] - hi[1], -R[1], per_px[1])):
                    if over > 2:  # pixels
                        needs.append((k, direction, over * unit + cell,
                                      f"the {new_words} reach {over:.0f} px past the {edge} edge on the photo from azimuth {view[0]}"))
            shown.append(picture.resize((picture.width // 2, picture.height // 2)))
    finally:
        del finder
        import torch
        torch.cuda.empty_cache()
    if shown:
        s = Image.new("RGB", (sum(p.width for p in shown), shown[0].height), (40, 43, 48))
        x = 0
        for p in shown:
            s.paste(p, (x, 0))
            x += p.width
        s.save(os.path.join(folder, "expected_place.jpg"), quality=90)
    return needs


def judge(model_path, folder, part, change, expected=None, new=None, ai=True, report=print):
    """Judges and corrects the cubes of points.json in `folder`. Returns mask_judge.json's content."""
    from cube_check import check
    from six_faces import six_faces
    path = os.path.join(folder, "points.json")
    result = read_json(path)
    vertices, faces = cube_area.load(model_path)
    part_points = np.load(os.path.join(folder, "part_points.npy")) if os.path.isfile(os.path.join(folder, "part_points.npy")) else np.zeros((0, 3))
    pieces = np.load(os.path.join(folder, "part_piece.npy")) if os.path.isfile(os.path.join(folder, "part_piece.npy")) else None
    has_photos = os.path.isfile(os.path.join(folder, "photos.json"))
    thing = (new or change.split(",")[0]).strip() or "part"
    rounds, corrections = [], []
    shaped = lambda k: result["points"][k]["box"].get("corners") is not None  # its corners pulled by hand (the Studio's
    # Shape, the add-on's dots and arrows): the user's shape stays; the judge says what it thinks, it does not change it
    for k in range(len(result["points"])):
        if shaped(k):
            corrections.append({"round": 0, "cube": k + 1, "why": "shaped by hand", "grew": "kept as it is"})
    for round_ in range(1, ROUNDS + 1):
        before = len(corrections)
        for k, one in enumerate(result["points"]):  # 1: never smaller than its object
            if shaped(k):
                continue
            mine = part_points[pieces == k] if pieces is not None and len(pieces) == len(part_points) else part_points
            if len(mine) and cube_area.inside_box(mine, cube_area.corners_of(one["box"])).mean() < 0.99:
                one["box"] = within_limit(dict(around(one["box"], mine, vertices), limit=one["box"].get("limit")))
                corrections.append({"round": round_, "cube": k + 1, "why": "it was smaller than its object", "grew": "around it"})
        if has_photos:  # 2: never smaller than the expected place
            boxes = [o["box"] for o in result["points"]]
            largest = {}
            for k, direction, amount, why in expected_place(model_path, folder, boxes, thing, vertices, report):
                key = (k, tuple(np.round(direction, 2)))  # the same side from both photos: the larger need counts
                if key not in largest or amount > largest[key][1]:
                    largest[key] = (direction, amount, why)
            for (k, _), (direction, amount, why) in sorted(largest.items(), key=lambda x: x[0][0]):
                if shaped(k):
                    continue
                limit = result["points"][k]["box"].get("limit")
                grown = inside_space(grow_side(result["points"][k]["box"], direction, amount=amount), vertices,
                                     result["mask"].get("room", 0.0))
                grown = within_limit(dict(grown, limit=limit)) if limit else grown
                if np.allclose(grown["size"], result["points"][k]["box"]["size"]) and \
                   np.allclose(grown["centre"], result["points"][k]["box"]["centre"]):
                    continue  # at the edge of TRELLIS.2's space already
                result["points"][k]["box"] = grown
                corrections.append({"round": round_, "cube": k + 1, "why": why, "grew": f"{amount:.3f} on that side"})
        rounds.append({"round": round_, "corrections": len([c for c in corrections[before:] if c["round"]])})
        report(f"3.5 mask judge, round {round_}: {len(corrections) - before} correction(s)")
        if not any(c["round"] == round_ for c in corrections[before:]):
            break
    # 3: measured, the corrected cubes
    settings = {"boxes": [o["box"] for o in result["points"]], **result["mask"]}
    painted = None
    if result["mask"].get("use") == "brush":  # a painted area (3 Paint): its mask comes from the paint, not the cubes
        import brush
        painted, _ = brush.mask(vertices, faces, settings["boxes"], brush.read_paint(folder), room=result["mask"].get("room", 0.0))
    measured = check((vertices, faces), settings, part_points if len(part_points) else None, pieces=pieces,
                     **({"points": painted, "grow": 0} if painted is not None else {}))
    findings = list(measured["findings"])
    if expected and len(result["points"]) != expected:
        findings.append({"level": "look", "what": "count", "say": f"{len(result['points'])} cube(s) for {expected} object(s)"})
    # 4: the six faces of the corrected cubes, and the vision AI's second opinion
    photos = six_faces(model_path, [o["box"] for o in result["points"]], folder,
                       {k: f"cube {k + 1}: the {part} -> {thing}" for k in range(len(result["points"]))})
    looked = []
    if ai:
        looker = Looker()
        try:
            from PIL import Image
            for k, faces_ in enumerate(photos):
                try:
                    answer = looker.ask(Image.open(os.path.join(folder, f"faces_{k + 1}.jpg")).convert("RGB"),
                                        QUESTION.format(part=part, change=change, thing=thing))
                except Exception as e:  # noqa: BLE001 (no vision AI: the measured checks decide)
                    answer = {"error": f"{type(e).__name__}: {e}"[:200]}
                looked.append({"cube": k + 1, **answer})
                if answer.get("fits") is False and not has_photos:  # no expected photo: the AI may grow, side photos only
                    by_name = {name: (right, up) for name, _, right, up in faces_}
                    for out in answer.get("sticks_out") or []:
                        name, edge = str(out.get("photo", "")).lower(), str(out.get("edge", "")).lower()
                        if name in ("top", "bottom") or name not in by_name or edge not in ("top", "bottom", "left", "right"):
                            continue
                        right, up = by_name[name]
                        direction = {"top": up, "bottom": -up, "right": right, "left": -right}[edge]
                        result["points"][k]["box"] = grow_side(result["points"][k]["box"], direction)
                        corrections.append({"round": "AI", "cube": k + 1, "why": answer.get("why", ""), "grew": f"{name} photo, {edge} edge"})
                elif answer.get("fits") is False:
                    findings.append({"level": "look", "what": "AI", "say": f"the AI thinks the {thing} may stick out of cube {k + 1}: "
                                     f"{answer.get('why', '')}"})
        finally:
            looker.close()
    write_json(path, result)  # the corrected cubes
    redo = [f for f in findings if f["level"] == "redo"]
    looks = [f for f in findings if f["level"] == "look"]
    verdict = "redo" if redo else "look" if looks else "corrected" if corrections else "ok"
    grown = sorted({c["cube"] for c in corrections})
    say = {"ok": "the mask is good enough: every object and the expected place inside its cube",
           "corrected": f"the mask is good enough after {len(corrections)} correction(s): cube(s) {', '.join(map(str, grown))} grew "
                        "to hold the expected place",
           "look": "good enough to try, but look: " + "; ".join(f["say"] for f in looks),
           "redo": "the mask will not work as it is: " + "; ".join(f["say"] for f in redo)}[verdict]
    judged = {"verdict": verdict, "say": say, "objects": len(result["points"]), "expected": expected,
              "expected_photos": has_photos, "rounds": rounds, "corrections": corrections, "findings": findings,
              "looked": looked, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(os.path.join(folder, "mask_judge.json"), judged)
    report("3.5 mask judge: " + say)
    return judged


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("folder", help="the edit's folder (points.json from 3.1)")
    p.add_argument("--part", required=True)
    p.add_argument("--change", required=True)
    p.add_argument("--objects", type=int)
    p.add_argument("--new", help="the words that find the new thing on the expected photo (prompt judge's new)")
    p.add_argument("--no-ai", action="store_true")
    a = p.parse_args()
    print(json.dumps(judge(a.model, a.folder, a.part, a.change, a.objects, a.new, not a.no_ai), indent=1))


if __name__ == "__main__":
    main()
