"""Process 3 masking: the masking environment, on its own. The mask of one edit, judged and corrected here.

    3.1 points       one point for every object the prompt judge counted (two boots: two points)
        (stop here with --until points: the user moves the points and cubes on the page, then runs it on)
    3.2 cubes        one cube around every point; a cube may be bigger than its object, never smaller
    3.3 six faces    every cube photographed from its six faces
    3.5 mask judge   every object and the expected place (2.2c's expected photo) inside its cube, else the cube grows,
                     judged again; the vision AI's second opinion on the six faces
    3.2 the mask     the corrected cubes as the mask VoxHammer takes (mask_points.npy, mask.json with its judge)
    3.6 mask file    the mask for Blender (red: made new, grey: kept)

    python pipeline/3_masking/scripts/make_mask.py <edit folder> [--until points] [--no-ai]

Needs request.json and prompt_judge.json (2.1) and, for the expected place, photos.json (2.2c).
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import sys
import re

import numpy as np


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


def newer(a, b):
    return not os.path.exists(b) or os.path.getmtime(a) > os.path.getmtime(b)


TOP = 0.2  # what is put on the head (a hat) masks only this top share of the head, and the space above it (0.35 still cut Furia's eyes, Nov 29)

REACH = 0.7       # at most this share of the head in the mask, however far down the new thing reaches on the photo
ROOM_UP_TO = 0.0   # HEAD_ROOM only when at most this share of the head is masked: off (it gave Furia's top hat its brim
# once, but emptied the mushroom's head three times, the last with only its top 20 % masked: Nov 30, Dec 1)
HEAD_ROOM = 0.15  # share of TRELLIS.2's cube kept free above the model for a hat: with none Furia's top hat came out a flat
                  # block 0.03 above the head; with 0.15 it had its brim and crown (Nov 30; on Nov 26, with the whole head
                  # in the mask, room emptied the head: now only its top is masked)


def bottom_of_new(folder, model, words, report=print):
    """How far down (glTF y) the new thing reaches on the expected photo (2.2c's, from its main view), or None: the
    part finder looks for it there, and the photo's rows are turned into heights through the model's own photo from
    the same camera. A knight helmet comes down over the brow, a hat does not (Furia's helmet stayed a cap on top with
    only the head's top 20 % in the mask, Nov 30)."""
    try:
        from PIL import Image
        photos = read_json(os.path.join(folder, "photos.json"))
        view = photos["views"][0]
        after = Image.open(os.path.join(folder, view["after"])).convert("RGB")
        from find_part import finder, pick_device
        f = finder(pick_device(False))
        try:
            mask, _ = f.find(after, words, [])
        finally:
            del f
        if mask is None or not mask.any():
            return None
        from views12 import photograph
        import cube_area
        _, maps = photograph(model, [tuple(view["view"])], after.width)
        vertices = cube_area.load(model)[0]
        rows = maps[0](vertices)[:, 1]
        a, b = np.polyfit(rows, vertices[:, 1], 1)  # an orthographic camera: height is a straight line of the row
        bottom = float(a * np.flatnonzero(mask.any(1)).max() + b)
        report(f"3.1 the {words} reaches down to {bottom:.2f} on the expected photo")
        return bottom
    except Exception as e:  # noqa: BLE001 (the head's top TOP then)
        report(f"3.1 how far down the new thing reaches: not measured ({type(e).__name__})")
        return None


DOWN_MAX = 0.35  # how far below the part a thing hanging from it may reach, as a share of the model's height


def down_to(folder, bottom, report=print):
    """For something hung on the neck (a necktie, a necklace): the cube reaches down to where it ends on the expected
    photo (the mushroom's necktie came out as a collar only: its cube held the neck and not the chest, Dec 1). Only
    ever grown, at most DOWN_MAX of the model's height below the cube."""
    if bottom is None:
        return
    points_path = os.path.join(folder, "points.json")
    result = read_json(points_path) if os.path.isfile(points_path) else None
    request = read_json(os.path.join(folder, "request.json")) if os.path.isfile(os.path.join(folder, "request.json")) else {}
    try:
        import cube_area
        vertices = cube_area.load(request["model"])[0]
        height = float(np.ptp(vertices[:, 1]))
    except Exception:  # noqa: BLE001
        height = None
    grown = 0
    for one in (result or {}).get("points", []):
        box = one.get("box")
        if not box or any(box.get("turn", [0, 0, 0])):
            continue
        low, top = box["centre"][1] - box["size"][1] / 2, box["centre"][1] + box["size"][1] / 2
        new_low = max(bottom, low - DOWN_MAX * height) if height else bottom
        if new_low < low:
            box["centre"][1], box["size"][1] = (new_low + top) / 2, top - new_low
            box["corners"] = None
            grown += 1
    if grown:
        result["mask"] = dict(result.get("mask") or {}, use="all")  # the chest's own surface made new too: the tie lies
        write_json(points_path, result)                            # flat on it (with only the empty space in front
        # of it masked the necktie was a collar again, Dec 1)
        report(f"3.1 a thing hung on the neck: the cube reaches down to {bottom:.2f}, where it ends on the expected photo; "
               "all of it made new")


COVERS = {"helmet", "hood", "cap", "hat", "beanie", "mask", "balaclava", "bandana", "turban", "headscarf", "wig", "hair"}


def covers_head(words):
    """Whether the new thing covers the head, so it may reach down it (a helmet over the brow, a cap over the eyes); a bow,
    a crown or a tiara sits on top: its mask stays at the head's top (Furia's pink bow read down to the 70 % limit and
    her eyes were made again without eyes, Dec 1)."""
    return bool(COVERS & set(re.findall(r"[a-z]+", words.lower())))


def top_of_head(folder, report=print, bottom=None):
    """For something put on the head: the part's points cut to the head's top TOP, so the face is not in the mask (on
    Furia the head is the whole upper block: the bowler hat smeared its eyes and mouth, Nov 29). The top of the head
    stays in the mask (with only empty space VoxHammer makes nothing)."""
    path = os.path.join(folder, "part_points.npy")
    if not os.path.isfile(path):
        return
    points = np.load(path)
    if len(points) < 10:
        return
    low, high = points[:, 1].min(), points[:, 1].max()
    cut = high - TOP * (high - low)
    if bottom is not None and low < bottom < cut:  # it comes further down on the expected photo: so far, but never the
        cut = max(bottom, high - REACH * (high - low))  # whole head (the mushroom's wizard hat read down to its chin;
        # the whole head in the mask and VoxHammer made nothing there, Nov 30)
    keep = points[:, 1] >= cut
    np.save(path, points[keep])
    pieces = os.path.join(folder, "part_piece.npy")
    if os.path.isfile(pieces):
        piece = np.load(pieces)
        if len(piece) == len(keep):
            np.save(pieces, piece[keep])
    # the cube too: from the cut up (its empty space in front of the face let VoxHammer paint a black band across
    # Furia's face under the top hat, Nov 29)
    cut = float(cut)
    points_path = os.path.join(folder, "points.json")
    result = read_json(points_path) if os.path.isfile(points_path) else None
    for one in (result or {}).get("points", []):
        box = one.get("box")
        if not box or any(box.get("turn", [0, 0, 0])):
            continue
        bottom, top = box["centre"][1] - box["size"][1] / 2, box["centre"][1] + box["size"][1] / 2
        if bottom < cut < top:
            box["centre"][1], box["size"][1] = (cut + top) / 2, top - cut
        box["limit"] = {"axis": 1, "low": cut}  # the mask judge's corrections stay above it
    if result:
        write_json(points_path, result)
    share = float((high - cut) / max(high - low, 1e-9))
    report(f"3.1 a thing put on the head: only the head above {cut:.2f} in the mask ({int(round(100 * share))} % of it)")
    return share


def itself(words):
    """What the part is, without where it is: "the slice of toast on its head" is toast, not the head (the head's rule
    cut the toaster's toast to its top fifth, and no cupcake was made, Nov 30)."""
    return re.split(r"\b(?:on|in|at|of the|under|over|behind|around)\s+(?:its|his|her|their|the)\b", words, maxsplit=1)[0]


BACK_WORDS = {"back", "backpack", "spine"}  # a thing put on these goes behind the body: a cape, a backpack


def neck_height(project):
    """The neck joint's height (glTF y): the rig's, else the uploaded model's own skeleton's (a joint named "neck", in
    its placed file: the Cyberpunk Robot has no rig.npz, its cape's cube ran the whole height and VoxHammer drew a
    second head behind it, Dec 1); None without either."""
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "3.4a_voxel_mask", "scripts"))
        import voxel_mask
        return float(voxel_mask.joints(project)["neck"][1])
    except Exception:  # noqa: BLE001 (no rig: the model's own skeleton)
        pass
    try:
        import trimesh
        base = os.path.join(_paths.PROJECT, "playground", "outputs", "inpainting", project, "base_3d")
        skeleton = os.path.join(base, read_json(os.path.join(base, "ready.json")).get("skeleton") or "")
        if not os.path.isfile(skeleton) or not skeleton.endswith(".glb"):
            return None
        scene = trimesh.load(skeleton, process=False)
        necks = sorted(n for n in scene.graph.nodes if isinstance(n, str) and re.search(r"neck", n, re.I))
        return float(scene.graph[necks[0]][0][1, 3]) if necks else None
    except Exception:  # noqa: BLE001 (no skeleton: the whole height)
        return None


def back_half(folder, report=print, neck=None):
    """For something put on the back: the part's points and the cube only behind the body's middle (glTF: the front
    is +z), so the front stays out of the mask (Furia's cape: the cube went through the whole body, 44 % of the model
    was made again and the face and the shirt's front came out smeared dark red, Nov 30)."""
    path = os.path.join(folder, "part_points.npy")
    if not os.path.isfile(path):
        return
    points = np.load(path)
    if len(points) < 10:
        return
    middle = float((points[:, 2].min() + points[:, 2].max()) / 2)
    keep = points[:, 2] <= middle
    if neck is not None:  # below the neck too: the back of the head stays (the cape's third try left it patchy, Nov 30)
        keep &= points[:, 1] <= neck
    np.save(path, points[keep])
    pieces = os.path.join(folder, "part_piece.npy")
    if os.path.isfile(pieces):
        piece = np.load(pieces)
        if len(piece) == len(keep):
            np.save(pieces, piece[keep])
    points_path = os.path.join(folder, "points.json")
    result = read_json(points_path) if os.path.isfile(points_path) else None
    for one in (result or {}).get("points", []):
        box = one.get("box")
        if not box or any(box.get("turn", [0, 0, 0])):
            continue
        back, front = box["centre"][2] - box["size"][2] / 2, box["centre"][2] + box["size"][2] / 2
        if back < middle < front:
            box["centre"][2], box["size"][2] = (back + middle) / 2, middle - back
        box["limit"] = [{"axis": 2, "high": middle}]  # the mask judge's corrections stay behind it
        bottom, top = box["centre"][1] - box["size"][1] / 2, box["centre"][1] + box["size"][1] / 2
        if neck is not None and bottom < neck < top:
            box["centre"][1], box["size"][1] = (bottom + neck) / 2, neck - bottom
            box["limit"].append({"axis": 1, "high": neck})
    if result:
        write_json(points_path, result)
    report("3.1 a thing put on the back: only the body's back half in the mask, the front stays"
           + (f", below the neck ({neck:.2f})" if neck is not None else ""))


def run(folder, project=None, until=None, ai=True, report=print, settings=None):
    """The masking environment for the edit in `folder`. Returns {"stopped": "points", ...} or the mask's judge.
    settings: mask settings that replace the AI's ({"use", "grow", "room"}; a test may set them)."""
    import centre_point
    request = read_json(os.path.join(folder, "request.json"))
    judged = read_json(os.path.join(folder, "prompt_judge.json")) if os.path.isfile(os.path.join(folder, "prompt_judge.json")) else {}
    model = request["model"]
    points_path = os.path.join(folder, "points.json")
    if not os.path.isfile(points_path):
        report(f"3.1 points: looking for the {judged.get('find') or request['part']} on 12 photos")
        centre_point.find(model, judged.get("find") or request["part"], folder, project, judged.get("objects"), report)
        # something added onto the body (boots on the feet, a hat) keeps centre_point's mask too, the part AND the space
        # around it: with only the empty space VoxHammer made nothing (1 new voxel for boots, Nov 26 night): the body's
        # surface there has to be made new as well, as the booted foot
        if judged.get("kind") == "add" and centre_point.region_of(itself(judged.get("find") or request["part"])) == "head":
            new_words = judged.get("new") or request["change"]
            share = top_of_head(folder, report, bottom_of_new(folder, model, new_words, report) if covers_head(new_words) else None)
            if share is not None and share <= ROOM_UP_TO:  # free space above the head for the hat; not with most of
                centre_point.move(folder, 0, mask={"room": HEAD_ROOM})  # the head masked: then it was emptied (Nov 26, 30)
        if judged.get("kind") == "add" and centre_point.region_of(itself(judged.get("find") or request["part"])) == "neck":
            down_to(folder, bottom_of_new(folder, model, judged.get("new") or request["change"], report), report)
        if judged.get("kind") == "add" and BACK_WORDS & set(re.findall(r"[a-z]+", itself(judged.get("find") or request["part"]).lower())):
            back_half(folder, report, neck_height(project) if project else None)
        if settings:
            centre_point.move(folder, 0, mask=settings)
            result = read_json(points_path)
            result["moved"] = False
            write_json(points_path, result)
            report(f"3.1 the mask's settings set by the test: {settings}")
    if until == "points":
        return {"stopped": "points", "points": read_json(points_path)}
    judge_path = os.path.join(folder, "mask_judge.json")
    # made again only when the cubes or the mask's settings changed since (their key, Dec 7: not points.json's time,
    # which every confirmation in the Studio touches); a mask from before the key: by the time, as it was
    old = read_json(os.path.join(folder, "mask.json")) if os.path.isfile(os.path.join(folder, "mask.json")) else {}
    now = centre_point.mask_key(read_json(points_path))
    stale = old.get("key") != now if old.get("key") else newer(points_path, judge_path)
    if stale or not os.path.isfile(os.path.join(folder, "mask_points.npy")):
        from mask_judge import judge
        mj = judge(model, folder, request["part"], request["change"], judged.get("objects"), judged.get("new"), ai, report)
        if mj["verdict"] == "redo":
            return {"stopped": "mask", "judge": mj}
        import cube_area
        from cube_check import check
        points = read_json(points_path)
        part = os.path.join(folder, "part_points.npy")
        part = np.load(part) if os.path.isfile(part) else None
        vertices, faces = cube_area.load(model)
        import brush
        paint = brush.read_paint(folder)
        if points.get("how") == "brush" and brush.painted(paint):  # painted by hand (Dec 7): red, yellow, green
            mask, counts = brush.mask(vertices, faces, [o["box"] for o in points["points"]], paint,
                                      points["mask"].get("room", 0.0))
            grow = 0
            report(f"3.0 the painted mask: {counts['painted']} painted voxels, {counts['space']} of empty space, "
                   f"{counts['kept']} kept in the cubes, {counts['green']} green")
        else:
            mask, grow = cube_area.mask((vertices, faces), centre_point.boxes_of(points), part)
        np.save(os.path.join(folder, "mask_points.npy"), mask)
        cc = check((vertices, faces), centre_point.boxes_of(points), part, mask, grow)
        write_json(os.path.join(folder, "mask.json"), {"key": centre_point.mask_key(points),
                                                       "grow": grow, "room": points["mask"].get("room", 0.0),
                                                       "use": points["mask"].get("use"), "voxels": cc["voxels"],
                                                       "verdict": mj["verdict"], "say": mj["say"], "cube_check": cc})
        report(f"3.2 the mask: {len(points['points'])} cube(s), {cc['voxels']:,} voxels, use {points['mask'].get('use')}")
        try:
            import mask_file
            mask_file.mask_glb(model, mask, os.path.join(folder, "mask_blender.glb"))
        except Exception as e:  # noqa: BLE001
            report(f"   (3.6 the mask file: {e})")
        # judging moved the cubes: points.json is newer than the judge now, but the judge saw these cubes
        os.utime(judge_path)
    return read_json(os.path.join(folder, "mask.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="the edit's folder")
    p.add_argument("--project", help="the Inpainting project's name (its skeleton)")
    p.add_argument("--until", choices=["points"])
    p.add_argument("--no-ai", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.folder, a.project, a.until, not a.no_ai), indent=1, default=str))


if __name__ == "__main__":
    main()
