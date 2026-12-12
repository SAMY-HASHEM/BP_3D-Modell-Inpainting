"""Process 2 inpainting: one edit of a ready model, every step of the scenario in order (pipeline/scenario.json).

The user's request (2.1: which part, what it should become, a picture of it) ->
    2.2 centre point   the AI finds the part on 12 photos and puts the point in its middle, the box around it
        (stop here with --until centre: the user moves the point and the box on the page, then runs it on)
    2.3a cube area     the box becomes the mask (the add-on's choices: use, grow, room); its judge first
    2.4 the picture    a photo of the model from the side that shows the part best (2.4a), the picture model paints
                       the change on it (the part's picture as the design to copy)
    2.5b inversion     VoxHammer: the masked area made new to fit the picture, everything else kept exactly
    the judge          2.5b change_check: did the masked area's surface really change, did the rest stay? A masked
                       place that did not change is made again with another seed (the user's rule)
    -> result.json (accepted: the next edit starts from it) and check.jpg (before / after from three sides)

    python pipeline/2_inpainting/scripts/edit_part.py <project> --part boots --change "short red sneakers" [--picture p.png] [--until centre]
    python pipeline/2_inpainting/scripts/edit_part.py <project> --edit 01_boots          # on from where it stopped

A step whose file is there is skipped (delete it to redo it); a box changed after the mask was made remakes the mask.
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

PY = sys.executable
BLENDER = os.environ.get("BLENDER") or os.path.join(_paths.PROJECT, "blender", "blender")
SEEDS = (1, 2)
LEVEL = [(0, 0), (90, 0), (180, 0), (270, 0)]  # the photos the picture model paints on: front, her left, back, right


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(path + ".new", path)


def newer(a, b):
    """a was changed after b (or b is not there)."""
    return not os.path.exists(b) or os.path.getmtime(a) > os.path.getmtime(b)


def wait_for_gpu():
    while subprocess.run(["pgrep", "-f", "inpaint[.]py|make_model[.]py|rig_from_glb[.]py"], capture_output=True).stdout.strip():
        time.sleep(30)


def best_side(vertices, centre):
    """The level view that looks at the part most directly: the one the part's offset from the model's middle points
    to (a backpack: the back), the front when the part is in the middle (boots, a belt)."""
    middle = (vertices.min(0) + vertices.max(0)) / 2
    offset = np.asarray(centre) - middle
    offset[1] = 0
    size = np.ptp(vertices[:, [0, 2]], 0).max()
    if np.linalg.norm(offset) < 0.12 * size:
        return LEVEL[0]
    scores = [offset @ np.array([np.sin(np.radians(az)), 0, np.cos(np.radians(az))]) for az, _ in LEVEL]
    return LEVEL[int(np.argmax(scores))]


def instruction(request, centre):
    from picture_steps import NO_LIGHT
    part, change = request["part"], request["change"]
    copy = (" Copy it exactly from the second picture: the same design, shape, proportions, colours, material and "
            "details; do not draw your own version of it.") if request.get("picture") else ""
    keep = (" Everything else on the figure stays exactly as it is: the same body, the same pose, size and position, "
            "and this camera angle. ")
    if centre["how"] == "found":
        return f"Change only the {part} of this figure: make it {change}.{copy}{keep}{NO_LIGHT}"
    where = centre.get("region") or part
    return f"Add {change} on the {where} of this figure.{copy}{keep}{NO_LIGHT}"


def step_centre(folder, request, project_name, report):
    import centre_point
    path = os.path.join(folder, "centre.json")
    if not os.path.isfile(path):
        report("2.2 centre point: the AI looks for the part on 12 photos")
        centre_point.find(request["model"], request["part"], folder, project_name, report)
    import centre_check
    centre = read_json(path)
    share = None
    if os.path.isfile(os.path.join(folder, "part_points.npy")):
        share = centre_check.surface_share(request["model"], np.load(os.path.join(folder, "part_points.npy")))
    judged = centre_check.check(centre, share)
    write_json(os.path.join(folder, "centre_check.json"), judged)
    return centre, judged


def step_mask(folder, request, centre, report):
    import cube_area
    import cube_check
    points_path = os.path.join(folder, "mask_points.npy")
    centre_path = os.path.join(folder, "centre.json")
    part_path = os.path.join(folder, "part_points.npy")
    part = np.load(part_path) if os.path.isfile(part_path) else None
    if newer(centre_path, points_path):
        report(f"2.3a cube area: the box ({centre['box'].get('use', 'space')}) becomes the mask")
        model = cube_area.load(request["model"])
        points, grow = cube_area.mask(model, centre["box"], part)
        np.save(points_path, points)
        judged = cube_check.check(model, centre["box"], part, points, grow)
        write_json(os.path.join(folder, "mask.json"), {"grow": grow, "room": centre["box"].get("room", 0.0), **judged})
        try:  # the mask as a file for Blender (2.3e): red what is made new, grey what stays
            import mask_file
            mask_file.mask_glb(request["model"], points, os.path.join(folder, "mask_blender.glb"))
        except Exception as e:
            report(f"   (the mask's Blender file: {e})")
    return read_json(os.path.join(folder, "mask.json"))


def step_picture(folder, request, centre, seed, report):
    """before.png (the model's photo from the best side, its own colours) and after_seed<N>.png (the change painted)."""
    from PIL import Image
    import cube_area
    from views12 import photograph
    before_path = os.path.join(folder, "before.png")
    if not os.path.isfile(before_path):
        side = best_side(cube_area.load(request["model"])[0], centre["centre"])
        report(f"2.4a the photo: from azimuth {side[0]}")
        pictures, _ = photograph(request["model"], [side], size=1024, colours=True)
        pictures[0].save(before_path)
        write_json(os.path.join(folder, "picture.json"), {"view": side})
    after_path = os.path.join(folder, f"after_seed{seed}.png")
    if not os.path.isfile(after_path):
        import picture_tools as pt
        before = Image.open(before_path).convert("RGB")
        reference = Image.open(os.path.join(folder, request["picture"])).convert("RGB") if request.get("picture") else None
        text = instruction(request, centre)
        report(f"2.4 the picture of the change (seed {seed})")
        after = pt.edit(before, text, seed=seed, reference=reference).resize(before.size)
        pt.stop()
        after.save(after_path)
        with open(os.path.join(folder, "instruction.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return before_path, after_path


def step_inversion(folder, request, mask, seed, report):
    out = os.path.join(folder, f"model_seed{seed}.glb")
    log = os.path.join(folder, f"log_seed{seed}.txt")
    if not os.path.isfile(out):
        report(f"2.5b inversion: VoxHammer makes the masked area new (seed {seed})")
        cmd = [PY, _paths.script("inpaint.py"), request["model"], os.path.join(folder, f"after_seed{seed}.png"),
               "--points", os.path.join(folder, "mask_points.npy"), "--grow", str(mask["grow"]), "--method", "inversion",
               "--source", os.path.join(folder, "before.png"), "--soft", "2", "--seed", str(seed), "--out", out]
        if mask.get("room"):
            cmd += ["--room", str(mask["room"])]
        with open(log, "w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    text = open(log).read() if os.path.isfile(log) else ""
    m = re.search(r"([\d,]+) voxels, ([\d,]+) of them new or regenerated", text)
    voxels, new = (int(x.replace(",", "")) for x in m.groups()) if m else (0, 0)
    return (out if os.path.isfile(out) else None), voxels, new


def check_sheet(folder, before_model, after_model, part):
    """before / after from three sides (Blender), as check.jpg."""
    out = os.path.join(folder, "check.jpg")
    env = {**os.environ, "CLAY_SIZE": "420", "CLAY_COLOURS": "1"}
    subprocess.run([BLENDER, "-b", "--python", _paths.script("clay_views.py"), "--", out, before_model, after_model],
                   env=env, capture_output=True)
    subprocess.run([PY, _paths.script("clay_views.py"), out, "before", f"with the new {part}"], env=env, capture_output=True)
    return out if os.path.isfile(out) else None


def run(folder, until=None, report=print):
    """The edit in `folder` (with request.json) from where it stands. Returns result.json's content, or the state where
    it stopped ({"stopped": step, ...})."""
    request = read_json(os.path.join(folder, "request.json"))
    project = os.path.dirname(os.path.dirname(folder))
    import request_check
    judged = request_check.check(request, folder)
    if judged["verdict"] == "redo":
        return {"stopped": "request", **judged}
    wait_for_gpu()
    centre, judged = step_centre(folder, request, os.path.basename(project), report)
    if until == "centre" or judged["verdict"] == "redo":
        return {"stopped": "centre", "centre": centre, "judge": judged}
    mask = step_mask(folder, request, centre, report)
    if mask["verdict"] == "redo":
        report("the box's judge says redo: " + "; ".join(f["say"] for f in mask["findings"]))
        return {"stopped": "mask", "judge": mask}
    import change_check
    points = np.load(os.path.join(folder, "mask_points.npy"))
    best = None
    for seed in SEEDS:
        step_picture(folder, request, centre, seed, report)
        model, voxels, new = step_inversion(folder, request, mask, seed, report)
        if not model:
            continue
        judged = change_check.check(request["model"], model, points)
        report(f"   seed {seed}: {judged['say']}")
        score = judged["inside"] - (1 if judged["verdict"] == "spilled" else 0)
        if best is None or score > best[1]:
            best = (model, score, seed, judged)
        if judged["verdict"] == "ok":
            break
    if best is None:
        result = {"accepted": False, "model": None, "say": "the inversion failed twice: see log_seed*.txt"}
    else:
        model, _, seed, judged = best
        result = {"accepted": judged["verdict"] == "ok", "model": model, "seed": seed, "changed": judged["inside"],
                  "outside": judged["outside"], "judge": judged,
                  "say": judged["say"] if judged["verdict"] == "ok" else judged["say"] + ": look at it before going on",
                  "check": check_sheet(folder, request["model"], model, request["part"])}
    result["made"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(os.path.join(folder, "result.json"), result)
    report(f"done: {result['say']}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("project", help="the project's folder (with base_3d/)")
    p.add_argument("--part", help="the part to edit (a new edit)")
    p.add_argument("--change", help="what it should become")
    p.add_argument("--picture", help="a picture of the part as it should look")
    p.add_argument("--edit", help="an edit's folder name (edits/<name>): go on with it")
    p.add_argument("--until", choices=["centre"], help="stop after the centre point (for the user to move it)")
    a = p.parse_args()
    if a.edit:
        folder = os.path.join(a.project, "edits", a.edit)
    else:
        if not (a.part and a.change):
            p.error("a new edit needs --part and --change (or --edit to go on with one)")
        from edit_request import new_request
        folder = new_request(a.project, a.part, a.change, a.picture)
    print(json.dumps(run(folder, a.until), indent=1, default=str))


if __name__ == "__main__":
    main()
