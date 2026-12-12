"""Process 2 inpainting: one edit of a ready model, every step of the scenario in order (pipeline/scenario.json).

    2.1 the request     which part, what it should become, a picture of it (request_check: measured)
        prompt judge    how many objects, so how many points and cubes; what to find now and on the expected photo
    2.2c expected photo the goal: the change painted on photos of the model from two sides
    3 masking           its own environment (3_masking/scripts/make_mask.py): points (stop here with --until points:
                        the user moves them and their cubes), cubes, six faces, the mask judge that corrects the cubes
                        until they hold the expected place, the mask
    2.3b inversion      VoxHammer: the masked area made new to fit the expected photo, everything else kept exactly
        result judge    change_check (did the masked surface change, did the rest stay) and result_judge (the model
                        next to the expected photo); not both passing: once more with another seed
    -> result.json (accepted: the next edit starts from it); --chat: every step and judge said in the project's chat
    on the Inpainting page (the model is looked at there in 3D; --check-sheet adds a before / after picture)

    python pipeline/2_inpainting/scripts/edit_part.py <project> --part boots --change "short red sneakers" [--picture p.png] [--until points]
    python pipeline/2_inpainting/scripts/edit_part.py <project> --edit 01_boots          # on from where it stopped

A step whose file is there is skipped (delete it to redo it); cubes changed after the mask was made remake the mask.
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
LIKE_FLOOR = 15  # below this "like" next to the expected photo a result is not accepted even when the 3D check passes:
# the mushroom's crown was never made, the top of its head was cut away, the 3D check saw "changed" (like 0, Dec 1);
# the lowest good result so far had 21 (the robot's crown)
PHOTO_SEEDS = (1, 2, 3)  # expected photos painted at most, until the photo check passes


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, default=str)
    os.replace(path + ".new", path)


def wait_for_gpu():
    while subprocess.run(["pgrep", "-f", "inpaint[.]py|make_model[.]py|rig_from_glb[.]py"], capture_output=True).stdout.strip():
        time.sleep(30)


def step_inversion(folder, request, mask, view, seed, report):
    out = os.path.join(folder, f"model_seed{seed}.glb")
    log = os.path.join(folder, f"log_seed{seed}.txt")
    # made again when it was made for another mask (its key next to it, Dec 7: a Make that stopped half way, then the
    # cubes changed and confirmed again, reused VoxHammer's old model); one from before the key is kept as it was
    stamp = out + ".mask"
    key = mask.get("key")
    if key and os.path.isfile(out) and os.path.isfile(stamp) and open(stamp).read().strip() != key:
        report(f"2.3b the model of seed {seed} was made for another mask: made again")
        os.remove(out)
    if not os.path.isfile(out):
        report(f"2.3b inversion: VoxHammer makes the masked area new (seed {seed})")
        cmd = [PY, _paths.script("inpaint.py"), request["model"], os.path.join(folder, view["after"]),
               "--points", os.path.join(folder, "mask_points.npy"), "--grow", str(mask["grow"]), "--method", "inversion",
               "--source", os.path.join(folder, view["before"]), "--soft", "2", "--seed", str(seed), "--out", out]
        if mask.get("room"):
            cmd += ["--room", str(mask["room"])]
        with open(log, "w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if os.path.isfile(out):  # the original outside the mask, VoxHammer's model only inside it (keep_outside.py)
            import keep_outside
            whole = os.path.join(folder, f"model_seed{seed}_whole.glb")
            os.replace(out, whole)
            kept = keep_outside.keep_outside(request["model"], whole, np.load(os.path.join(folder, "mask_points.npy")), out)
            report(f"2.3b the original kept outside the mask: {kept['kept_faces']:,} of its faces, "
                   f"{kept['new_faces']:,} new ones inside")
            if key:
                with open(stamp, "w") as f:
                    f.write(key)
    return out if os.path.isfile(out) else None


def check_sheet(folder, before_model, after_model, part):
    """before / after from three sides (Blender), as check.jpg."""
    out = os.path.join(folder, "check.jpg")
    env = {**os.environ, "CLAY_SIZE": "420", "CLAY_COLOURS": "1"}
    subprocess.run([BLENDER, "-b", "--python", _paths.script("clay_views.py"), "--", out, before_model, after_model],
                   env=env, capture_output=True)
    subprocess.run([PY, _paths.script("clay_views.py"), out, "before", f"after: {part}"], env=env, capture_output=True)
    return out if os.path.isfile(out) else None


def chat_reporter(project):
    """A report that also writes into the project's chat on the Inpainting page (a project of its folder), with the
    edit's pictures where they help: the expected photo, the points."""
    import inpainting_page as page
    name = os.path.basename(project)
    if os.path.realpath(os.path.dirname(project)) != os.path.realpath(page.ROOT):
        return print

    def report(text, pictures=()):
        print(time.strftime("%H:%M:%S"), text, flush=True)
        try:
            idx = []
            if pictures:
                from PIL import Image
                idx = [page.add_made(name, Image.open(p).convert("RGB")) for p in pictures if p and os.path.isfile(p)]
            page.inpainting_says(name, f"{time.strftime('%H:%M')} · {text}", sources=idx or None)
        except Exception as e:  # noqa: BLE001 (the chat never stops the edit)
            print("   (chat:", e, ")", flush=True)
    return report


def run(folder, until=None, report=print, ai=True, sheet=False, mask_settings=None):
    """The edit in `folder` (with request.json) from where it stands. Returns result.json's content, or the state where
    it stopped ({"stopped": step, ...})."""
    request = read_json(os.path.join(folder, "request.json"))
    project = os.path.dirname(os.path.dirname(folder))
    import request_check
    judged = request_check.check(request, folder)
    if judged["verdict"] == "redo":
        return {"stopped": "request", "judge": judged}
    wait_for_gpu()
    # the prompt judge: how many objects, points and cubes
    if not os.path.isfile(os.path.join(folder, "prompt_judge.json")):
        import prompt_judge
        pj = prompt_judge.judge(folder, ai, report)
    else:
        pj = read_json(os.path.join(folder, "prompt_judge.json"))
    if pj["verdict"] != "ok":
        return {"stopped": "prompt", "judge": pj}
    # the goal: the expected photo, checked by the vision AI before VoxHammer works on it (photo_check.py: the right
    # part, the right side, the pose kept, nothing else changed); off: painted again with the next seed
    import expected_photo
    import photo_check
    photos, best = None, None
    for seed in PHOTO_SEEDS:
        photos = expected_photo.expected(folder, seed, report)
        checked = photo_check.check(folder, seed, ai, report=report)
        report(f"2.2c photo check (seed {seed}): {checked['say']}")
        if best is None or checked["score"] > best[0]["score"]:
            best = (checked, photos)
        if checked["verdict"] == "pass":
            break
    if best[1] is not photos:  # none passed: the best one, its photos.json again
        photos = expected_photo.expected(folder, best[0]["seed"], report)
    try:
        report("2.2c the expected photo (the goal), from two sides:",
               [os.path.join(folder, v["after"]) for v in photos["views"]])
    except TypeError:  # a plain print takes no pictures
        pass
    # the masking environment
    import make_mask
    masked = make_mask.run(folder, os.path.basename(project), "points" if until in ("points", "centre") else None, ai, report,
                           mask_settings)
    if masked.get("stopped"):
        return masked
    try:
        mj = read_json(os.path.join(folder, "mask_judge.json"))
        report(f"3.5 mask judge: {mj['say']}", [os.path.join(folder, "expected_place.jpg"), os.path.join(folder, "points.jpg")])
    except (OSError, ValueError, TypeError):
        pass
    # regenerate, judged against the expected photo
    import change_check
    import result_judge
    points = np.load(os.path.join(folder, "mask_points.npy"))
    view = photos["views"][0]
    best = None
    for seed in SEEDS:
        model = step_inversion(folder, request, masked, view, seed, report)
        if not model:
            continue
        changed = change_check.check(request["model"], model, points)
        try:
            looked = result_judge.judge(folder, model)
        except Exception as e:  # noqa: BLE001 (the 3D measure still decides)
            looked = {"verdict": "?", "like": 0, "kept": 0, "say": f"result judge: {type(e).__name__}: {e}"[:200]}
        # a change mostly of colour (black gloves on the hands) keeps the shape: the 3D check says "same", but the photo
        # judge sees it inside the mask; then it counts as changed (nothing outside may have moved either way)
        three_d = changed["verdict"] == "ok" or (changed["verdict"] == "same" and looked["verdict"] == "pass"
                                                 and looked.get("part", 0) >= 55)
        if three_d and changed["verdict"] == "same":
            changed = dict(changed, verdict="ok", colour=True, say=changed["say"] + " (the shape stayed: a change of colour, seen on the photo)")
        report(f"   seed {seed}: {changed['say']}; {looked['say']}")
        three_d = three_d and looked.get("like", 0) >= LIKE_FLOOR  # nothing like the expected photo: not made
        ok = three_d and looked["verdict"] == "pass"
        score = (ok, three_d, looked.get("like", 0))
        if best is None or score > best[0]:
            best = (score, model, seed, changed, looked)
        if ok:
            break
    if best is None:
        result = {"accepted": False, "model": None, "say": "the inversion failed twice: see log_seed*.txt"}
    else:
        (ok, three_d, _), model, seed, changed, looked = best
        result = {"accepted": bool(three_d), "passed_both": bool(ok), "model": model, "seed": seed,
                  "changed": changed["inside"], "outside": changed["outside"], "change_check": changed,
                  "result_judge": looked, "say": f"{changed['say']}; {looked['say']}",
                  "check": check_sheet(folder, request["model"], model, request["part"]) if sheet else None}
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
    p.add_argument("--until", choices=["points"], help="stop after the points (for the user to move them)")
    p.add_argument("--no-ai", action="store_true", help="the judges without the vision AI")
    p.add_argument("--chat", action="store_true", help="every step and judge also in the project's chat on the page")
    p.add_argument("--mask", help='mask settings replacing the AI\'s, as JSON: \'{"room": 0}\' (use, grow, room)')
    p.add_argument("--check-sheet", action="store_true", help="a before / after picture from three sides (Blender)")
    a = p.parse_args()
    if a.edit:
        folder = os.path.join(a.project, "edits", a.edit)
    else:
        if not (a.part and a.change):
            p.error("a new edit needs --part and --change (or --edit to go on with one)")
        from edit_request import new_request
        folder = new_request(a.project, a.part, a.change, a.picture)
    report = chat_reporter(a.project) if a.chat else print
    print(json.dumps(run(folder, a.until, report, ai=not a.no_ai, sheet=a.check_sheet,
                         mask_settings=json.loads(a.mask) if a.mask else None), indent=1, default=str))


if __name__ == "__main__":
    main()
