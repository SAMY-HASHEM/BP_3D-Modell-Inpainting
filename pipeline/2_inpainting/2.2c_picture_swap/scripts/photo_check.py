"""Node 2.2c's judge: is the expected photo the goal that was asked for, before VoxHammer spends 15 minutes on it?

Most of the week's failed edits began with a wrong expected photo, not a wrong mask: the night's knife and sword in the
other hand, the sword's arm raised (VoxHammer can't move an arm), the toaster's toast taken away for the book, the
backpack painted on the chest (Nov 26-28). The vision AI (Qwen3.8-27B: on the same pictures it told the figure's own
right hand, Nov 29) looks at the photo before and after the edit and says:

    changed_where_asked   the change is on the part that was named
    picture_side          on which side of the picture the change is (checked against where the figure's own left or
                          right part is on this photo, when the part names a side): measured from the changed pixels
                          (measured_side); the AI's answer only when too little changed to measure
    pose_kept             arms and legs where they were (a raised arm can't be made by masking)
    rest_kept             nothing else changed: no part gone, nothing else added
    matches_request       it shows what was asked for

pass: all of them; else the photo is painted again with the next seed (edit_part.py, up to SEEDS photos), and the best
one is kept when none passes. Written to photo_check_seed<N>.json; the score orders the photos.

    python pipeline/2_inpainting/2.2c_picture_swap/scripts/photo_check.py <edit folder> [--seed 1]
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import re

QUESTION = """Picture 1 shows a 3D figure. Picture 2 is the same figure after an edit; it should differ ONLY in this:
the {part} of the figure: {change}.
Compare the two pictures carefully and answer with JSON only:
{{"changed_where_asked": true or false (the difference is on the {part}),
 "picture_side": "left", "right", "middle" or "none" (on which side of the picture the changed part is),
 "pose_kept": true or false (every arm and leg is in the same position as in picture 1),
 "rest_kept": true or false (nothing else changed: no part removed, nothing else added or moved),
 "matches_request": true or false (picture 2 shows {change}),
 "problem": "a few words, or empty"}}"""


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def side_word(part):
    words = set(re.findall(r"[a-z]+", part.lower()))
    if "left" in words and "right" not in words:
        return "left"
    if "right" in words and "left" not in words:
        return "right"
    return None


def picture_side(part, view):
    """Where the figure's own left or right part is on a photo from `view` (left / right of the picture), or None when
    the part names no side or the photo shows it from the side (front and back only: from the side both are in the
    middle of the picture)."""
    side = side_word(part)
    if not side:
        return None
    azimuth = int(view[0]) % 360
    if min(azimuth, 360 - azimuth) <= 30:  # from the front: her right is on the picture's left
        return "left" if side == "right" else "right"
    if abs(azimuth - 180) <= 30:  # from behind: as she sees it
        return side
    return None


def measured_side(before, after, least=400, near=0.04):
    """Which side of the picture changed: "left", "right" or "middle", measured from the pixels that differ between the
    photo before and the expected photo (the middle of the changed pixels against the middle of the figure), or None
    when too few changed to say. The vision AI, asked for the picture's side, said "left" three times for a knife in the
    robot's left hand that is on the picture's right (it took the figure's own left, Dec 2)."""
    import numpy as np
    b = np.asarray(before.convert("RGB"), int)
    a = np.asarray(after.convert("RGB").resize(before.size), int)
    figure = np.abs(b - 128).sum(-1) > 24  # the figure on the photos' #808080
    if not figure.any():
        return None
    cols = np.flatnonzero(figure.any(0))
    middle, width = (cols.min() + cols.max()) / 2, max(cols.max() - cols.min(), 1)
    xs = np.nonzero(np.abs(a - b).sum(-1) > 90)[1]
    if len(xs) < least:
        return None
    offset = (xs.mean() - middle) / width
    return "middle" if abs(offset) < near else "right" if offset > 0 else "left"


def check(folder, seed=1, ai=True, model=None, report=print):
    """The check of the expected photo of `seed` (its main view): a dict with the answers, "verdict" ("pass" / "redo"),
    "score" (more is better) and "say"; written to photo_check_seed<N>.json."""
    from PIL import Image
    import organise_pictures as vision
    request = read_json(os.path.join(folder, "request.json"))
    photos = read_json(os.path.join(folder, "photos.json"))
    view = photos["views"][0]
    before = Image.open(os.path.join(folder, view["before"])).convert("RGB")
    after = Image.open(os.path.join(folder, view["after"])).convert("RGB")
    part, change = request["part"], request["change"]
    result = {"seed": seed, "view": view["view"]}
    if not ai:
        result.update(verdict="pass", score=0, say="not checked (no vision AI)")
        return result
    own = model is None
    if own:
        model = vision.load(vision.MODELS[0], cpu=False)
    try:
        data, text = vision.ask(model[0], model[1], [vision.shrink(before, 896), vision.shrink(after, 896)],
                                QUESTION.format(part=part, change=change), max_tokens=300)
    finally:
        if own:
            del model
    want_side = picture_side(part, view["view"])
    seen_side = measured_side(before, after) or str(data.get("picture_side", "")).lower()  # measured; the AI's word only
    side_ok = want_side is None or seen_side == want_side                                 # when too little changed
    checks = {"changed_where_asked": data.get("changed_where_asked") is True,
              "side": side_ok,
              "pose_kept": data.get("pose_kept") is True,
              "rest_kept": data.get("rest_kept") is True,
              "matches_request": data.get("matches_request") is True}
    failed = [k for k, ok in checks.items() if not ok]
    result.update(answer=data or text[:300], checks=checks, want_side=want_side, seen_side=seen_side,
                  verdict="pass" if not failed else "redo",
                  score=sum(checks.values()) + (2 if checks["side"] and checks["changed_where_asked"] else 0),
                  say=("the expected photo shows what was asked" if not failed else
                       "the expected photo is off: " + ", ".join({"changed_where_asked": "not on the part asked",
                                                                   "side": f"on the wrong side (should be the picture's {want_side})",
                                                                   "pose_kept": "the pose changed",
                                                                   "rest_kept": "something else changed",
                                                                   "matches_request": "not what was asked"}[k] for k in failed)
                       + (f" ({data.get('problem')})" if data.get("problem") else "")))
    with open(os.path.join(folder, f"photo_check_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(check(a.folder, a.seed), indent=1))


if __name__ == "__main__":
    main()
