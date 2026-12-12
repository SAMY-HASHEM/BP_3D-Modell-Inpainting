"""Node 2.2c: the expected photo. What the model should look like after the edit, painted by the picture model on a
photo of the model as it is, from two sides at a right angle: the side that shows the part best (the prompt judge
says which: a backpack the back), and the one next to it (height and width from the one, depth from the other).
It is made right after the prompt judge (2.1), before masking (3): the goal is set before the mask is.

The expected photo is the goal both judges measure against: the mask judge (3.5) finds the new thing on it and makes
every cube hold it (a mask may be bigger than the expected place, never smaller), and the result judge (2.3b)
compares the made model with it.

    python pipeline/2_inpainting/2.2c_picture_swap/scripts/expected_photo.py <edit folder>

Writes photos.json and, per side, before[_side].png (the model, its own colours, on #808080) and
after[_side]_seed<N>.png (the change painted on it). Needs request.json and prompt_judge.json (2.1).
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os

import numpy as np

SIZE = 1024
KEEP = (" Everything else on the figure stays exactly as it is: the same body, the same colours exactly as in this "
        "photo (the same skin and surface colour everywhere else, not greyer and not more colourful), the same pose, "
        "size and position, and this camera angle. ")
# (it said "a grey figure stays grey": the night's knee boots on a beige body came back grey on the front photo)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


SIDES = {"front": (0, 0), "left": (90, 0), "back": (180, 0), "right": (270, 0)}  # her left: azimuth 90


def where(part, view):
    """For a part on one side ("left hand"): where that side is on this photo. Image models take "left" as the
    picture's left: the night's sword for her left hand went into her right one (Nov 26)."""
    import re
    words = set(re.findall(r"[a-z]+", part.lower()))
    side = "left" if "left" in words and "right" not in words else "right" if "right" in words and "left" not in words else None
    if not side:
        return ""
    other = "right" if side == "left" else "left"
    azimuth = int(view[0]) % 360
    seen = {0: f"it is on the {other} side of this picture, because the figure faces the camera",
            180: f"it is on the {side} side of this picture, because we see the figure from behind",
            90: "it is the one nearer to the camera" if side == "left" else "it is the one on the far side, behind the body",
            270: "it is the one nearer to the camera" if side == "right" else "it is the one on the far side, behind the body"}
    near = min(seen, key=lambda a: min(abs(a - azimuth), 360 - abs(a - azimuth)))
    return (f" It is the figure's own {side} {' '.join(w for w in part.lower().split() if w not in ('left', 'right', 'the'))}: "
            f"{seen[near]}. Do not change the figure's {other} side. The arms and legs keep their pose.")


METAL = ("steel", "iron", "metal", "metallic", "armour", "armor", "chrome", "chainmail", "plate", "plates", "silver",
         "tin", "pauldron", "pauldrons", "gauntlet", "gauntlets", "helmet", "blade", "sword", "knife", "dagger")


def metal_colour(change):
    """For a metal thing: its own clear colour. The photo is asked for without shine (3D colours must not have light
    in them), and unlit steel came out the grey of the body: the shoulder plates were hardly seen (Nov 29)."""
    import re
    words = set(re.findall(r"[a-z]+", change.lower()))
    if not words & set(METAL):
        return ""
    gold = words & {"gold", "golden", "brass", "bronze", "copper"}
    return (" Paint the metal in its own clear flat colour, clearly darker and different from the figure's body: "
            + ("rich gold or bronze." if gold else "a dark cool blue-grey steel, with darker grey edges and rivets.")
            + " It must stand out against the body even without any shine.")


def reference_names(request):
    """The reference pictures' file names (up to 5; an older request has only "picture")."""
    names = [n for n in (request.get("pictures") or []) if n]
    return names or ([request["picture"]] if request.get("picture") else [])


def turned(view):
    """How the camera sees the figure: a reference is mostly drawn from the front, and on the side photo the picture
    model pasted the reference's front face onto it, facing the camera (Samy's robot with a baby's head, Dec 7)."""
    azimuth = int(view[0]) % 360
    if azimuth in (90, 270):
        return (" This photo shows the figure from its side, in profile. Draw the new part turned with the figure, as it "
                "looks from the side, in profile: not facing the camera, even if a reference shows it from the front.")
    if azimuth == 180:
        return (" This photo shows the figure from behind. Draw the new part as it looks from behind (for a head: the "
                "back of the head), even if a reference shows it from the front.")
    return ""


def instruction(request, judged, view=(0, 0)):
    from picture_steps import NO_LIGHT
    part, change = request["part"], request["change"]
    if request.get("simple"):  # one prompt line: the painted part (as the judge found it) becomes what the prompt says
        part = judged.get("find") or "painted part"
    side = where(part, view) + metal_colour(change) + turned(view)
    count = len(reference_names(request))
    copy = "" if not count else (
        " Copy it exactly from the second picture: the same design, shape, proportions, colours, material and "
        "details; do not draw your own version of it.") if count == 1 else (
        f" Pictures 2 to {count + 1} show the same new thing (from different sides or in different details): copy it "
        "exactly from them, the same design, shape, proportions, colours, material and details; do not draw your own "
        "version of it.")
    if judged.get("kind") == "add":
        return f"Put {change} on the {judged.get('find') or part} of this figure.{side}{copy}{KEEP}{NO_LIGHT}"
    return f"Change only the {part} of this figure: make it {change}.{side}{copy}{KEEP}{NO_LIGHT}"


def expected(folder, seed=1, report=print):
    """The expected photos of the edit in `folder` (both sides); returns photos.json's content."""
    from PIL import Image
    from views12 import photograph
    request = read_json(os.path.join(folder, "request.json"))
    judged = read_json(os.path.join(folder, "prompt_judge.json")) if os.path.isfile(os.path.join(folder, "prompt_judge.json")) else {}
    main = SIDES.get(str(judged.get("side", "front")).lower(), SIDES["front"])
    views = [("", main), ("_side", ((main[0] + 90) % 360, 0))]
    text = instruction(request, judged)
    reference = [Image.open(os.path.join(folder, n)).convert("RGB") for n in reference_names(request)] or None
    out = {"views": [], "instruction": text, "seed": seed}
    painted = False
    for suffix, view in views:
        before = os.path.join(folder, f"before{suffix}.png")
        after = os.path.join(folder, f"after{suffix}_seed{seed}.png")
        if not os.path.isfile(before):
            pictures, _ = photograph(request["model"], [view], size=SIZE, colours=True)
            pictures[0].save(before)
        if not os.path.isfile(after):
            import picture_tools as pt
            report(f"2.2c the expected photo from azimuth {view[0]} (seed {seed})")
            b = Image.open(before).convert("RGB")
            pt.edit(b, instruction(request, judged, view), seed=seed, reference=reference).resize(b.size).save(after)
            painted = True
        out["views"].append({"view": list(view), "before": os.path.basename(before), "after": os.path.basename(after)})
    if painted:
        import picture_tools as pt
        pt.stop()
    write_json(os.path.join(folder, "photos.json"), out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="the edit's folder")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(expected(a.folder, a.seed), indent=1))


if __name__ == "__main__":
    main()
