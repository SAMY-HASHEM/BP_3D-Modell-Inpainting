"""The Slicer one step at a time, as the user leads it (Nov 25): each step's pictures go into the project's chat on
the page and wait there for the user's word.

  python slicer_steps.py new   <name> <picture> [<picture> ...]   a test project from pictures (front, back, ...)
  python slicer_steps.py apose <name>                             step 1: the A-pose, front and back, without light
  python slicer_steps.py base  <name>                             step 2: the base body, front and back, uncoloured
  python slicer_steps.py sides <name>                             the side views (her left) of steps 1 and 2

Why without light: light comes from the 3D program's lamps and sun later. A picture with light painted in gives the
3D model baked-in shadows and highlights that are wrong under any other light (the user: "lighting is killing the
model"). And the back must keep exactly the front's pose: when they disagree (demon, v26: narrower legs, other
heels), TRELLIS.2 folds the surface and it renders speckled dark.
"""
import base64
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
import slicer_page as page  # noqa: E402

NO_LIGHT = ("Completely flat, even, shadowless lighting like an unlit base-colour texture: no shadows, no highlights, "
            "no shine, no reflections, no rim light, no dark or bright sides; every surface shows only its own colour. "
            "Plain flat #808080 grey background, no shadow on the floor, no text.")
APOSE = ("Show only this woman, alone: remove the cat, the rifle, the pistol and its holster, every weapon. "
         "She stands in a wide A-pose seen exactly {side}: standing straight, the head straight, arms straight down "
         "and away from the body at 45 degrees, hands open, the legs straight and wide apart, the feet one and a half "
         "shoulder widths apart, flat on the ground, a clear gap between the legs all the way up. Keep her face, hair, "
         "body and every piece of her outfit exactly as they are, whole, nothing cut by the picture's edge. ")


KEEP = ("Every detail of the outfit stays exactly as it is in this picture, in the same place: every strap, belt and "
        "buckle, every chain, stud and seam, every fold. Nothing is added from other views and nothing is left out. ")
SIDE = ("The same character in the same wide A-pose, seen exactly from her left side in profile (the camera turned 90 "
        "degrees): she looks to the left of the picture, her body seen from the side, the arm nearest to the camera in "
        "front of the body, the legs one behind the other only as far as the wide stance shows from the side. The same "
        "height, the same size and the same position of head and feet in the picture as here. Every piece of the "
        "outfit as it looks from the side, matching the second picture (her back). ")


def new(name, pictures):
    files = [{"name": os.path.basename(p), "data": base64.b64encode(open(p, "rb").read()).decode()} for p in pictures]
    page.new_project(name, files)
    os.remove(os.path.join(page.ROOT, name, "plan_request.json"))  # no automatic plan: the user leads step by step
    chat = page.load_chat(name, page.state(name))  # and not its "planning the parts" note
    chat["messages"] = [m for m in chat["messages"] if "to plan the parts" not in m.get("text", "")]
    page.save(page.chat_path(name), chat)
    page.slicer_says(name, f"Test project with {len(pictures)} pictures: #1 front, #2 back. We go one step at a time.",
                     sources=list(range(len(pictures))))
    print("project", name)


def silhouette(picture):
    """The figure's outline (BiRefNet; the edit model's background is not exactly #808080, so a colour test
    took the whole canvas and every back scored 100 %)."""
    import slicer_pictures as sp
    cut = sp.cut_out(picture, keep_frame=True)
    cut = cut[0] if isinstance(cut, tuple) else cut
    return np.asarray(cut.getchannel("A")) > 128


def matches(front, back):
    """How well the back's outline (mirrored) lies on the front's: the pose must be the same."""
    f, b = silhouette(front), silhouette(back)[:, ::-1]
    return (f & b).sum() / max((f | b).sum(), 1)


def apose(name):
    import slicer_pictures as sp
    folder = os.path.join(page.ROOT, name)
    plan = page.state(name)
    src = [os.path.join(page.PROJECT, s) for s in plan["sources"]]
    front_in, back_in = Image.open(src[0]).convert("RGB"), Image.open(src[1]).convert("RGB")
    front = sp.edit(front_in, APOSE.format(side="from the front, facing the camera") + KEEP + NO_LIGHT, seed=1)
    i_front = page.add_made(name, front)
    best = None
    for seed in (1, 2, 3):  # the back must be the front's pose: its outline mirrored on the front's
        back = sp.edit(back_in, APOSE.format(side="from behind, her back to the camera") + KEEP +
                       "Exactly the same pose, leg spread, arm angles, size and position as the second picture. " + NO_LIGHT,
                       seed=seed, reference=front)
        score = matches(front, back)
        print(f"back seed {seed}: outline on the front's {score:.0%}", flush=True)
        if best is None or score > best[0]:
            best = (score, back)
        if score > 0.85:
            break
    i_back = page.add_made(name, best[1])
    sp.stop()
    page.slicer_says(name, f"Step 1: the A-pose without light, front #{i_front + 1} and back #{i_back + 1}. "
                           f"The back's outline (mirrored) lies {best[0]:.0%} on the front's.",
                     sources=[i_front, i_back])
    print("front", i_front + 1, "back", i_back + 1, f"match {best[0]:.0%}")


BASE = ("Turn her into a smooth bare mannequin body with exactly her body: remove all the clothes, the coat, the "
        "belts, the straps, the tights, the shoes, the hair, the jewellery and every accessory. Exactly the same body "
        "shape and size 1 to 1: the same shoulders, chest, waist, hips, bottom, thighs, legs and feet, the same height, "
        "the same wide A-pose, the same size and position in the picture, the same camera. Where clothes were wide, "
        "the body under them is a normal slim body of the same build. A smooth bald head with her face shape, smooth "
        "hands and bare feet standing flat. Like a shop mannequin it has no anatomical details: a smooth rounded chest "
        "without any points, a smooth plain crotch, no muscle lines. Uncoloured: one even matte light-grey clay "
        "material all over, like an untextured 3D model. ")


def base(name):
    """Step 2: the base body every part is put on, then rigged. Uncoloured grey and without light: its shape is
    all it carries (colour comes at the very end)."""
    import slicer_pictures as sp
    plan = page.state(name)
    made = plan.get("made") or []
    front_apose, back_apose = (Image.open(os.path.join(page.PROJECT, plan["sources"][i])).convert("RGB") for i in made[:2])
    front = sp.edit(front_apose, BASE + "Seen from the front. " + NO_LIGHT, seed=1)
    i_front = page.add_made(name, front)
    best = None
    for seed in (1, 2, 3):
        back = sp.edit(back_apose, BASE + "Seen from behind, the back to the camera: the same body, pose, size and "
                       "position as the second picture, seen from the back. " + NO_LIGHT, seed=seed, reference=front)
        score = matches(front, back)
        print(f"back seed {seed}: outline on the front's {score:.0%}", flush=True)
        if best is None or score > best[0]:
            best = (score, back)
        if score > 0.9:
            break
    i_back = page.add_made(name, best[1])
    on_apose = matches(front, front_apose.transpose(Image.FLIP_LEFT_RIGHT))  # (matches mirrors its second picture)
    sp.stop()
    page.slicer_says(name, f"Step 2: the base body, uncoloured grey and without light, front #{i_front + 1} and back "
                           f"#{i_back + 1}. The back's outline lies {best[0]:.0%} on the front's.",
                     sources=[i_front, i_back])
    print("front", i_front + 1, "back", i_back + 1, f"match {best[0]:.0%}, base on the A-pose {on_apose:.0%}")


def rows(picture):
    m = silhouette(picture)
    ys = np.nonzero(m.any(1))[0]
    return ys.min(), ys.max()


def side(name, front, back, instruction, label, tries=3):
    """A side view (the character's left) made from the front, with the back as reference: front and back cannot
    show where things are forward or backward (the user, Nov 25). Kept only if head and feet are at the front's
    rows (the same height in the picture)."""
    import slicer_pictures as sp
    top, bottom = rows(front)
    best = None
    for seed in range(1, tries + 1):
        pic = sp.edit(front, instruction + NO_LIGHT, seed=seed, reference=back)
        t, b = rows(pic)
        off = (abs(t - top) + abs(b - bottom)) / max(bottom - top, 1)
        print(f"{label} side seed {seed}: head/feet off by {off:.1%} of the height", flush=True)
        if best is None or off < best[0]:
            best = (off, pic)
        if off < 0.02:
            break
    return best


def sides(name):
    """Step 1 and 2 side views for a project that has front and back already."""
    import slicer_pictures as sp
    plan = page.state(name)
    made = plan.get("made") or []
    pic = lambda i: Image.open(os.path.join(page.PROJECT, plan["sources"][made[i]])).convert("RGB")
    off, apose_side = side(name, pic(0), pic(1), SIDE + KEEP, "A-pose")
    i_a = page.add_made(name, apose_side)
    off_b, base_side = side(name, apose_side, pic(3), BASE + "Seen exactly from her left side in profile, the same as "
                            "this picture: the same pose, height, size and position. ", "base", tries=2)
    i_b = page.add_made(name, base_side)
    sp.stop()
    page.slicer_says(name, f"Side views (her left), for forward and backward: the A-pose #{i_a + 1} (head and feet "
                           f"{off:.1%} off the front's) and the base body #{i_b + 1}.", sources=[i_a, i_b])
    print("A-pose side", i_a + 1, "base side", i_b + 1)


def detail(picture, box, reference, thing, seed=1, feather=0.12):
    """Small details drift when the edit model redraws a whole figure in a new pose (the gunner's bullets: fewer,
    misplaced, flat spikes on the side view). So one area is cut out (a square `box`), redrawn with that area of the
    original as the second picture, and pasted back with soft edges; pose and outline stay."""
    import slicer_pictures as sp
    from PIL import ImageFilter
    area = picture.crop(box)
    text = (f"Redraw only {thing} in this picture so that they look exactly like {thing} in the second picture: the "
            "same shapes, materials, number, spacing and way they are attached. Keep everything else in this picture "
            "exactly as it is: the pose, the camera angle, the outline, the clothes, the colours. " + NO_LIGHT)
    new = sp.edit(area, text, seed=seed, reference=reference).resize(area.size, Image.LANCZOS)
    w, h = area.size
    m = int(feather * w)
    mask = Image.new("L", area.size, 0)
    mask.paste(255, (m, m, w - m, h - m))
    mask = mask.filter(ImageFilter.GaussianBlur(m / 2))
    out = picture.copy()
    out.paste(new, box[:2], mask)
    return out


if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "new":
        new(name, sys.argv[3:])
    elif cmd == "apose":
        apose(name)
    elif cmd == "base":
        base(name)
    elif cmd == "sides":
        sides(name)
