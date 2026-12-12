"""The Slicer one step at a time, as the user leads it (Nov 25): each step's pictures go into the project's chat on
the page and wait there for the user's word.

  python slicer_steps.py new   <name> <picture> [<picture> ...]   a test project from pictures (front, back, ...)
  python slicer_steps.py apose <name>                             step 1: the A-pose, front and back, without light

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
    front = sp.edit(front_in, APOSE.format(side="from the front, facing the camera") + NO_LIGHT, seed=1)
    i_front = page.add_made(name, front)
    best = None
    for seed in (1, 2, 3):  # the back must be the front's pose: its outline mirrored on the front's
        back = sp.edit(back_in, APOSE.format(side="from behind, her back to the camera") +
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


if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "new":
        new(name, sys.argv[3:])
    elif cmd == "apose":
        apose(name)
