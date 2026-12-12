"""The picture steps (node 1.0 pictures): a project from pictures, the A-pose, the base body, the side views, a
detail redrawn, a piece of the A-pose; and the outline tools the other nodes use (silhouette, rows, matches).

    python picture_steps.py new   <name> <picture> [<picture> ...]   a project from pictures (front, back, ...)
    python picture_steps.py apose <name>       the A-pose, front and back, without light
    python picture_steps.py base  <name>       the base body, front and back, uncoloured
    python picture_steps.py sides <name>       the side views of the A-pose and the base body

(Split out of the Inpainting page's picture_steps.py, Nov 25.) Why without light: light comes from the 3D program's
lamps later; light painted in is baked into the model. The back keeps exactly the front's pose: when they
disagree TRELLIS.2 folds the surface.
"""
import os
import sys
import time

import numpy as np
from PIL import Image

import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
HERE = os.path.dirname(os.path.realpath(__file__))
import inpainting_page as page  # noqa: E402  (the project's chat and pictures)



NO_LIGHT = ("Completely flat, even, shadowless lighting like an unlit base-colour texture: no shadows, no highlights, "
            "no shine, no reflections, no rim light, no dark or bright sides; every surface shows only its own colour. "
            "Plain flat #808080 grey background, no shadow on the floor, no text.")


APOSE = ("Show only this character, alone: remove anything held in the hands (weapons, tools) and any animal or "
         "object next to it. It stands in a wide A-pose seen exactly {side}: standing straight, the head straight, arms "
         "straight down and away from the body at 45 degrees, hands open, the legs straight and wide apart, the feet "
         "one and a half shoulder widths apart, flat on the ground, a clear gap between the legs all the way up. Keep "
         "its face, hair, headwear, body and every piece of its outfit exactly as they are, whole, nothing cut by the "
         "picture's edge. ")


KEEP = ("Every detail of the outfit stays exactly as it is in this picture, in the same place: every strap, belt and "
        "buckle, every chain, stud and seam, every fold. Nothing is added from other views and nothing is left out. ")


SIDE = ("The same character in the same wide A-pose, seen exactly from its left side in profile (the camera turned 90 "
        "degrees): it looks to the left of the picture, its body seen from the side, the arm nearest to the camera in "
        "front of the body, the legs one behind the other only as far as the wide stance shows from the side. The same "
        "height, the same size and the same position of head and feet in the picture as here. Every piece of the "
        "outfit as it looks from the side, matching the second picture (its back). ")


def new(name, pictures):
    files = [{"name": os.path.basename(p), "data": base64.b64encode(open(p, "rb").read()).decode()} for p in pictures]
    page.new_project(name, files)
    os.remove(os.path.join(page.ROOT, name, "plan_request.json"))  # no automatic plan: the user leads step by step
    chat = page.load_chat(name, page.state(name))  # and not its "planning the parts" note
    chat["messages"] = [m for m in chat["messages"] if "to plan the parts" not in m.get("text", "")]
    page.save(page.chat_path(name), chat)
    page.inpainting_says(name, f"Test project with {len(pictures)} pictures: #1 front, #2 back. We go one step at a time.",
                     sources=list(range(len(pictures))))
    print("project", name)


def silhouette(picture):
    """The figure's outline (BiRefNet; the edit model's background is not exactly #808080, so a colour test
    took the whole canvas and every back scored 100 %)."""
    import picture_tools as sp
    cut = sp.cut_out(picture, keep_frame=True)
    cut = cut[0] if isinstance(cut, tuple) else cut
    return np.asarray(cut.getchannel("A").resize(picture.size)) > 128  # (BiRefNet's cut is 2048: back to the picture)


def matches(front, back):
    """How well the back's outline (mirrored) lies on the front's: the pose must be the same."""
    f, b = silhouette(front), silhouette(back)[:, ::-1]
    return (f & b).sum() / max((f | b).sum(), 1)


def apose(name):
    import picture_tools as sp
    folder = os.path.join(page.ROOT, name)
    plan = page.state(name)
    src = [os.path.join(page.PROJECT, s) for s in plan["sources"]]
    front_in, back_in = Image.open(src[0]).convert("RGB"), Image.open(src[1]).convert("RGB")
    front = sp.edit(front_in, APOSE.format(side="from the front, facing the camera") + KEEP + NO_LIGHT, seed=1)
    i_front = page.add_made(name, front)
    best = None
    for seed in (1, 2, 3):  # the back must be the front's pose: its outline mirrored on the front's
        back = sp.edit(back_in, APOSE.format(side="from behind, its back to the camera") + KEEP +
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
    page.inpainting_says(name, f"Step 1: the A-pose without light, front #{i_front + 1} and back #{i_back + 1}. "
                           f"The back's outline (mirrored) lies {best[0]:.0%} on the front's.",
                     sources=[i_front, i_back])
    print("front", i_front + 1, "back", i_back + 1, f"match {best[0]:.0%}")


BASE = ("Turn the character into a smooth bare mannequin body with exactly its body: remove all the clothes, the "
        "hat and headwear, the belts, the straps, the shoes, the hair, the jewellery and every accessory. Exactly the same body "
        "shape and size 1 to 1: the same shoulders, chest, waist, hips, bottom, thighs, legs and feet, the same height, "
        "the same wide A-pose, the same size and position in the picture, the same camera. Where clothes were wide, "
        "the body under them is a normal body of the same build. A smooth bald head with its face shape, smooth "
        "hands and bare feet standing flat. Like a shop mannequin it has no anatomical details: a smooth rounded chest "
        "without any points, a smooth plain crotch, no muscle lines. Uncoloured: one even matte light-grey clay "
        "material all over, like an untextured 3D model. "
        "Keep the character's own proportions exactly, also when it is a stylised cartoon or toy figure: the head as big "
        "as it is here (under any hat or hair), the torso as short or long, the arms and legs as short, long, thin or "
        "thick, the hands and feet as big as here, the same height and width in the picture as its body. Do not turn it "
        "into a realistic adult human and do not add muscles. ")


UNDRESS = ("Take off everything this character wears and carries: hats and headwear and what sticks out of them, "
           "collars, plates, bands, belts, aprons, skirts, rings, ropes, shoes, boots and every other piece. Show the "
           "character's own bare body underneath, exactly as this character is built: the same proportions (also when "
           "it is a cartoon or toy figure), the same head (its shape under any hat or hair), the same body, the same "
           "arms, hands, legs and feet, the same wide A-pose, size and position. A plain smooth doll body: no clothes, "
           "no nipples, no genitals, no muscles. ")


def bare(picture, words="", seed=1, reference=None):
    """The base body in two steps: the character undressed to its own bare body, then grey clay. (Asked for a
    "mannequin" in one go, the edit model drew a realistic muscular adult man for a toy-like mushroom figure, twice:
    the word pulls it to a shop mannequin whatever proportions are asked for, Nov 25.)"""
    import picture_tools as sp
    body = sp.edit(picture, UNDRESS + words + NO_LIGHT, seed=seed, reference=reference)
    return sp.edit(body, GREY_CLAY + NO_LIGHT, seed=1), body


def base(name):
    """Step 2: the base body every part is put on, then rigged. Uncoloured grey and without light: its shape is
    all it carries (colour comes at the very end)."""
    import picture_tools as sp
    plan = page.state(name)
    made = plan.get("made") or []
    front_apose, back_apose = (Image.open(os.path.join(page.PROJECT, plan["sources"][i])).convert("RGB") for i in made[:2])
    front, front_body = bare(front_apose, "Seen from the front. ")
    i_front = page.add_made(name, front)
    best = None
    for seed in (1, 2, 3):
        back, _ = bare(back_apose, "Seen from behind, the back to the camera: the same body, pose, size and position as "
                       "the second picture, seen from the back. ", seed=seed, reference=front_body)
        score = matches(front, back)
        print(f"back seed {seed}: outline on the front's {score:.0%}", flush=True)
        if best is None or score > best[0]:
            best = (score, back)
        if score > 0.9:
            break
    i_back = page.add_made(name, best[1])
    on_apose = matches(front, front_apose.transpose(Image.FLIP_LEFT_RIGHT))  # (matches mirrors its second picture)
    sp.stop()
    page.inpainting_says(name, f"Step 2: the base body, uncoloured grey and without light, front #{i_front + 1} and back "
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
    import picture_tools as sp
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
    import picture_tools as sp
    plan = page.state(name)
    made = plan.get("made") or []
    pic = lambda i: Image.open(os.path.join(page.PROJECT, plan["sources"][made[i]])).convert("RGB")
    off, apose_side = side(name, pic(0), pic(1), SIDE + KEEP, "A-pose")
    i_a = page.add_made(name, apose_side)
    import picture_tools as sp_
    base_side, _ = bare(apose_side, "Seen exactly from its left side in profile, the same as this picture: the same "
                        "pose, height, size and position. ", reference=pic(2))
    off_b = 0.0
    i_b = page.add_made(name, base_side)
    sp.stop()
    page.inpainting_says(name, f"Side views (her left), for forward and backward: the A-pose #{i_a + 1} (head and feet "
                           f"{off:.1%} off the front's) and the base body #{i_b + 1}.", sources=[i_a, i_b])
    print("A-pose side", i_a + 1, "base side", i_b + 1)


def detail(picture, box, reference, thing, seed=1, feather=0.12):
    """Small details drift when the edit model redraws a whole figure in a new pose (the gunner's bullets: fewer,
    misplaced, flat spikes on the side view). So one area is cut out (a square `box`), redrawn with that area of the
    original as the second picture, and pasted back with soft edges; pose and outline stay."""
    import picture_tools as sp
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


GREY_CLAY = ("The same picture as an unpainted grey clay sculpt: every shape, seam, fold, strap and detail kept exactly, "
             "one even matte light-grey material, no colours, no patterns. ")


def views_of(name, front_i, side_i, back_i):
    plan = page.state(name)
    return [Image.open(os.path.join(page.PROJECT, plan["sources"][i])).convert("RGB") for i in (front_i, side_i, back_i)]


def piece(name, label, keep, remove, sources=(2, 6, 3), seeds=(1, 2)):
    """One object of a major part, from the A-pose's front, side and back (keeping their frame, so it lies on the
    base body): coloured (for the colours at the very end) and grey clay (for the shape)."""
    import picture_tools as sp
    front_a, side_a, back_a = views_of(name, *sources)
    text = (f"Show only {keep}, exactly where and how it is in this picture: the same size, position, pose and "
            f"camera. Remove {remove}; nothing else is added. " + KEEP + NO_LIGHT)
    front = sp.edit(front_a, text + "Seen from the front.", seed=seeds[0])
    side = sp.edit(side_a, text + "Seen from her left side, the same as the second picture from the side.", seed=seeds[0],
                   reference=front)
    back = sp.edit(back_a, text + "Seen from behind, the same as the second picture from the back.", seed=seeds[0],
                   reference=front)
    colour = [page.add_made(name, p) for p in (front, side, back)]
    grey = [page.add_made(name, sp.edit(p, GREY_CLAY + NO_LIGHT, seed=1)) for p in (front, side, back)]
    sp.stop()
    page.inpainting_says(name, f"{label}: coloured (only for the colours at the end):", sources=colour,
                     views=["front", "side", "back"])
    page.inpainting_says(name, f"{label}: grey clay (for the 3D shape):", sources=grey, views=["front", "side", "back"])
    print(label, "colour", [i + 1 for i in colour], "grey", [i + 1 for i in grey])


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
    elif cmd == "piece":  # piece <name> <label> <keep> <remove>
        piece(name, sys.argv[3], sys.argv[4], sys.argv[5])
