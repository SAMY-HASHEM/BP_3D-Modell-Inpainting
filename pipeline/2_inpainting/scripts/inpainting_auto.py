"""The Inpainting page on its own, every step in a row, the way the user led it by hand on the gunner (Nov 25): each step's
pictures and models go into the project's chat on the page as it goes.

  1 A-pose        front and back (and the side), without light, the back keeping the front's pose
  2 base body     the same body bare, uncoloured grey; its side
  3 base 3D       TRELLIS.2 multi-diffusion from front, side and back; the rig head's skeleton
  4 objects       one by one from the inside to the outside, the face and the headwear last; for each:
                  a photo of the current model (front), the object put on it (the edit model, the character's own
                  picture as reference), a mask of whole smooth body sections by the skeleton taken on the current
                  model (so a later object can sit on an earlier one), then VoxHammer: inversion, the masked sections
                  made new; tight objects keep the body's structure (else the regenerated shoulders grew round the
                  neck), objects standing off the body get a free zone of empty space to grow into; a masked place that
                  did not really change is made again with another seed (the user's rule)

    python pipeline/2_inpainting/scripts/inpainting_auto.py <project> <character.json>

character.json: {"pictures": [front, back, three-quarter...], "objects": [{"name", "thing", "sections",
"free" or "keep": true, "room"}...]} (sections: picture_steps.SEGMENTS names, "thighs<0.2" for the first fifth).
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
import inpainting_page as page  # noqa: E402
import mask_file, picture_steps, views12, voxel_mask  # noqa: E402  (the nodes' steps)

PROJECT = page.PROJECT
PY = sys.executable
BLENDER = os.path.join(PROJECT, "blender", "blender")

DRESS = ("Put onto this grey figure exactly the {thing} shown in the second picture, and nothing else: copy it from the "
         "second picture exactly, the same design, the same style and proportions (stylised and cartoon-like when it is "
         "so there), the same shape, height, width, colours, material and details, in the same place on the body. "
         "Do not draw your own version of it. Everything already on the figure stays exactly as it is; the figure "
         "keeps exactly its pose, its size, its position and this camera angle. ")


def object_reference(name, points, obj, margin=0.25):
    """The object's own area cut from the A-pose front: the reference the edit model copies it from. (With the whole
    character as reference it drew its own idea of the thing: tall realistic riding boots for the mushroom's short
    chunky cartoon boots, Nov 25.) The mask's points are put on the base body's front picture (it shares the
    A-pose's frame) through the skeleton, and the same box is cut from the A-pose; headwear reaches to the top."""
    plan = page.state(name)
    made = plan["made"]
    apose = Image.open(os.path.join(PROJECT, plan["sources"][made[0]])).convert("RGB")
    base_front = Image.open(os.path.join(PROJECT, plan["sources"][made[2]])).convert("RGB")
    xy = voxel_mask.to_picture(name, base_front, "front")(points)[:, :2]
    x0, y0 = xy.min(0); x1, y1 = xy.max(0)
    w, h = x1 - x0, y1 - y0
    pad = margin * max(w, h, 0.08 * apose.height)
    box = [x0 - pad, y0 - pad, x1 + pad, y1 + pad]
    if obj.get("room"):  # a hat or what sits on it: everything above the head too
        box[1] = 0
    side = max(box[2] - box[0], box[3] - box[1])
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    box = [int(max(0, cx - side / 2)), int(max(0, cy - side / 2)), int(min(apose.width, cx + side / 2)),
           int(min(apose.height, cy + side / 2))]
    return apose.crop(box)


def say(name, text, pictures=(), views=None):
    idx = [page.add_made(name, p) for p in pictures]
    page.inpainting_says(name, text, sources=idx or None, views=views)
    print(time.strftime("%H:%M"), text, flush=True)


def renders(models, labels, out, colours=True):
    """Front, side and back of each model in a row (Blender), as one picture."""
    env = {**os.environ, "CLAY_SIZE": "420", **({"CLAY_COLOURS": "1"} if colours else {})}
    subprocess.run([BLENDER, "-b", "--python", _paths.script("clay_views.py"), "--", out,
                    *models], env=env, capture_output=True)
    subprocess.run([PY, _paths.script("clay_views.py"), out, *labels], env=env,
                   capture_output=True)
    return Image.open(out).convert("RGB")


def wait_for_gpu():
    while subprocess.run(["pgrep", "-f", "inpaint[.]py|make_model[.]py"], capture_output=True).stdout.strip():
        time.sleep(30)


def base_3d(name):
    folder = os.path.join(page.ROOT, name)
    plan = page.state(name)
    made = plan["made"]
    pic = lambda k: os.path.join(PROJECT, plan["sources"][made[k]])
    out = os.path.join(folder, "base_3d")
    subprocess.run([PY, _paths.script("make_model.py"), "--pictures", pic(2), pic(5), pic(3), "--out", out,
                    "--no-mvadapter", "--rig"], check=True, capture_output=True)
    return os.path.join(out, "shape.glb")


def inject(name, current, obj, k, reference, seed):
    """One object into the current model by VoxHammer. Returns the new model's path and (voxels, new ones)."""
    import picture_tools as sp
    folder = os.path.join(page.ROOT, name, "objects", f"{k:02d}_{obj['name']}")
    os.makedirs(folder, exist_ok=True)
    before = views12.photograph(current, views=[(0, 0)])[0][0]
    before.save(os.path.join(folder, "before.png"))
    pts, _ = voxel_mask.section_mask(name, current, obj["sections"])
    reference = object_reference(name, pts, obj)
    reference.save(os.path.join(folder, "reference.png"))
    after = sp.edit(before, DRESS.format(thing=obj["thing"]) + picture_steps.NO_LIGHT, seed=seed, reference=reference)
    after = after.resize(before.size)
    after.save(os.path.join(folder, "after.png"))
    sp.stop()
    np.save(os.path.join(folder, "mask_points.npy"), pts)
    try:  # the mask for Blender, and on Sciebo (the user: "upload the masking")
        mask_file.mask_glb(current, pts, os.path.join(folder, "mask_blender.glb"))
        from cloud import Cloud
        cloud, where = Cloud(), f"{name}_masks"
        cloud.make_folder(where)
        cloud.upload(os.path.join(folder, "mask_blender.glb"), f"{k:02d}_{obj['name']}_mask_open_in_blender.glb", where)
        cloud.upload(os.path.join(folder, "reference.png"), f"{k:02d}_{obj['name']}_reference.png", where)
        cloud.upload(os.path.join(folder, "after.png"), f"{k:02d}_{obj['name']}_guide.png", where)
    except Exception as e:
        print("   (mask upload:", e, ")", flush=True)
    out = os.path.join(folder, f"model_seed{seed}.glb")
    cmd = [PY, _paths.script("inpaint.py"), current, os.path.join(folder, "after.png"),
           "--points", os.path.join(folder, "mask_points.npy"), "--grow", "0", "--method", "inversion",
           "--source", os.path.join(folder, "before.png"), "--soft", "2", "--seed", str(seed), "--out", out]
    if obj.get("keep"):
        cmd.append("--keep-structure")
    else:
        cmd += ["--free", str(obj.get("free", 3))]
    if obj.get("room"):
        cmd += ["--room", str(obj["room"])]
    log = os.path.join(folder, f"log_seed{seed}.txt")
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    text = open(log).read()
    m = re.search(r"([\d,]+) voxels, ([\d,]+) of them new or regenerated", text)
    counts = tuple(int(x.replace(",", "")) for x in m.groups()) if m else (0, 0)
    return (out if os.path.exists(out) else None), counts, len(pts), before, after


def main():
    name, spec_path = sys.argv[1], sys.argv[2]
    spec = json.load(open(spec_path))
    folder = os.path.join(page.ROOT, name)
    wait_for_gpu()
    if not os.path.isdir(folder):
        picture_steps.new(name, spec["pictures"])
    plan = page.state(name)
    if len(plan.get("made") or []) < 2:
        picture_steps.apose(name)
    if len(page.state(name).get("made") or []) < 4:
        picture_steps.base(name)
    if len(page.state(name).get("made") or []) < 6:
        picture_steps.sides(name)
    current = os.path.join(folder, "base_3d", "shape.glb")
    if not os.path.exists(os.path.join(folder, "base_3d", "rig.npz")):
        say(name, "Step 3: the base body in 3D (TRELLIS.2 from front, side and back) and its skeleton…")
        current = base_3d(name)
        part = os.path.join(folder, "parts", "01_base_body")  # into the page's 3D view right away (the user: "where is the model")
        os.makedirs(part, exist_ok=True)
        shutil.copy(os.path.join(folder, "base_3d", "rig_rigged.glb"), os.path.join(part, "model.glb"))
        raw = json.load(open(page.plan_path(name)))
        if not any(p["id"] == "01_base_body" for p in raw["parts"]):
            raw["parts"].insert(0, {"id": "01_base_body", "name": "Base body (rigged)", "kind": "base",
                                    "what": "the bare base body with its skeleton", "prompt": ""})
            page.save(page.plan_path(name), raw)
        from import_model import mark_ready  # the meeting point both paths share (2.0 writes it for an upload)
        mark_ready(os.path.join(folder, "base_3d"), "generated", True, "rigged by the rig head (1.9)",
                   skeleton="rig_rigged.glb")
        say(name, "Step 3 done: the base body in 3D with its skeleton.",
            [renders([current], ["base body"], os.path.join(folder, "base_check.jpg"), colours=False),
             Image.open(os.path.join(folder, "base_3d", "rig.jpg")).convert("RGB")])
    reference = Image.open(spec["pictures"][0]).convert("RGB")
    done = os.path.join(folder, "objects_done.json")
    progress = json.load(open(done)) if os.path.exists(done) else {}
    if progress:
        current = progress[sorted(progress)[-1]]
    for k, obj in enumerate(spec["objects"], 1):
        key = f"{k:02d}_{obj['name']}"
        if key in progress:
            continue
        say(name, f"Object {k} of {len(spec['objects'])}: {obj['thing']} (sections: {', '.join(obj['sections'])}; "
                  f"{'body structure kept' if obj.get('keep') else 'free zone ' + str(obj.get('free', 3))})…")
        best = None
        for seed in (1, 2):
            out, (voxels, new), masked, before, after = inject(name, current, obj, k, reference, seed)
            changed = new / max(masked, 1)
            print(f"   seed {seed}: {new} of {voxels} voxels new, mask {masked}, changed share {changed:.2f}", flush=True)
            if out and (best is None or changed > best[1]):
                best = (out, changed, before, after, seed)
            if out and changed > 0.5:  # the masked place really changed: no second try needed (0.4 let pass boots
                # that were one small shoe on one foot)
                break
        if best is None:
            say(name, f"Object {k} ({obj['name']}) failed twice; it is left out, the model stays as it was.")
            continue
        out, changed, before, after, seed = best
        sheet = renders([current, out], ["before", f"with the {obj['name']}"],
                        os.path.join(folder, "objects", key, "check.jpg"))
        say(name, f"Object {k} done ({obj['name']}, seed {seed}): before and after.", [before, after, sheet],
            views=["before", "the object put on (guide)", "3D before / after"])
        current = out
        progress[key] = current
        json.dump(progress, open(done, "w"), indent=1)
        part = os.path.join(folder, "parts", "02_character")
        os.makedirs(part, exist_ok=True)
        shutil.copy(current, os.path.join(part, "model.glb"))
        raw = json.load(open(page.plan_path(name)))
        if not any(p["id"] == "02_character" for p in raw["parts"]):
            raw["parts"].append({"id": "02_character", "name": "Character so far", "kind": "piece",
                                 "what": "the base body with every object put in so far", "prompt": ""})
            page.save(page.plan_path(name), raw)
    say(name, f"All {len(progress)} objects are in. The colours come last (light-free, from all sides).")


if __name__ == "__main__":
    main()
