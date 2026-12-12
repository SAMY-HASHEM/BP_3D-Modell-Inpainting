"""Node 2.1 edit request: the prompt place. Which part would you like to edit, what should it become, and (optional)
a picture of the part as it should look.

Both paths of the scenario arrive here with a ready model (base_3d/ready.json); every edit is one request, and the
next one starts from the model the last one made (the loop: another part? -> here again).

    python pipeline/2_inpainting/2.1_edit_request/scripts/edit_request.py <project> --part boots --change "short red sneakers" [--picture sneaker.png]

    from edit_request import new_request, current_model
    folder = new_request(project, "boots", "short red sneakers", picture="sneaker.png")

<project>/edits/NN_<part>/request.json:
    part      the part in words, as the AI finds it (English: SAM 3.1 reads English): "boots", "the hat"
    change    what it should become: "short red sneakers", "a straw hat with a red ribbon"
    picture   part_picture.png when one was given: the picture model copies the part's design from it
    model     the model this edit starts from (the last edit's result, or base_3d/shape.glb)
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import re
import time


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(path + ".new", path)


def edits(project):
    """The project's edits in order (folder names), with their request and result when there."""
    folder = os.path.join(project, "edits")
    if not os.path.isdir(folder):
        return []
    return sorted(d for d in os.listdir(folder) if re.match(r"\d\d_", d) and
                  os.path.isfile(os.path.join(folder, d, "request.json")))


def current_model(project):
    """The model the next edit starts from: the newest edit's result the user kept (the simple panel: the judges only
    advise, Dec 12) or, without their choice, the judges accepted; else the ready base model."""
    for name in reversed(edits(project)):
        result = os.path.join(project, "edits", name, "result.json")
        if os.path.isfile(result):
            done = read_json(result)
            if done.get("kept", done.get("accepted") and not done.get("await_user")) and os.path.isfile(done.get("model", "")):
                return done["model"]
    base = os.path.join(project, "base_3d", "shape.glb")
    if not os.path.isfile(base):
        raise ValueError("no model yet: make one first (1 model generation) or upload one (2.0 import)")
    return base


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:30] or "part"


def new_request(project, part, change, picture=None, kind=None):
    """A new edit's folder with request.json (and the part's picture, or its 3D model: a .glb is drawn into a picture
    by the worker before the AI looks, picture_of_part). kind: "change" (replace the part) or "add" (put the new thing
    on it), as the user said in the Studio's node 2; None: the prompt judge decides. Returns the folder."""
    part, change = (part or "").strip(), (change or "").strip()
    if not part:
        raise ValueError("say which part to edit")
    if not change:
        raise ValueError("say what the part should become")
    model = current_model(project)
    number = len(edits(project)) + 1
    folder = os.path.join(project, "edits", f"{number:02d}_{slug(part)}")
    os.makedirs(folder, exist_ok=True)
    request = {"part": part, "change": change, "picture": None, "model": model,
               "asked": time.strftime("%Y-%m-%d %H:%M:%S")}
    if kind in ("change", "add"):
        request["kind"] = kind
    if picture and os.path.splitext(picture)[1].lower() in (".glb", ".gltf", ".obj", ".ply", ".stl"):
        import shutil
        name = "part_model" + os.path.splitext(picture)[1].lower()
        shutil.copy(picture, os.path.join(folder, name))
        request["part_model"] = name
    elif picture:
        from PIL import Image
        image = Image.open(picture)
        image.load()
        (image.convert("RGBA") if image.mode in ("RGBA", "LA", "P") else image.convert("RGB")).save(
            os.path.join(folder, "part_picture.png"))
        request["picture"] = "part_picture.png"
    write_json(os.path.join(folder, "request.json"), request)
    return folder


def picture_of_part(folder, size=768):
    """The part given as a 3D model (part_model.glb): drawn from the front and the side, in its own colours, on
    #808080, into part_model_front.png and part_model_side.png, added to the reference pictures every step copies the
    design from (two sides: the side photo gets it right turned too). Needs the GPU (views12). Returns the first."""
    request = read_json(os.path.join(folder, "request.json"))
    if not request.get("part_model") or request.get("part_model_drawn"):
        return request.get("picture")
    from views12 import photograph
    pictures, _ = photograph(os.path.join(folder, request["part_model"]), [(0, 0), (90, 0)], size, colours=True)
    names = ["part_model_front.png", "part_model_side.png"]
    for picture, name in zip(pictures, names):
        picture.save(os.path.join(folder, name))
    request["pictures"] = (request.get("pictures") or ([request["picture"]] if request.get("picture") else [])) + names
    request["picture"] = request["pictures"][0]
    request["part_model_drawn"] = True
    write_json(os.path.join(folder, "request.json"), request)
    return request["picture"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("project", help="the project's folder")
    p.add_argument("--part", required=True)
    p.add_argument("--change", required=True)
    p.add_argument("--picture")
    a = p.parse_args()
    print(new_request(a.project, a.part, a.change, a.picture))


if __name__ == "__main__":
    main()
