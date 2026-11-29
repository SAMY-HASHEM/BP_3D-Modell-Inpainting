"""Finds a part (e.g. "helmet") in pictures of a model and writes one black-and-white mask per picture.

Used by the Blender add-on's "Find part" button: Blender takes pictures of the space box from several
sides, this script finds the part in each picture, and Blender turns the masks into a 3D selection (each
face is voted on by the pictures that see it). Runs in the project's environment, on the
GPU, with SAM 3.1 in this project's ComfyUI (model/sam31/, found through comfyui_paths.yaml).

    python pipeline/3_masking/3.4b_manual_correction/scripts/find_part.py <folder>          # a folder with views.json and the pictures it names

views.json:  {"word": "helmet", "views": [{"picture": "view_00.png", "clicks": [[x, y], ...]}, ...]}
             or per view "boxes": [[x0, y0, x1, y1], ...] in pixels: SAM cuts what is in them, no word needed
             (clicks are the pixels where the user's clicks are seen in that picture; all of them are
             spots on the same part, e.g. the foot and the arm of one leg)
Writes:      <folder>/masks.npz   one yes/no picture per view, named like its picture ("view_00"); a
                                  picture where nothing was found has none (it doesn't vote)
             <folder>/overview.jpg  all pictures with what was found in red

How the part is found in one picture: SAM 3.1 reads the word and cuts out every object that matches it (up to
SAM3_MOST: two boots, two hands), in one step. Clicks are points on the part; given boxes are cut out one by one.
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

PROJECT_DIR = _paths.PROJECT
def pick_device(cpu_only):
    if not cpu_only and torch.cuda.is_available():
        try:
            torch.ones(1, device="cuda").add_(1)  # a GPU this PyTorch doesn't support fails here
            return "cuda"
        except Exception as e:
            print(f"GPU not usable ({str(e).splitlines()[0]}), using the CPU", flush=True)
    return "cpu"



SAM3_CHECKPOINT = "sam3.1_multiplex_fp16.safetensors"  # model/sam31/checkpoints/ (comfyui_paths.yaml finds it)
SAM3_MOST = 4        # objects one name may find at most (two boots, two gloves; a pair split later by centre_point)
SAM3_THRESHOLD = 0.5


class Sam3Finder:
    """SAM 3.1 in this project's ComfyUI: one model finds a part by its name and cuts it out (Grounding DINO + SAM 2.1
    did it in two steps until Nov 29; on the night's "right hand" they took the whole body). find() gives a yes/no
    picture and a note, or None where the part is not seen."""

    def __init__(self, device=None):
        from picture_from_prompt import start_comfyui
        self.started = start_comfyui(lambda *a: None)

    def __del__(self):
        try:
            if self.started is not None and self.started.poll() is None:
                self.started.terminate()
        except Exception:  # noqa: BLE001
            pass

    def _run(self, picture, word=None, clicks=None):
        from picture_from_prompt import comfy, upload
        import io
        import urllib.parse
        from PIL import Image
        name = upload(picture.convert("RGB"), "find_part.png")
        text = " ".join(str(word or "object").replace(",", " ").split())  # a comma would split it into two prompts
        w = {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM3_CHECKPOINT}},
            "text": {"class_type": "CLIPTextEncode", "inputs": {"text": f"{text}:{SAM3_MOST}", "clip": ["ckpt", 1]}},
            "image": {"class_type": "LoadImage", "inputs": {"image": name}},
            "detect": {"class_type": "SAM3_Detect", "inputs": {"model": ["ckpt", 0], "image": ["image", 0], "conditioning": ["text", 0],
                                                               "threshold": SAM3_THRESHOLD, "refine_iterations": 2, "individual_masks": False}},
            "picture": {"class_type": "MaskToImage", "inputs": {"mask": ["detect", 0]}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["picture", 0], "filename_prefix": "find_part/mask"}},
        }
        if clicks:
            w["detect"]["inputs"]["positive_coords"] = json.dumps([{"x": int(x), "y": int(y)} for x, y in clicks])
        job = comfy("/prompt", {"prompt": w, "client_id": "find_part"})
        if job.get("node_errors"):
            raise RuntimeError(f"ComfyUI: {job['node_errors']}")
        import time
        while True:
            time.sleep(0.5)
            history = comfy(f"/history/{job['prompt_id']}")
            if job["prompt_id"] in history:
                entry = history[job["prompt_id"]]
                if entry.get("status", {}).get("status_str") == "error":
                    raise RuntimeError(f"SAM 3.1 failed: {entry['status'].get('messages', '')}"[:400])
                files = [i for out in entry["outputs"].values() for i in out.get("images", [])]
                if files:
                    break
        f = files[0]
        query = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f["subfolder"], "type": f["type"]})
        mask = np.asarray(Image.open(io.BytesIO(comfy(f"/view?{query}", timeout=60))).convert("L")) > 127
        return mask if mask.shape == picture.size[::-1] else np.asarray(Image.fromarray(mask).resize(picture.size)) > 0

    def _sure(self, picture, word=None, clicks=None):
        """_run, and once more after starting ComfyUI again when it was not reachable (another job had stopped it: two
        edits at once lost their part search, Nov 29)."""
        try:
            return self._run(picture, word, clicks)
        except OSError:
            from picture_from_prompt import start_comfyui
            started = start_comfyui(lambda *a: None)
            if started is not None:
                self.started = started
            return self._run(picture, word, clicks)

    def find(self, picture, word, clicks):
        mask = self._sure(picture, word, clicks)
        if not mask.any():
            return None, "not found (this picture doesn't vote)"
        return mask, f"SAM 3.1: {mask.mean():.1%} of the picture" + (f", {len(clicks)} click(s)" if clicks else "")

    def cut_out(self, picture, boxes=None, clicks=None):
        """What is under the clicks, or in each box (the box cut out with a margin, SAM 3.1 cuts what is in its
        middle, the mask goes back to its place): one yes/no picture."""
        if clicks:
            return self._sure(picture, None, clicks)
        mask = np.zeros(picture.size[::-1], bool)
        for x0, y0, x1, y1 in boxes or []:
            mx, my = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
            a = (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(picture.width, int(x1 + mx)), min(picture.height, int(y1 + my)))
            crop = picture.crop(a)
            part = self._sure(crop, None, [((x0 + x1) / 2 - a[0], (y0 + y1) / 2 - a[1])])
            mask[a[1]:a[3], a[0]:a[2]] |= part
        return mask


def finder(device=None):
    """The part finder (SAM 3.1)."""
    return Sam3Finder(device)


def load_picture(path):
    """A picture as RGB; a transparent background (as Blender renders it) becomes grey."""
    picture = Image.open(path)
    if picture.mode == "RGBA":
        picture = Image.alpha_composite(Image.new("RGBA", picture.size, (128, 128, 128, 255)), picture)
    return picture.convert("RGB")


def overview(pictures, masks, path, size=320):
    """All pictures side by side, with what was found in red."""
    if not pictures:
        return
    tiles = []
    for picture, mask in zip(pictures, masks):
        rgb = np.asarray(picture.convert("RGB"), np.float32)
        rgb[mask] = rgb[mask] * 0.45 + np.array([255, 40, 40]) * 0.55
        tiles.append(Image.fromarray(rgb.astype(np.uint8)).resize((size, size)))
    columns = min(4, len(tiles))
    sheet = Image.new("RGB", (columns * size, -(-len(tiles) // columns) * size), (40, 40, 40))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns) * size, (i // columns) * size))
    sheet.save(path, quality=90)


def main():
    parser = argparse.ArgumentParser(description="Find a part (e.g. 'helmet') in pictures of a model")
    parser.add_argument("folder", nargs="?", help="folder with views.json and the pictures")
    args = parser.parse_args()
    if not args.folder:
        parser.error("give the folder with views.json")

    start = time.time()
    print("Loading SAM 3.1 (in this project's ComfyUI)...", flush=True)
    part_finder = finder()

    with open(os.path.join(args.folder, "views.json")) as f:
        job = json.load(f)
    word = job.get("word", "").strip().lower()
    pictures, masks, found = [], [], {}
    for i, view in enumerate(job["views"]):
        picture = load_picture(os.path.join(args.folder, view["picture"]))
        if view.get("boxes"):  # boxes given (e.g. by Qwen3-VL, which places things better than the word alone)
            mask, note = part_finder.cut_out(picture, boxes=view["boxes"]), f"{len(view['boxes'])} given box(es)"
        else:
            mask, note = part_finder.find(picture, word, view.get("clicks") or [])
        pictures.append(picture)
        masks.append(mask if mask is not None else np.zeros(picture.size[::-1], bool))
        if mask is not None:
            found[os.path.splitext(view["picture"])[0]] = mask
            note += f", {mask.mean():.0%} of the picture"
        print(f"picture {i + 1}/{len(job['views'])}: {note}", flush=True)
    np.savez_compressed(os.path.join(args.folder, "masks.npz"), **found)
    overview(pictures, masks, os.path.join(args.folder, "overview.jpg"))
    print(f"Done in {time.time() - start:.0f} s: {os.path.join(args.folder, 'masks.npz')}", flush=True)


if __name__ == "__main__":
    main()
