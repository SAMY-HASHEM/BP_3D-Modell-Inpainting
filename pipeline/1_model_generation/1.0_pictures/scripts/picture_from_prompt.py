"""Make the picture for inpainting from a text prompt: picture the model, paint the prompt into the area.

TRELLIS.2 only understands pictures, and a picture always stands for the whole model. So to add or
change something, the model's picture has to show the change first. This script makes that picture:
    1. render the model from the given direction (the Blender view)
    2. find the area to change in that picture (the selection and the space boxes, projected)
    3. let Qwen-Image-2.1 (through ComfyUI) paint the prompt into that area, optionally after a
       reference picture of the thing to add
    4. keep the render outside the area, so only the area changes
The result is the picture inpaint.py then uses.

Usage (TRELLIS.2 environment; ComfyUI is started if it isn't running):
    source activate.sh
    python pipeline/1_model_generation/1.0_pictures/scripts/picture_from_prompt.py playground/outputs/tavern_1536_seed42.glb points.npy out.png \\
        --prompt "a stone statue of a dancing woman" --yaw 30 --pitch 15 [--reference statue.jpg]
    # or from a ready BEFORE picture and a picture of the area (the web page's edit by hand; see paint_into_picture):
    python pipeline/1_model_generation/1.0_pictures/scripts/picture_from_prompt.py before.png area.png out.png --prompt "a golden crown with pink gems"
"""
import os as _os
import sys as _sys
_d = _os.path.dirname(_os.path.realpath(__file__))  # it lives in pipeline/1_model_generation/1.0_pictures/scripts, linked from scripts/
while _d != _os.path.dirname(_d) and not _os.path.exists(_os.path.join(_d, "activate.sh")):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _os.path.join(_d, "scripts", "inpainting"))
import _paths  # noqa: F401,E402  (the scripts of the other folders)
import argparse
import io
import json
import os
import sys
import subprocess
import time
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
from PIL import Image


# This project's own ComfyUI. Not ComfyUI's usual 8188: on the uni server other people run theirs on 8188 and 8189, and
# a job sent there failed with "400 Bad Request" (their ComfyUI had no Qwen-Image-Edit, Nov 18). See ours() too.
COMFYUI = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8198")
COMFYUI_DIR = os.environ.get("COMFYUI_DIR", os.path.expanduser("~/ai-models/tools/ComfyUI"))
MODEL_PATHS = os.path.join(os.path.dirname(os.path.realpath(__file__)), "comfyui_paths.yaml")  # ../model/comfyui
SIZE = 1024
BACKGROUND = 0.75  # light grey, like a product shot
FRAME = (255, 0, 0)

PROMPT = ("In image 1, add {prompt} inside the red rectangle{reference}. Remove the red rectangle. "
          "Keep everything else in image 1 exactly as it is: same object, same camera angle, same lighting, "
          "same plain grey background. The new part fits the scale, material and style of the object.")


# ---------------------------------------------------------------- picture and area

def view_from_direction(direction):
    """Yaw and pitch (degrees) of a camera looking at the model from `direction` (glTF axes,
    pointing from the model towards the camera), in render_views' convention."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    return float(np.degrees(np.arctan2(-d[0], d[2]))), float(np.degrees(np.arcsin(np.clip(d[1], -1, 1))))


def area_mask(points, cam, size, grow=0.02):
    """Picture pixels covered by the points (model coordinates), closed and grown a little."""
    from project_texture import to_camera, to_pixels  # only here: the ComfyUI part below is used without them
    p = torch.tensor(np.asarray(points), dtype=torch.float32, device=cam["center"].device)
    u, v, depth = to_pixels(to_camera(p, cam), cam, size, size)
    mask = np.zeros((size, size), np.uint8)
    keep = (depth > 0).cpu().numpy()
    u, v = u.cpu().numpy()[keep].astype(int), v.cpu().numpy()[keep].astype(int)
    inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    mask[v[inside], u[inside]] = 1
    k = max(3, int(grow * size)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return cv2.dilate(mask, np.ones((k, k), np.uint8)) > 0


# ---------------------------------------------------------------- ComfyUI

def comfy(path, data=None, raw=None, headers=None, timeout=30):
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    request = urllib.request.Request(COMFYUI + path, data=body, headers=headers or {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content = response.read()
    return json.loads(content) if content[:1] in (b"{", b"[") else content


def model_paths(folder):
    """comfyui_paths.yaml with its base_path made absolute: ComfyUI reads a relative one from its own folder, not from
    the file's, and then finds none of this project's models (on the uni server, Nov 18: other models were listed)."""
    import yaml
    paths = yaml.safe_load(open(MODEL_PATHS))
    here = os.path.dirname(os.path.abspath(MODEL_PATHS))
    for entry in paths.values():
        entry["base_path"] = os.path.normpath(os.path.join(here, entry["base_path"]))
    out = os.path.join(folder, "comfyui_paths.yaml")
    yaml.safe_dump(paths, open(out, "w"))
    return out


def ours():
    """Does the ComfyUI at COMFYUI have this project's picture AI? None: nothing answers there."""
    try:
        comfy("/system_stats", timeout=3)
    except OSError:
        return None
    try:
        return UNET in comfy("/models/diffusion_models", timeout=10)
    except (OSError, ValueError, TypeError):
        return False


def comfy_flags():
    """The machine's ComfyUI flags (configs/hardware/*.json, "comfyui"; COMFYUI_FLAGS overrides, e.g.
    "--reserve-vram 21" plays a 24 GB card on the server's A40)."""
    if os.environ.get("COMFYUI_FLAGS") is not None:
        return os.environ["COMFYUI_FLAGS"].split()
    try:
        sys.path.insert(0, os.path.join(_d, "scripts"))
        from hardware import setting
        return list(setting("comfyui", "flags", []))
    except Exception:
        return []


def start_comfyui(report=print):
    """Starts ComfyUI if it isn't running; returns the process if this function started it. A ComfyUI that answers
    at COMFYUI but is not this project's (someone else's, without Qwen-Image-2.1) is never used."""
    found = ours()
    if found:
        return None
    if found is False:
        raise RuntimeError(f"{COMFYUI} is another ComfyUI (no {UNET}): set COMFYUI_URL to a free port, e.g. http://127.0.0.1:8198")
    report("Starting ComfyUI...")
    # its input, output and temp pictures go to the system's temporary folder: they are handed back to us right away,
    # and on the uni server /home was full, so ComfyUI could not save the picture it had made (Nov 19)
    import tempfile
    scratch = os.path.join(tempfile.gettempdir(), f"comfyui-{os.getuid()}")
    folders = []
    for kind in ("input", "output", "temp"):
        os.makedirs(os.path.join(scratch, kind), exist_ok=True)
        folders += [f"--{kind}-directory", os.path.join(scratch, kind)]
    log = open(os.path.join(scratch, "comfyui.log"), "w")
    process = subprocess.Popen([os.path.join(COMFYUI_DIR, ".venv", "bin", "python"), "main.py", "--listen", "127.0.0.1",
                                "--port", COMFYUI.rsplit(":", 1)[1], "--extra-model-paths-config", model_paths(scratch), *folders,
                                *comfy_flags()],
                               cwd=COMFYUI_DIR, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        time.sleep(2)
        if ours():
            return process
        if process.poll() is not None:
            raise RuntimeError(f"ComfyUI didn't start, see {log.name}")
    raise RuntimeError("ComfyUI didn't answer within 4 minutes")


def upload(image, name):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + buffer.getvalue() + \
           (f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n").encode()
    return comfy("/upload/image", raw=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})["name"]


# The picture model: Qwen-Image-2.1 (Comfy-Org's int8 files, the chain of Comfy's own "Image Edit" templates) with its
# turbo LoRA on the turbo's 8-step schedule: as good as its 25 steps and as fast as Qwen-Image-2.1 was (about 90 s
# a picture; on the same 4 jobs it kept the A-pose and drew no floor shadow, Nov 29). PICTURE_MODEL=2.1: 25 steps.
PICTURE_MODEL = os.environ.get("PICTURE_MODEL", "2.1-lora")
UNET = "qwen_image_2.1_int8_convrot.safetensors"  # also how ours() tells this project's ComfyUI from someone else's
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"


def qwen21_edit_workflow(image_name, prompt, seed, reference_name=None, resolution=1024, lora=True):
    """The Qwen-Image-2.1 edit chain in ComfyUI's API format: the picture (and a reference) seen by its Qwen4
    text encoder and spliced in as latents; the result on the picture's own size (the empty latent the encoder gives).
    lora: the turbo LoRA on the turbo's 8-step schedule (not the turbo model file: it asks for an int8 attention kernel
    built for CUDA 13, which the uni server's driver (12.9) can't run, Nov 29); else the full 25 steps."""
    unet = UNET
    w = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "cache": {"class_type": "QwenImage21Cache", "inputs": {"model": ["unet", 0], "device": "auto", "dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "qwen_image"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "image": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "encode": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["clip", 0], "prompt": prompt, "negative_prompt": "",
                                                                     "vae": ["vae", 0], "resolution": resolution,
                                                                     "images.image_1": ["image", 0]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "inpaint3d/edit"}},
    }
    names = reference_name if isinstance(reference_name, (list, tuple)) else [reference_name] if reference_name else []
    for i, ref in enumerate(names[:15]):  # pictures 2.. (the encoder takes up to 16)
        key = "reference" if i == 0 else f"reference{i + 1}"
        w[key] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        w["encode"]["inputs"][f"images.image_{i + 2}"] = [key, 0]
    if lora:
        w["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "strength_model": 1.0,
                                                                   "lora_name": "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"}}
        w["cache"]["inputs"]["model"] = ["lora", 0]
    if lora:
        w.update({
            "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
            "guider": {"class_type": "CFGGuider", "inputs": {"model": ["cache", 0], "positive": ["encode", 0], "negative": ["encode", 1], "cfg": 1.0}},
            "select": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
            "sigmas": {"class_type": "ManualSigmas", "inputs": {"sigmas": TURBO_SIGMAS}},
            "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["select", 0],
                                                                       "sigmas": ["sigmas", 0], "latent_image": ["encode", 2]}},
        })
    else:
        w["sample"] = {"class_type": "KSampler", "inputs": {"model": ["cache", 0], "seed": seed, "steps": 25, "cfg": 1.0, "sampler_name": "euler",
                                                          "scheduler": "simple", "positive": ["encode", 0], "negative": ["encode", 1],
                                                          "latent_image": ["encode", 2], "denoise": 1.0}}
    return w


def edit_workflow(image_name, prompt, seed, reference_name=None):
    """The picture model's chain, as PICTURE_MODEL says."""
    return qwen21_edit_workflow(image_name, prompt, seed, reference_name, lora=PICTURE_MODEL != "2.1")


def wait_for_picture(prompt_id):
    """Waits until ComfyUI has run the job and returns the picture it saved."""
    while True:
        time.sleep(2)
        history = comfy(f"/history/{prompt_id}")
        if prompt_id in history:
            entry = history[prompt_id]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(f"ComfyUI failed: {entry['status'].get('messages', '')}"[:500])
            files = [i for out in entry["outputs"].values() for i in out.get("images", [])]
            if files:
                break
    f = files[0]
    query = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f["subfolder"], "type": f["type"]})
    return Image.open(io.BytesIO(comfy(f"/view?{query}", timeout=60))).convert("RGB")


def comfy_edit(image, prompt, seed, reference=None, report=print, template=PROMPT):
    """Runs the Qwen edit in ComfyUI and frees ComfyUI's GPU memory afterwards (TRELLIS.2 needs it).
    template: the sentence around the prompt (PROMPT wants a red rectangle in the picture; make_edit.py has one without)."""
    started = start_comfyui(report)
    try:
        report("Painting the prompt into the picture (Qwen-Image-2.1, first time ~1 min to load)...")
        name = upload(image, "inpaint3d_view.png")
        refs = reference if isinstance(reference, (list, tuple)) else [reference] if reference is not None else []
        ref = [upload(r.convert("RGB"), f"inpaint3d_reference{i + 1}.png") for i, r in enumerate(refs)] or None
        text = template.format(prompt=prompt, reference=", exactly like the one shown in image 2" if ref else "")
        job = comfy("/prompt", {"prompt": edit_workflow(name, text, seed, ref), "client_id": "inpaint3d"})
        if job.get("node_errors"):
            raise RuntimeError(f"ComfyUI: {job['node_errors']}")
        return wait_for_picture(job["prompt_id"])
    finally:
        if started is not None:
            started.terminate()  # we started it: stop it, so all of its GPU memory is free again
            started.wait(timeout=60)
        else:
            try:
                comfy("/free", {"unload_models": True, "free_memory": True})
            except OSError:
                pass


# ---------------------------------------------------------------- all together

def make_picture(model_path, points, out, prompt, yaw, pitch, seed=1, reference_path=None, report=print):
    """Writes the edited picture to `out`, a before/after preview, the render before the edit
    (<out>_before.png) and the 2D mask of the edit (<out>_mask.png) next to it; returns `out`."""
    from render_views import load, render_view  # only here: paint_into_picture and views_from_picture.py use the ComfyUI part alone
    report("Picturing the model from the Blender view...")
    ctx = dr.RasterizeCudaContext()
    meshes = load(model_path)
    picture, _, cam = render_view(ctx, meshes, yaw, pitch, SIZE, background=BACKGROUND)
    mask = area_mask(points, cam, SIZE)
    if not mask.any():
        raise ValueError("the selected area isn't visible from this view")
    del ctx
    torch.cuda.empty_cache()

    ys, xs = np.nonzero(mask)
    pad = int(0.02 * SIZE)
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(SIZE - 1, xs.max() + pad), min(SIZE - 1, ys.max() + pad)
    marked = picture.copy()
    cv2.rectangle(marked, (int(x0), int(y0)), (int(x1), int(y1)), FRAME, max(3, SIZE // 200))
    reference = Image.open(reference_path) if reference_path else None
    edited = np.asarray(comfy_edit(Image.fromarray(marked), prompt, seed, reference, report).resize((SIZE, SIZE), Image.LANCZOS))

    # only the framed area changes: the rest stays the exact render (soft edge)
    region = np.zeros((SIZE, SIZE), np.float32)
    grow = max(4, SIZE // 100)
    region[max(0, y0 - grow):y1 + grow + 1, max(0, x0 - grow):x1 + grow + 1] = 1
    region = cv2.GaussianBlur(region, (0, 0), grow)[..., None]
    result = (edited * region + picture * (1 - region)).astype(np.uint8)
    Image.fromarray(result).save(out)
    base = os.path.splitext(out)[0]  # for the inversion method: the original's render and the 2D mask
    Image.fromarray(picture).save(base + "_before.png")
    Image.fromarray(((region[..., 0] > 0.5) * 255).astype(np.uint8)).save(base + "_mask.png")
    preview = np.concatenate([marked, result], 1)
    Image.fromarray(preview).resize((SIZE, SIZE // 2)).save(os.path.splitext(out)[0] + "_preview.jpg")
    report("Picture ready")
    return out


def paint_into_picture(before_path, area_path, out, prompt, seed=1, reference_path=None, report=print):
    """The AFTER picture of an edit from a ready BEFORE picture (make_edit.py's: the model from one side, on grey) and
    a picture of the area (white or painted = may change): the prompt is painted into that area, outside it the
    picture stays the exact BEFORE. For the web page's edit by hand (flow_page.py); make_edit.py --after takes it."""
    before = np.asarray(Image.open(before_path).convert("RGB"))
    size = before.shape[0]
    painted = Image.open(area_path)
    painted = painted.getchannel("A") if painted.mode == "RGBA" else painted.convert("L")  # the page's layers are see-through
    area = np.asarray(painted.resize((size, size), Image.NEAREST)) > 127
    if not area.any():
        raise SystemExit("nothing is painted: paint the area where the change should be first")
    ys, xs = np.nonzero(area)
    pad = int(0.02 * size)
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(size - 1, xs.max() + pad), min(size - 1, ys.max() + pad)
    marked = before.copy()
    cv2.rectangle(marked, (int(x0), int(y0)), (int(x1), int(y1)), FRAME, max(3, size // 200))
    reference = Image.open(reference_path) if reference_path else None
    edited = np.asarray(comfy_edit(Image.fromarray(marked), prompt, seed, reference, report).resize((size, size), Image.LANCZOS))
    grow = max(4, size // 100)  # only the painted area changes (soft edge)
    region = cv2.dilate(area.astype(np.float32), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    region = cv2.GaussianBlur(region, (0, 0), grow / 2)[..., None]
    Image.fromarray((edited * region + before * (1 - region)).astype(np.uint8)).save(out)
    return out


def main():
    parser = argparse.ArgumentParser(description="Paint a prompt into a picture of the model, for inpainting")
    parser.add_argument("model", help="the model (.glb), or a ready BEFORE picture of it (.png)")
    parser.add_argument("points", help=".npy with points of the area (model coordinates, N x 3); with a BEFORE picture: "
                                       "a picture of the area (white or painted = may change)")
    parser.add_argument("out", help="picture to write (.png)")
    parser.add_argument("--prompt", required=True, help="what the area should show, e.g. 'a stone statue'")
    parser.add_argument("--yaw", type=float, default=30)
    parser.add_argument("--pitch", type=float, default=15)
    parser.add_argument("--reference", help="optional picture of the thing to add")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.model.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):  # a BEFORE picture and a picture of the area
        paint_into_picture(args.model, args.points, args.out, args.prompt, args.seed, args.reference,
                           report=lambda text: print(text, flush=True))
        print(f"Result: {args.out}", flush=True)
        return
    make_picture(args.model, np.load(args.points), args.out, args.prompt, args.yaw, args.pitch, args.seed, args.reference)


if __name__ == "__main__":
    main()
