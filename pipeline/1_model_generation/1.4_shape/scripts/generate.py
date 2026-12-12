"""Generate a 3D model (.glb) from one picture with TRELLIS.2.

Usage:
    source activate.sh
    python pipeline/1_model_generation/1.4_shape/scripts/generate.py playground/pictures/my_picture.png
    python pipeline/1_model_generation/1.4_shape/scripts/generate.py playground/pictures/my_picture.png --resolution 1536 --seed 7
    python pipeline/1_model_generation/1.4_shape/scripts/generate.py playground/pictures/parts/*.png        # several pictures, TRELLIS.2 loaded once
    python pipeline/1_model_generation/1.4_shape/scripts/generate.py playground/pictures/my_picture.png --texture-guidance 3   # colours follow the picture more

The results go to playground/outputs/: the picture after background removal (*_input.png) and the model (*.glb).
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import os
import sys
import time

PROJECT_DIR = _paths.PROJECT

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # saves GPU memory
# The conda environment sets these on activation. They are repeated here for runs that skip the
# activation (e.g. PyCharm's Run button), so the model weights are never downloaded a second time.
os.environ.setdefault("HF_HUB_CACHE", os.path.join(PROJECT_DIR, "pipeline", "0_common", "model", "hf_cache"))
os.environ.setdefault("HF_MODULES_CACHE", os.path.join(PROJECT_DIR, "pipeline", "0_common", "model", "hf_cache", "modules"))

import numpy as np
import torch
from PIL import Image
import o_voxel
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.representations.mesh import base as mesh_base

from fix_normals import fix_face_directions

# 2048: the fine stage on a grid of 128 voxels per side, as UltraShape's refinement (arXiv 2512.21185), with TRELLIS.2's
# own models: its cascade already refines on fixed voxels, here on a finer grid than it was made for
PIPELINE_TYPES = {"512": "512", "1024": "1024_cascade", "1536": "1536_cascade", "2048": "1536_cascade"}
DEFAULT_STEPS = 12  # TRELLIS.2's default number of sampling steps per stage
OUTPUT_DIR = os.path.join(PROJECT_DIR, "playground", "outputs")

# CuMesh asks the GPU for memory directly and can't use the memory PyTorch keeps cached.
# Without freeing the cache first, hole filling runs out of memory at 1536 on a 24 GB GPU.
_original_fill_holes = mesh_base.Mesh.fill_holes


def _fill_holes_after_freeing_cache(self, *args, **kwargs):
    torch.cuda.empty_cache()
    return _original_fill_holes(self, *args, **kwargs)


mesh_base.Mesh.fill_holes = _fill_holes_after_freeing_cache


def load_pipeline():
    print("Loading TRELLIS.2 (takes a few minutes the first time)...")
    start = time.time()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.cuda()
    print(f"    loaded in {time.time() - start:.0f} s")
    return pipeline


MIN_SIDE = 1024  # every picture TRELLIS.2 gets: the object at least this big on its longest side (the user's rule)
UPSCALER = os.path.join(PROJECT_DIR, "pipeline", "1_model_generation", "1.0_pictures", "model", "RealESRGAN_x4plus.pth")  # picture generation's
_upscaler = {}


def upscale_small(image, min_side=MIN_SIDE):
    """A picture whose longest side is below min_side, made bigger with an AI upscaler (Real-ESRGAN x4, through
    spandrel), so that TRELLIS.2 always gets at least min_side pixels of the object. Small cut-outs (a figure of a
    turnaround sheet, a zoomed-in region) otherwise reach TRELLIS.2 with far fewer pixels than it can use."""
    if max(image.size) >= min_side:
        return image
    alpha = image.getchannel("A") if image.mode == "RGBA" else None
    try:
        if "model" not in _upscaler:
            import spandrel
            if not os.path.isfile(UPSCALER):  # once: the weights (64 MB, BSD licence) from the Real-ESRGAN release
                import urllib.request
                os.makedirs(os.path.dirname(UPSCALER), exist_ok=True)
                urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
                                           "RealESRGAN_x4plus.pth", UPSCALER + ".part")
                os.replace(UPSCALER + ".part", UPSCALER)
            _upscaler["model"] = spandrel.ModelLoader().load_from_file(UPSCALER).cuda().eval()
        model = _upscaler["model"]
        x = torch.from_numpy(np.asarray(image.convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None].cuda()
        with torch.no_grad():
            y = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        big = Image.fromarray((y * 255).astype(np.uint8))
        how = "Real-ESRGAN x4"
    except Exception as e:  # no upscaler: at least bigger (blurry)
        big, how = image.convert("RGB"), f"Lanczos ({type(e).__name__}: {e})"[:120]
    scale = min_side / max(image.size) * 1.25  # a little above the minimum
    size = (round(image.width * scale), round(image.height * scale))
    big = big.resize(size, Image.LANCZOS)
    if alpha is not None:
        big.putalpha(alpha.resize(size, Image.LANCZOS))
    print(f"    picture {image.width} x {image.height} -> {size[0]} x {size[1]} ({how}): at least {min_side} px", flush=True)
    return big


def crop_to_object(pipeline, image):
    """Crops a big picture to its object (with a small margin) before TRELLIS.2 shrinks it.

    TRELLIS.2's preprocess_image first shrinks the whole picture to 1024 px and only then cuts out
    the object, so an object filling 70 % of a 5760 px photo ends up with 710 px, and DINOv3 then
    stretches that back to 1024. Cropping first keeps the full 1024 px for the object itself.
    """
    if max(image.size) <= 1024:
        return upscale_small(image)  # small: made bigger, never smaller than MIN_SIDE
    if image.mode == "RGBA" and np.asarray(image)[..., 3].min() < 255:
        alpha = np.asarray(image)[..., 3]  # cut-outs already say where the object is
        scale = 1.0
    else:
        scale = 1024 / max(image.size)
        small = image.convert("RGB").resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
        if pipeline.low_vram:
            pipeline.rembg_model.to(pipeline.device)
        alpha = np.asarray(pipeline.rembg_model(small))[..., 3]
        if pipeline.low_vram:
            pipeline.rembg_model.cpu()
    ys, xs = np.nonzero(alpha > 0.8 * 255)
    if len(xs) == 0:
        return upscale_small(image)
    x0, x1, y0, y1 = xs.min() / scale, (xs.max() + 1) / scale, ys.min() / scale, (ys.max() + 1) / scale
    margin = 0.02 * max(x1 - x0, y1 - y0)
    box = (max(0, int(x0 - margin)), max(0, int(y0 - margin)),
           min(image.width, int(x1 + margin)), min(image.height, int(y1 + margin)))
    return upscale_small(image.crop(box))


INPUTS = {}  # "folder": where the pictures as TRELLIS.2 saw them are saved (set by --out: next to the model)


def inputs_folder(out=None):
    """The folder for what TRELLIS.2 saw of every picture: inputs/ next to the model `out`, else playground/outputs/inputs."""
    if out:
        INPUTS["folder"] = os.path.join(os.path.dirname(os.path.abspath(out)), "inputs")
    folder = INPUTS.get("folder") or os.path.join(OUTPUT_DIR, "inputs")
    os.makedirs(folder, exist_ok=True)
    return folder


def prepare_image(pipeline, image_path, name):
    """Removes the background and saves what TRELLIS.2 will see as <name>_input.png."""
    image = pipeline.preprocess_image(crop_to_object(pipeline, Image.open(image_path)))
    image.save(os.path.join(inputs_folder(), f"{name}_input.png"))
    return image


def generate(pipeline, image, resolution, seed, steps=DEFAULT_STEPS, guidance=None, texture_guidance=None,
             max_tokens=None, latent=None):
    """Returns the generated mesh and the generation time in seconds. latent: a list that gets the shape latent
    (coords on the 64^3 grid, feats) appended, for the rig head (only at 1024: its grid; at 1536 it is 96^3)."""
    torch.cuda.empty_cache()
    start = time.time()
    # The same number of steps for all stages: structure, shape and texture.
    # Guidance = how strictly a stage follows the picture. TRELLIS.2's defaults: 7.5 for structure
    # and shape, 1.0 (= off) for the texture. None keeps the default.
    shape_params = {"steps": steps}
    if guidance is not None:
        shape_params["guidance_strength"] = guidance
    texture_params = {"steps": steps}
    if texture_guidance is not None:
        texture_params["guidance_strength"] = texture_guidance
    # At 1024/1536, TRELLIS.2 lowers the resolution in steps of 128 until the fine stage has fewer
    # pieces (tokens) than this; fewer tokens = less GPU memory when the model is decoded.
    extra = {"max_num_tokens": max_tokens} if max_tokens else {}
    cascade = pipeline.sample_shape_slat_cascade
    if resolution == "2048":
        def finer(lr_cond, cond, flow_lr, flow, lr_resolution, _, coords, *rest):
            return cascade(lr_cond, cond, flow_lr, flow, lr_resolution, 2048, coords, *rest)
        pipeline.sample_shape_slat_cascade = finer
    result = pipeline.run(
        image, seed=seed, preprocess_image=False, pipeline_type=PIPELINE_TYPES[resolution],
        sparse_structure_sampler_params=shape_params,
        shape_slat_sampler_params=shape_params,
        tex_slat_sampler_params=texture_params, return_latent=latent is not None, **extra,
    )
    if latent is not None:
        result, (shape_slat, _, grid) = result
        if shape_slat.coords[:, 1:].max() < 64:  # the rig head's grid
            latent.append((shape_slat.coords[:, 1:].cpu().numpy(), shape_slat.feats.float().cpu().numpy()))
    mesh = result[0]
    pipeline.sample_shape_slat_cascade = cascade
    return mesh, time.time() - start


def save_glb(mesh, resolution, glb_path, remesh=None, faces=1_000_000):
    # Remeshing rebuilds the mesh from the full voxel grid. At 1536 that gives ~51M faces,
    # which runs out of memory, so there we simplify the generated mesh directly instead.
    if remesh is None:
        remesh = resolution not in ("1536", "2048")
    mesh.simplify(16777216 if remesh else max(4_000_000, faces))
    torch.cuda.empty_cache()
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=faces, texture_size=4096, remesh=remesh, remesh_band=1, remesh_project=0,
        verbose=True,  # print each step and show progress bars (UV unwrapping can take minutes)
    )
    if not remesh:
        # TRELLIS.2's own mesh has patches facing inward, which Blender shades as dark blotches
        print(f"Turning the faces outward... (flipped {fix_face_directions(glb):.0%})")
    glb.export(glb_path, extension_webp=True)


def picture_name(image_path):
    return os.path.splitext(os.path.basename(image_path))[0]


def main():
    parser = argparse.ArgumentParser(description="Picture(s) -> 3D model(s) with TRELLIS.2")
    parser.add_argument("images", nargs="+", help="path to the input picture (several: one model each)")
    parser.add_argument("--resolution", choices=PIPELINE_TYPES.keys(), default="1024")
    parser.add_argument("--seed", type=int, default=42, help="same seed + same picture = same result")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="sampling steps per stage (more = slower)")
    parser.add_argument("--guidance", type=float,
                        help="how strictly the shape follows the picture (TRELLIS.2 default 7.5; too high gives artifacts)")
    parser.add_argument("--texture-guidance", type=float,
                        help="how strictly the colours follow the picture (TRELLIS.2 default 1.0 = off; try 2-4)")
    parser.add_argument("--max-tokens", type=int,
                        help="limit for the fine stage (TRELLIS.2 default 49152); lower it when a big object runs "
                             "out of GPU memory at 1536: the resolution then drops a little instead")
    parser.add_argument("--out", help="the model's file, for one picture (default: playground/outputs/<name>.glb)")
    parser.add_argument("--faces", type=int, default=1_000_000,
                        help="faces in the saved model (default 1,000,000); more keeps finer detail, e.g. 4000000")
    parser.add_argument("--rig", action="store_true",
                        help="also rig it (a humanoid): the rig head reads the skeleton from the generation's own "
                             "shape latent; writes <model>_rigged.glb and <model>_pose.png (~3 min more)")
    args = parser.parse_args()
    for path in args.images:
        if not os.path.isfile(path):
            # Check before loading TRELLIS.2, which takes about a minute.
            parser.error(f"picture not found: {path} (is it in pictures/? e.g. playground/pictures/{os.path.basename(path)})")

    pipeline = load_pipeline()  # once for all pictures
    failed = []
    for i, path in enumerate(args.images, start=1):
        if len(args.images) > 1:
            print(f"\n[{i}/{len(args.images)}] {path}")
        # Some objects need more GPU memory than 24 GB at 1536 (e.g. hair alone: very many fine
        # voxels). Then try again one resolution lower instead of giving up on this picture.
        resolutions = [r for r in PIPELINE_TYPES if int(r) <= int(args.resolution)][::-1]
        for resolution in resolutions[:2]:
            try:
                make_model(pipeline, path, resolution, args)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"    Out of GPU memory at {resolution}.")
        else:
            failed.append(path)
            print(f"    Skipped {path}.")
        torch.cuda.empty_cache()
    if failed:
        print(f"\nNot generated (out of GPU memory): {', '.join(failed)}")


def make_model(pipeline, path, resolution, args):
    """One picture -> one .glb in playground/outputs/."""
    name = f"{picture_name(path)}_{resolution}_seed{args.seed}"
    if args.steps != DEFAULT_STEPS:
        name += f"_steps{args.steps}"
    if args.guidance is not None:
        name += f"_guidance{args.guidance:g}"
    if args.texture_guidance is not None:
        name += f"_texguidance{args.texture_guidance:g}"
    if args.max_tokens:
        name += f"_tokens{args.max_tokens}"
    if args.faces != 1_000_000:
        name += f"_faces{args.faces // 1000}k"

    print("Removing the background...")
    inputs_folder(getattr(args, "out", None))
    image = prepare_image(pipeline, path, name)

    print(f"Generating the 3D model at {resolution} with {args.steps} steps per stage...")
    latent = [] if getattr(args, "rig", False) else None
    mesh, gen_time = generate(pipeline, image, resolution, args.seed, args.steps,
                              args.guidance, args.texture_guidance, args.max_tokens, latent=latent)
    print(f"    generated in {gen_time:.0f} s, {mesh.faces.shape[0]:,} faces")

    print("Saving as .glb...")
    start = time.time()
    glb_path = getattr(args, "out", None) or os.path.join(OUTPUT_DIR, f"{name}.glb")
    save_glb(mesh, resolution, glb_path, faces=args.faces)
    del mesh
    print(f"    saved in {time.time() - start:.0f} s")
    print(f"Done: {glb_path}")
    if latent is not None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rigging"))
        from rig_from_glb import rig
        print("Rigging (the skeleton from the generation's own latent)..." if latent else
              "Rigging (the model read in again: its latent was not on the 64^3 grid)...")
        print(f"Rigged: {rig(glb_path, os.path.splitext(glb_path)[0], latent=latent[0] if latent else None)}")


if __name__ == "__main__":
    main()
