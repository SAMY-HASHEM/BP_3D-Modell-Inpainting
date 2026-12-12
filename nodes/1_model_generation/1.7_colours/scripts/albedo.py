"""Colours without light (albedo) for a part, painted onto its 3D model.

The coloured picture has light and shade drawn in. The grey clay picture of the same part has the
same light and shade but no colour, so colour / clay-shading leaves the colour alone. Blender (or any
viewer) then adds its own light; the model only keeps how its surface reflects.

colour / blur(clay brightness), clamped, then scaled so the overall brightness stays the picture's
(an earlier de-light by the edit model made the skin pale and wiped the detail).

usage: python albedo.py <folder> torso:1054 legs:1368 boots   (as inpainting_assemble.py)   (regions from top to bottom: each is
       colour-matched to the one above on their overlap)
       reads <part>_colour.png, <part>_grey.png (+ _back), <part>_3d/shape.glb;
       writes <part>_albedo.png (+ _back) and <part>_3d/painted.glb
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
PAINT = _paths.script("paint_views.py")


def albedo(colour_path, grey_path, out, blur=6):
    c = Image.open(colour_path).convert("RGBA")
    g = Image.open(grey_path).convert("RGBA").resize(c.size)
    a = np.asarray(c).astype(np.float32)
    # the clay's light and shade, smoothed a little (its fine sculpt detail is shape, not light)
    lum = np.asarray(g.convert("L").filter(ImageFilter.GaussianBlur(blur))).astype(np.float32) / 255
    both = (a[..., 3] > 128) & (np.asarray(g.getchannel("A")) > 128)
    shade = np.clip(lum / max(np.median(lum[both]), 1e-3), 0.35, 2.0)
    rgb = a[..., :3] / shade[..., None]
    gain = np.median(a[..., :3][both]) / max(np.median(rgb[both]), 1e-3)
    rgb = np.clip(rgb * gain, 0, 255)
    out_a = np.dstack([np.where(both[..., None], rgb, a[..., :3]), a[..., 3:]]).astype(np.uint8)
    Image.fromarray(out_a, "RGBA").save(out)
    return out


def on_apose(folder, part, side, size=2400):
    """The part's albedo picture put back where it sits on the A-pose (frame.json box); a back view is
    mirrored, so it is flipped back first."""
    import json
    box = json.load(open(f"{folder}/{part}_frame.json"))["box"]
    a = Image.open(f"{folder}/{part}_albedo{side}.png").convert("RGBA")
    if side:
        a = a.transpose(Image.FLIP_LEFT_RIGHT)
    a = a.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size))
    canvas.paste(a, (box[0], box[1]))
    return np.asarray(canvas).astype(np.float32)


def match_colours(folder, parts):
    """Neighbouring regions show the same thing where they overlap (the thighs are in the torso picture
    and in the legs picture). Each lower region's colours are scaled per channel so that, where both
    pictures have something, its median matches the region above. The top region is kept."""
    for side in ("", "_back"):
        for up, low in zip(parts, parts[1:]):
            u, l = on_apose(folder, up, side), on_apose(folder, low, side)
            both = (u[..., 3] > 200) & (l[..., 3] > 200)
            if both.sum() < 500:
                print(f"  {up}/{low}{side}: no overlap"); continue
            gain = np.median(u[..., :3][both], 0) / np.maximum(np.median(l[..., :3][both], 0), 1)
            gain = np.clip(gain, 0.6, 1.6)
            f = f"{folder}/{low}_albedo{side}.png"
            a = np.asarray(Image.open(f).convert("RGBA")).astype(np.float32)
            a[..., :3] = np.clip(a[..., :3] * gain, 0, 255)
            Image.fromarray(a.astype(np.uint8), "RGBA").save(f)
            print(f"  {low}{side} matched to {up}: gain {np.round(gain, 3)} on {both.sum()} px")


def blend_seams(folder, parts, borders, feather=90):
    """Where a region is cut, the next region carries on with its own picture, and two pictures never
    agree exactly (texture, shade). So the upper picture fades into the lower one over the last
    `feather` A-pose rows above the cut: at the cut both models show the same colours."""
    import json
    for side in ("", "_back"):
        for up, low, cut in zip(parts, parts[1:], borders):
            box = json.load(open(f"{folder}/{up}_frame.json"))["box"]
            low_canvas = Image.fromarray(on_apose(folder, low, side).astype(np.uint8), "RGBA")
            low_here = low_canvas.crop(tuple(box)).resize((2048, 2048), Image.LANCZOS)
            if side:
                low_here = low_here.transpose(Image.FLIP_LEFT_RIGHT)
            l = np.asarray(low_here).astype(np.float32)
            f = f"{folder}/{up}_albedo{side}.png"
            u = np.asarray(Image.open(f).convert("RGBA")).astype(np.float32)
            row = box[1] + (np.arange(2048) + 0.5) * (box[3] - box[1]) / 2048  # A-pose row per picture row
            w = np.clip((row - (cut - feather)) / feather, 0, 1)[:, None, None]
            ok = ((u[..., 3] > 128) & (l[..., 3] > 200))[..., None]
            u[..., :3] = np.where(ok, (1 - w) * u[..., :3] + w * l[..., :3], u[..., :3])
            Image.fromarray(u.astype(np.uint8), "RGBA").save(f)
            print(f"  {up}{side} fades into {low} over rows {cut - feather:.0f}-{cut:.0f}")


def make_albedo(folder, part):
    for side in ("", "_back"):
        albedo(f"{folder}/{part}_colour{side}.png", f"{folder}/{part}_grey{side}.png",
               f"{folder}/{part}_albedo{side}.png")


def paint(folder, part, least=60):
    """Front and back albedo painted on. A picture whose outline fits the model worse than `least` %
    (a back view drawn with other heels or the feet closer together) is left out: that side keeps the
    model's own colours."""
    import re
    pics = [f"{folder}/{part}_albedo{side}.png" for side in ("", "_back")]
    views = ["0", "180"]
    out = f"{folder}/{part}_3d/painted.glb"
    # (TRELLIS.2 sometimes folds the surface over itself in patches: speckled dark even in grey clay,
    # whatever is painted on. Turning faces round, peeling the inner layer, painting both sides: none
    # helped (Nov 25). Such a model is remade with another seed: see speckles() in inpainting_assemble.)
    shape = f"{folder}/{part}_3d/shape.glb"
    for _ in range(2):
        r = subprocess.run([sys.executable, os.path.basename(PAINT), os.path.abspath(shape),
                            "--pictures", *map(os.path.abspath, pics), "--views", *views,
                            "--out", os.path.abspath(out)], cwd=os.path.dirname(PAINT), check=True,
                           capture_output=True, text=True)
        fits = [float(x) for x in re.findall(r"outline overlap ([\d.]+)%", r.stdout)]
        bad = [i for i, f in enumerate(fits) if f < least]
        if not bad or len(bad) == len(pics):
            break
        print(f"  {part}: left out {[pics[i] for i in bad]} (outline fit {[fits[i] for i in bad]} %)")
        pics = [p for i, p in enumerate(pics) if i not in bad]
        views = [v for i, v in enumerate(views) if i not in bad]
    surface(out)
    return out


def surface(path, metal=0.0):
    """How the surface reflects. TRELLIS.2 guesses a metallic value per texel, and on cloth it guesses
    patches up to 0.9 (demon's leggings): metal shows the room instead of its colour, so in any light
    they came out as black blotches. A body region (skin, cloth, leather) is not metal: metallic 0,
    TRELLIS's roughness kept. Real metal parts (jewellery, armour) are their own parts."""
    import trimesh
    scene = trimesh.load(path)
    for g in scene.geometry.values():
        m = g.visual.material
        if getattr(m, "metallicRoughnessTexture", None) is not None:
            t = np.asarray(m.metallicRoughnessTexture.convert("RGB")).copy()
            t[..., 2] = int(metal * 255)  # glTF: G roughness, B metallic
            m.metallicRoughnessTexture = Image.fromarray(t)
        m.metallicFactor = 1.0 if getattr(m, "metallicRoughnessTexture", None) is not None else metal
    scene.export(path, extension_webp=True)


if __name__ == "__main__":
    folder = sys.argv[1]
    parts = [a.partition(":")[0] for a in sys.argv[2:]]
    borders = [float(a.partition(":")[2]) for a in sys.argv[2:] if a.partition(":")[2]]
    for p in parts:
        make_albedo(folder, p)
    match_colours(folder, parts)  # parts in order from top to bottom
    if borders:
        blend_seams(folder, parts, borders)
    for p in parts:
        print("painted", paint(folder, p))
