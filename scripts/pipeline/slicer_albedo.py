"""Colours without light (albedo) for a part, painted onto its 3D model.

The coloured picture has light and shade drawn in. The grey clay picture of the same part has the
same light and shade but no colour, so colour / clay-shading leaves the colour alone. Blender (or any
viewer) then adds its own light; the model only keeps how its surface reflects.

colour / blur(clay brightness), clamped, then scaled so the overall brightness stays the picture's
(an earlier de-light by the edit model made the skin pale and wiped the detail).

usage: python slicer_albedo.py <folder> <part> [<part> ...]
       reads <part>_colour.png, <part>_grey.png (+ _back), <part>_3d/shape.glb;
       writes <part>_albedo.png (+ _back) and <part>_3d/painted.glb
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
PAINT = os.path.join(HERE, "..", "generation", "paint_views.py")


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


def paint(folder, part):
    pics = []
    for side in ("", "_back"):
        pics.append(albedo(f"{folder}/{part}_colour{side}.png", f"{folder}/{part}_grey{side}.png",
                           f"{folder}/{part}_albedo{side}.png"))
    out = f"{folder}/{part}_3d/painted.glb"
    subprocess.run([sys.executable, os.path.basename(PAINT), os.path.abspath(f"{folder}/{part}_3d/shape.glb"),
                    "--pictures", *map(os.path.abspath, pics), "--views", "0", "180",
                    "--out", os.path.abspath(out)], cwd=os.path.dirname(PAINT), check=True)
    return out


if __name__ == "__main__":
    for p in sys.argv[2:]:
        print("painted", paint(sys.argv[1], p))
