"""The Inpainting page's eyes: eyeballs made as real spheres with a painted iris (artists make the eyes alone: a generated
mesh is never round), sized and placed from the A-pose picture.

    iris_colour(picture, box)   the iris's colour in an eye's box (not the pupil, not the white)
    iris_texture(colour)        a front-view eye texture: white, a radial iris pattern in that colour, a darker limbal
                                ring, a black pupil (SIZE x SIZE)
    eyeballs(texture, ...)      two UV spheres looking forward (+z), the iris on the front, written as one .glb
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import numpy as np
from PIL import Image, ImageFilter

SIZE = 1024


def iris_colour(picture, box):
    """The median colour of the eye's middle that is neither the pupil (dark) nor the white (bright, grey)."""
    x0, y0, x1, y1 = box
    crop = np.asarray(picture.convert("RGB").crop((x0, y0, x1, y1))).astype(np.float32)
    h, w = crop.shape[:2]
    mid = crop[int(h * 0.2):int(h * 0.8), int(w * 0.3):int(w * 0.7)].reshape(-1, 3)
    lum = mid.mean(1)
    sat = mid.max(1) - mid.min(1)
    pick = mid[(lum > 35) & (lum < 200) & (sat > 18)]
    if len(pick) < 10:
        pick = mid[(lum > 30) & (lum < 200)]
    return np.median(pick, 0) if len(pick) else np.array([90, 70, 50], np.float32)


def iris_texture(colour, size=SIZE, seed=0):
    """An eye seen from the front: sclera, iris (radial fibres in the colour, lighter near the pupil, a dark limbal
    ring), pupil; the centre of the picture is the front of the eyeball."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2
    r = np.hypot(x - c, y - c) / (size / 2)
    a = np.arctan2(y - c, x - c)
    colour = np.asarray(colour, np.float32)
    sclera = np.array([236, 232, 226], np.float32)
    out = np.empty((size, size, 3), np.float32)
    out[:] = sclera
    # faint veins and a little shading towards the edge of the visible sclera
    out *= (1 - 0.10 * np.clip((r - 0.45) / 0.55, 0, 1))[..., None]
    iris_r, pupil_r = 0.42, 0.15
    fibres = sum(np.sin(a * k + rng.uniform(0, 6.3)) * rng.uniform(0.3, 1) for k in (37, 61, 89, 131, 173)) / 5
    radial = 0.85 + 0.25 * fibres * np.clip((r - pupil_r) / (iris_r - pupil_r), 0, 1)
    lighter = 1.25 - 0.45 * np.clip((r - pupil_r) / (iris_r - pupil_r), 0, 1)  # lighter near the pupil
    iris = np.clip(colour[None, None] * (radial * lighter)[..., None], 0, 255)
    inside = r < iris_r
    out[inside] = iris[inside]
    limbal = (r > iris_r - 0.05) & (r < iris_r + 0.01)
    out[limbal] *= 0.45
    out[r < pupil_r] = np.array([12, 10, 10], np.float32)
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(size / 700))
    return img


def sphere(radius, segments=64, rings=48):
    """A UV sphere whose +z pole is the front: texture coordinates are the front view (x, y) of the front half; the
    back half maps to the white of the texture's corner."""
    v, uv = [], []
    for i in range(rings + 1):
        th = np.pi * i / rings  # 0 at +y (top)
        for j in range(segments + 1):
            ph = 2 * np.pi * j / segments
            x, y, z = np.sin(th) * np.sin(ph), np.cos(th), np.sin(th) * np.cos(ph)
            v.append((x * radius, y * radius, z * radius))
            if z > 0:
                uv.append((0.5 + 0.5 * x, 0.5 + 0.5 * y))
            else:  # the back: the texture's outer white rim, continuous with the front's edge (no seam)
                n = max(np.hypot(x, y), 1e-6)
                uv.append((0.5 + 0.495 * x / n, 0.5 + 0.495 * y / n))
    f = []
    for i in range(rings):
        for j in range(segments):
            a, b = i * (segments + 1) + j, (i + 1) * (segments + 1) + j
            f += [(a, b, a + 1), (a + 1, b, b + 1)]
    return np.array(v, np.float32), np.array(f, np.int64), np.array(uv, np.float32)


def eyeballs(texture, centres, radius, out):
    """Two eyeballs (centres: [(x, y), (x, y)] in any units, y up) as one .glb with the texture."""
    import trimesh
    meshes = []
    for cx, cy in centres:
        v, f, uv = sphere(radius)
        v = v + np.array([cx, cy, 0], np.float32)
        visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=texture, roughnessFactor=0.25, metallicFactor=0.0))
        meshes.append(trimesh.Trimesh(v, f, visual=visual, process=False))
    scene = trimesh.Scene()
    for i, m in enumerate(meshes):
        scene.add_geometry(m, node_name=f"eye_{'left' if i == 0 else 'right'}")
    scene.export(out, file_type="glb")  # the name may end in .tmp (written, then moved into place)
    return out
