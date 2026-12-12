"""Node 2.3b, after VoxHammer: the original model outside the mask, the new one only inside it.

VoxHammer keeps the area outside the mask on the original's path, but the whole model is still read into TRELLIS.2's
grid and made again: fine detail far from the edit is lost (Furia's shirt pattern, 337,000 faces: 15 to 19 % of the
surface outside the mask "changed" with every edit, Nov 29). Here the model is put together again, as refine_region.py
does for a zoomed region:
    kept   every face of the original whose middle lies outside the mask grown by CUT voxels (its own UVs and texture)
    new    every face of VoxHammer's model whose middle lies inside the mask grown by GROW voxels (it overlaps the
           original there, so no gap opens at the seam), and its faces standing clear of the original near the mask
           (a hat's brim reaching past the cube)
joined into one mesh with one texture (the next edit takes exactly one), as model_seed<N>.glb; VoxHammer's own model
stays as model_seed<N>_whole.glb.

    python pipeline/2_inpainting/2.3b_inversion/scripts/keep_outside.py original.glb made.glb mask_points.npy out.glb
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json

import numpy as np

GRID = 64   # the mask's grid (TRELLIS.2's 64^3, as cube_area and inpaint.py)
CUT = 1     # voxels past the mask the original's faces are taken away (the mask's points miss some voxels: Furia's red
            # head showed through the top hat in patches, Nov 30)
GROW = 2    # voxels the new part reaches past the mask, over the original's edge
NEAR = 4    # new faces standing clear of the original (more than FAR voxels away) come in this close to the mask
FAR = 2     # (a brim wider than the cube was cut off)


def load(path):
    import trimesh
    return trimesh.load(path, force="mesh", process=False)


def mask_grid(vertices, points, grow=0):
    """The mask's voxels on the 64^3 grid of the model's box (as TRELLIS.2 places it): a function that says for points
    whether they are inside."""
    from scipy import ndimage
    low, high = vertices.min(0), vertices.max(0)
    centre, size = (low + high) / 2, float(max(high - low))
    cell = lambda p: np.floor(((np.asarray(p) - centre) / size + 0.5) * GRID).astype(int)
    grid = np.zeros((GRID,) * 3, bool)
    c = np.clip(cell(points), 0, GRID - 1)
    grid[tuple(c.T)] = True
    if grow:
        grid = ndimage.binary_dilation(grid, iterations=grow)

    def inside(p):  # a point on the box's very edge (a flat top: Furia's head) belongs to the edge voxel
        k = np.clip(cell(p), 0, GRID - 1)
        return grid[tuple(k.T)]
    return inside


CELL = 2048  # each part's texture in the atlas: a cell this many pixels high


def side_by_side(parts):
    """The parts as one mesh with one texture: each part's texture in its own cell of an atlas, side by side, its UVs
    moved there (trimesh's own packing garbled the new part's colours: Furia's sunglasses came out as coloured noise,
    Nov 29). The surface matte, as the import makes it."""
    import trimesh
    from PIL import Image
    from trimesh.visual.material import PBRMaterial
    cells, x = [], 0
    for m in parts:
        texture = getattr(m.visual.material, "baseColorTexture", None)
        if texture is None:
            texture = Image.new("RGB", (8, 8), (128, 128, 128))
        texture = texture.convert("RGB")
        w = max(1, round(texture.width * CELL / texture.height))
        cells.append((texture.resize((w, CELL), Image.LANCZOS), x, w))
        x += w
    atlas = Image.new("RGB", (x, CELL), (128, 128, 128))
    vertices, faces, uvs, offset = [], [], [], 0
    for m, (texture, x0, w) in zip(parts, cells):
        atlas.paste(texture, (x0, 0))
        uv = np.asarray(m.visual.uv, float) % 1.0  # trimesh's UVs: v up; the cell spans the atlas's whole height
        uvs.append(np.stack([(x0 + uv[:, 0] * w) / x, uv[:, 1]], 1))
        vertices.append(np.asarray(m.vertices))
        faces.append(np.asarray(m.faces) + offset)
        offset += len(m.vertices)
    material = PBRMaterial(baseColorTexture=atlas, metallicFactor=0.0, roughnessFactor=1.0)
    return trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=np.concatenate(uvs), material=material))


def keep_outside(original_path, made_path, points, out_path):
    """Writes out_path: the original outside the mask, the made model inside it. Returns a few numbers."""
    import trimesh
    original, made = load(original_path), load(made_path)
    from scipy.spatial import cKDTree
    vertices = np.asarray(original.vertices)
    inside = mask_grid(vertices, points, CUT)
    reach = mask_grid(vertices, points, GROW)
    near = mask_grid(vertices, points, NEAR)
    voxel = float(np.ptp(vertices, 0).max()) / GRID
    apart, _ = cKDTree(original.triangles_center).query(made.triangles_center)
    centres = made.triangles_center
    kept = np.nonzero(~inside(original.triangles_center))[0]
    new = np.nonzero(reach(centres) | (near(centres) & (apart > FAR * voxel)))[0]
    parts = []
    if len(kept):
        parts.append(original.submesh([kept], append=True))
    if len(new):
        parts.append(made.submesh([new], append=True))
    joined = parts[0] if len(parts) == 1 else side_by_side(parts)
    joined.export(out_path)
    return {"kept_faces": int(len(kept)), "new_faces": int(len(new)),
            "original_faces": int(len(original.faces)), "made_faces": int(len(made.faces))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("original")
    p.add_argument("made")
    p.add_argument("points", help="mask_points.npy")
    p.add_argument("out")
    a = p.parse_args()
    print(json.dumps(keep_outside(a.original, a.made, np.load(a.points), a.out), indent=1))


if __name__ == "__main__":
    main()
