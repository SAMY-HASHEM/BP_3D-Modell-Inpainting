"""Node 2.3b's judge of one regeneration: did the masked area really change, and did everything outside stay? Measured.

    python pipeline/2_inpainting/2.3b_inversion/scripts/change_check.py before.glb after.glb mask_points.npy

Both models' surfaces on TRELLIS.2's 64 grid (placed like the model before):
    inside    the share of the surface in the mask that is different after (cells in one model and not the other, of
              the cells in either): the feet becoming boots on the mushroom's base body, 0.55
    outside   the same outside the mask: what VoxHammer must keep; only re-meshing noise is expected (0.015 there)
Verdict "ok" (changed inside, kept outside), "same" (the masked place did not really change: another seed, the user's
rule) or "spilled" (the outside changed too).
(A box is mostly empty room, so the voxels made new are no measure of a change: 959 of the boots' 14,145 mask voxels.)
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json

import numpy as np

CHANGED = 0.3   # inside: at least this share of the surface is different
KEPT = 0.05     # outside: at most this share


def surface(vertices, place, grid=64):
    cells, ok = place.voxels(vertices)
    g = np.zeros((grid,) * 3, bool)
    g[tuple(cells[ok].T)] = True
    return g


def check(before, after, mask_points):
    """before, after: model paths or vertex arrays; mask_points: the mask (model coordinates)."""
    import cube_area
    load = lambda m: cube_area.load(m)[0] if isinstance(m, str) else np.asarray(m, float)
    b_vertices, a_vertices = load(before), load(after)
    place = cube_area.Placement(b_vertices)
    b, a = surface(b_vertices, place), surface(a_vertices, place)
    mask = surface(np.asarray(mask_points, float).reshape(-1, 3), place)
    differ = a ^ b  # exact cells: new boots reach about one voxel past the feet (with a voxel of tolerance they read 0.2 %)
    inside = float((differ & mask).sum() / max(((a | b) & mask).sum(), 1))
    outside = float((differ & ~mask).sum() / max((b & ~mask).sum(), 1))
    verdict = "spilled" if outside > KEPT else "ok" if inside >= CHANGED else "same"
    say = {"ok": f"the masked area changed ({inside:.0%} of its surface), the rest stayed ({outside:.1%} moved)",
           "same": f"only {inside:.0%} of the masked area's surface changed: it stayed nearly as it was",
           "spilled": f"{outside:.0%} of the surface outside the mask changed too"}[verdict]
    return {"verdict": verdict, "inside": round(inside, 3), "outside": round(outside, 4), "say": say}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("mask", help="mask_points.npy")
    a = p.parse_args()
    print(json.dumps(check(a.before, a.after, np.load(a.mask)), indent=1))


if __name__ == "__main__":
    main()
