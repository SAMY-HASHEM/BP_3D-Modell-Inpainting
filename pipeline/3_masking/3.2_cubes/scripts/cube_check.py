"""Node 3.2's judge: are the cubes a good mask, before it costs a VoxHammer run? Measured, no AI, a second.

    python pipeline/3_masking/3.2_cubes/scripts/cube_check.py model.glb box.json [--part part_points.npy]

Verdict "ok", "look" (it may work: the findings say what to look at) or "redo" (it will not work as it is).
What it looks at (the add-on's lessons):
    empty        nothing to regenerate (the box lies inside the model with use "space": no empty room in it)
    outside      the box reaches out of TRELLIS.2's cube: those voxels would be pinned to its wall (smaller box,
                 or "room" for a part on top)
    floats       use "space"/"replace": the box does not reach into the model; the part stands on the box's floor,
                 so it would float (a box smaller than the head gave a floating crown)
    smaller       a cube leaves out some of its object (3.1): a mask may be bigger, never smaller (the user's rule;
                  the old part would stay half there): redo
    too big      the mask is a big share of the model: VoxHammer keeps too little around it to fit the new part to
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json

import numpy as np

from cube_area import GRID, Placement, box_points, corners_of, grown, inside_box, load, mask  # noqa: E402


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


TOO_BIG = 0.45  # share of the model's own voxels regenerated: more and the rest can't hold the change in place
LOOK_BIG = 0.25
PART_KEPT = 0.99  # share of each object's points that must lie in its cube (never smaller)


def check(model, box, part_points=None, points=None, grow=None, pieces=None):
    """The verdict and the findings (each: what, how much, what to do). model: a path or (vertices, faces); box: one
    cube, or {"boxes": [...], use, grow, room}; pieces: which object each part point belongs to (3.1's part_piece)."""
    vertices, faces = load(model) if isinstance(model, str) else model
    use = box.get("use", "space")
    if points is None:
        points, grow = mask((vertices, faces), box, part_points)
    room = float(box.get("room", 0.0))
    place = Placement(vertices, room)
    findings = []

    cells, ok = place.voxels(points)
    g = np.zeros((GRID,) * 3, bool)
    g[tuple(cells[ok].T)] = True
    voxels = int(grown(g, grow or 0).sum())
    surface_cells, _ = place.voxels(vertices)
    own = np.zeros((GRID,) * 3, bool)
    own[tuple(np.clip(surface_cells, 0, GRID - 1).T)] = True
    share = float((grown(g, grow or 0) & own).sum() / max(own.sum(), 1))

    if voxels == 0:
        findings.append(("redo", "empty", "nothing to regenerate" + (": the box has no empty room in it (use 'space' "
                         "keeps the model; make the box reach out of the model, or use 'all')" if use == "space" else "")))
    cubes = box.get("boxes") or [box]
    name = lambda k: f"cube {k + 1}" if len(cubes) > 1 else "the cube"
    for k, cube in enumerate(cubes):
        corners = corners_of(cube)
        filled = box_points(corners, np.ptp(vertices, 0).max())
        _, in_cube = place.voxels(filled)
        if (~in_cube).mean() > 0.02:
            top = corners[:, 1].max() > vertices[:, 1].max()
            findings.append(("redo" if (~in_cube).mean() > 0.15 else "look", "outside",
                             f"{(~in_cube).mean():.0%} of {name(k)} is outside TRELLIS.2's cube" +
                             (": set room above (about 0.15) for a part on top" if top else ": make it smaller")))
        if use in ("space", "replace") and voxels:
            touching = inside_box(vertices[:: max(1, len(vertices) // 200_000)], corners).any()
            if not touching:
                findings.append(("redo", "floats", f"{name(k)} does not reach into the model: its floor must be a "
                                 "little inside it, or the new part floats"))
        if part_points is not None and len(part_points):
            mine = np.asarray(part_points, float)
            if pieces is not None and len(cubes) > 1:
                mine = mine[np.asarray(pieces) == k]
            if len(mine):
                kept = float(inside_box(mine, corners).mean())
                if kept < PART_KEPT:
                    findings.append(("redo", "smaller", f"{name(k)} holds only {kept:.0%} of its object: a mask may be "
                                     "bigger than the object, never smaller"))
    if share > LOOK_BIG:
        findings.append(("redo" if share > TOO_BIG else "look", "too big",
                         f"{share:.0%} of the model is regenerated: smaller boxes, one part at a time"))
    verdict = "redo" if any(f[0] == "redo" for f in findings) else "look" if findings else "ok"
    return {"verdict": verdict, "voxels": voxels, "model_share": round(share, 3), "use": use, "grow": grow,
            "findings": [{"level": a, "what": b, "say": c} for a, b, c in findings]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("box")
    p.add_argument("--part", help="part_points.npy from 3.1")
    a = p.parse_args()
    result = check(a.model, read_json(a.box), np.load(a.part) if a.part else None)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
