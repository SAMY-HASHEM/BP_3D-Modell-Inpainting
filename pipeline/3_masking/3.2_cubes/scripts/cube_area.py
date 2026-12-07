"""Node 3.2 cubes: one cube around every object's point (3.1); together they are the mask VoxHammer regenerates.

The same box as the Blender add-on's space box (inpaint_addon.py, versions 1.16-1.20), without Blender, so the
Inpainting page and the process driver use it too. Everything is in the model's own glTF coordinates (Y up, front +Z).

A cube (written by 3.1 points, changed by the user on the page):
    {"centre": [x, y, z], "size": [width, height, depth], "turn": [x, y, z] degrees (optional),
     "corners": 8 points (optional: a cube whose corners were pulled anywhere; then centre/size/turn are ignored)}
The mask: {"boxes": [cube, cube, ...], "use": "space", "grow": 2, "room": 0.0} (one cube alone also works, with
use, grow and room in it). The rule: a cube may be bigger than its object, never smaller (3.5 the mask judge).

Its properties, as in the add-on:
    use    what in the box is regenerated (USES below; "space" is the default, as in the add-on)
    grow   the mask grows by this many voxels of 64 (0-8, default 2); the choices that protect surfaces grow here
           already and send 0
    room   share of TRELLIS.2's cube kept free above the model (0-0.5), for a new part on top (about 0.15 for a crown)
How big (docs/how-to-server.md): wider than what the part sits on, its floor a little inside the model: the part
stands on the box's floor (a box smaller than the head gave a crown that floats).

    python pipeline/3_masking/3.2_cubes/scripts/cube_area.py model.glb box.json --out mask_points.npy
    python pipeline/3_masking/3.2_cubes/scripts/cube_area.py model.glb --fit part_points.npy --out box.json

    from cube_area import mask, fit_box
    points, grow = mask("model.glb", box, part_points=None)      # then: inpaint.py --points ... --grow <grow>
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os

import numpy as np


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


GRID = 64  # voxels per side of TRELLIS.2's grid, as in inpaint.py
USES = {  # the add-on's Box choices, its words
    "space": "Only the empty space: the model stays exactly (its surface and inside); the new part grows only into the "
             "empty room in the box. Best for adding something",
    "replace": "Replace what the new part covers: the old surface goes where the new part covers it from every side of "
               "the picture; the rest of the model stays. For a helmet in place of hair",
    "all": "Everything in the box: everything inside the box is regenerated, the old surface too",
    "part": "Only the part: the box only frames the part; just the part's own surface (what 2.2 found) is regenerated",
    "part_space": "The part + empty space: the part and the empty space in the box are regenerated; every other surface "
                  "in the box stays exactly as it is. For replacing a part with something new",
    "brush": "What you painted (3.0 brush): red and yellow are made new, green and everything unpainted stay exactly; "
             "the empty space in the box is free for the new thing",
}
GROW = (0, 8, 2)  # least, most, default
ROOM = (0.0, 0.5, 0.0)
# a box's 8 corners: which side of each axis they are on (-1/+1), the add-on's (Blender's bound_box) order
CORNER_SIGNS = np.array([(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1)])
BOX_TRIANGLES = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
                 (3, 2, 6), (3, 6, 7), (0, 3, 7), (0, 7, 4), (1, 5, 6), (1, 6, 2)]
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
EDGES_ALONG = [[(a, b) for a, b in BOX_EDGES if CORNER_SIGNS[a][axis] != CORNER_SIGNS[b][axis]] for axis in range(3)]
UP = 1  # glTF: Y is up (the add-on worked in Blender's world, Z up)


class Placement:
    """inpaint.py's Placement (same numbers): the model in TRELLIS.2's cube (-0.5..0.5), made smaller by `room` and
    moved down, so a part can grow on top. Here only to know which voxel a point falls in."""

    def __init__(self, vertices, room=0.0):
        low, high = vertices.min(0), vertices.max(0)
        self.center = (low + high) / 2
        self.scale = 0.99999 * (1 - room) / (high - low).max()
        self.lift = -room / 2

    def voxels(self, points):
        """Grid indices (in glTF axis order x, y, z) of points, and whether they lie inside the cube."""
        p = (np.asarray(points, float) - self.center) * self.scale
        p[:, UP] += self.lift
        cell = np.floor((p + 0.5) * GRID).astype(int)
        return cell, np.all((cell >= 0) & (cell < GRID), axis=1)

    def centres(self, cells):
        """The model points at the middle of grid cells (glTF axis order)."""
        p = (np.asarray(cells, float) + 0.5) / GRID - 0.5
        p[:, UP] -= self.lift
        return p / self.scale + self.center


def load(path):
    """The model's vertices and faces (all its meshes, in place)."""
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces)


def turn_matrix(degrees):
    x, y, z = np.radians(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def corners_of(box):
    """The box's 8 corners (CORNER_SIGNS order). Pulled corners win; else centre, size and turn."""
    if box.get("corners") is not None:
        corners = np.asarray(box["corners"], float)
        assert corners.shape == (8, 3), "a box has 8 corners"
        return corners
    half = np.asarray(box["size"], float) / 2
    return np.asarray(box["centre"], float) + (CORNER_SIGNS * half) @ turn_matrix(box.get("turn") or (0, 0, 0)).T


def box_points(corners, size):
    """Points filling the box, about 2 per voxel of the 64 grid (size: the model's longest side). Blended between
    the 8 corners (trilinear), so a box with pulled corners is filled in its own shape. (The add-on's box_points.)"""
    corners = np.asarray(corners, float)
    grid = np.zeros((2, 2, 2, 3))
    for corner, signs in zip(corners, CORNER_SIGNS):
        grid[tuple((signs + 1) // 2)] = corner
    steps = [max(2, int(max(np.linalg.norm(corners[a] - corners[b]) for a, b in edges) / size * 128))
             for edges in EDGES_ALONG]
    weights = [np.stack([1 - t, t], 1) for t in (np.linspace(0, 1, k) for k in steps)]
    return np.einsum("ia,jb,kc,abcd->ijkd", *weights, grid).reshape(-1, 3)


def inside_box(points, corners):
    """Which points lie inside a box given by its 8 corners (any convex shape). (The add-on's inside_box.)"""
    corners = np.asarray(corners, float)
    middle = corners.mean(0)
    inside = np.ones(len(points), bool)
    for a, b, c in BOX_TRIANGLES:
        normal = np.cross(corners[b] - corners[a], corners[c] - corners[a])
        if normal @ (middle - corners[a]) > 0:  # make it point outward
            normal = -normal
        inside &= (np.asarray(points) - corners[a]) @ normal <= 1e-9
    return inside


def fit_box(vertices, points, room=1):
    """A box exactly around `points` with `room` voxels around them, its sides on the lines of the 64 grid (the
    add-on's Fit box to the colours). Returns a box (centre, size) in model coordinates."""
    low, high = vertices.min(0), vertices.max(0)
    middle, cell = (low + high) / 2, float((high - low).max()) / GRID
    points = np.asarray(points, float)
    first = np.clip(np.floor((points.min(0) - middle) / cell - 1e-6) - room, -GRID / 2, GRID / 2)
    last = np.clip(np.ceil((points.max(0) - middle) / cell + 1e-6) + room, -GRID / 2, GRID / 2)
    return {"centre": (middle + (first + last) / 2 * cell).tolist(), "size": ((last - first) * cell).tolist(),
            "turn": [0, 0, 0]}


def only_empty_space(vertices, points):
    """The points that are empty room: not on the model's surface and not inside it (below its surface), so nothing
    old grows again (a second layer on a head). (The add-on's only_empty_space, with glTF's Y as up.)"""
    low = vertices.min(0)
    cell = np.ptp(vertices, 0).max() / GRID
    cells = ((vertices - low) / cell).astype(int)
    full = np.zeros((GRID + 3,) * 3, bool)
    full[cells[:, 0] + 1, cells[:, 1] + 1, cells[:, 2] + 1] = True
    for axis in range(3):  # one cube wider: the surface stays exact
        full = full | np.roll(full, 1, axis) | np.roll(full, -1, axis)
    a_, b_ = [k for k in range(3) if k != UP]  # the two level axes (x, z)
    roof = np.full((GRID + 3, GRID + 3), -1)
    np.maximum.at(roof, (cells[:, a_] + 1, cells[:, b_] + 1), cells[:, UP] + 1)
    where = ((np.asarray(points) - low) / cell).astype(int) + 1
    inside = np.all((where >= 0) & (where < GRID + 3), axis=1)
    keep = np.zeros(len(points), bool)
    w = where[inside]
    keep[inside] = full[w[:, 0], w[:, 1], w[:, 2]] | (w[:, UP] <= roof[w[:, a_], w[:, b_]])
    return points[~keep]


def grown(mask, grow):
    for _ in range(grow):  # one cube in every direction per round, as inpaint.py grows
        padded = np.pad(mask, 1)
        mask = np.any([padded[x:x + GRID, y:y + GRID, z:z + GRID] for x in range(3) for y in range(3) for z in range(3)], 0)
    return mask


def keep_the_rest(vertices, faces, part, boxes, grow, room=0.0):
    """For "part_space": the cubes to regenerate, as their centres (sent with grow 0): the box and the part, grown by
    `grow` cubes, without the cubes that hold only other surfaces of the model, which so stay exactly as they are.
    A cube holding some of the part is regenerated, so the part goes completely. (The add-on's keep_the_rest; the
    part is its points here, the add-on's selected faces are the faces whose middles lie in the part's cubes.)"""
    place = Placement(vertices, room)
    mask = np.zeros((GRID,) * 3, bool)
    for points in (part, boxes):
        if len(points):
            cells, ok = place.voxels(points)
            mask[tuple(cells[ok].T)] = True
    mask = grown(mask, grow)
    centres = vertices[faces].mean(1)
    cells, ok = place.voxels(centres)
    own = np.zeros_like(mask)
    if len(part):
        p_cells, p_ok = place.voxels(part)
        own[tuple(p_cells[p_ok].T)] = True
    of_part = np.zeros(len(centres), bool)
    of_part[ok] = own[tuple(cells[ok].T)]
    other = np.zeros_like(mask)
    other[tuple(cells[ok & ~of_part].T)] = True
    mask &= ~(other & ~own)
    return place.centres(np.argwhere(mask))


def mask(model, box, part_points=None, covered_points=None):
    """The points to regenerate (model coordinates) and the grow to send with them, by the box's use (as the add-on's
    marked_area). model: a .glb path or (vertices, faces). part_points: the part 2.2 found (for part, part_space).
    covered_points: for "replace", what the new part covers from every side (the picture step writes it)."""
    vertices, faces = load(model) if isinstance(model, str) else model
    use = box.get("use", "space")
    assert use in USES, f"use is one of {', '.join(USES)}"
    if use == "brush":
        raise ValueError("a painted area's mask is made from its paint (brush.mask), not here")
    cubes = box.get("boxes") or [box]
    grow = int(np.clip(box.get("grow", GROW[2]), GROW[0], GROW[1]))
    room = float(np.clip(box.get("room", ROOM[2]), ROOM[0], ROOM[1]))
    part = np.zeros((0, 3)) if part_points is None else np.asarray(part_points, float).reshape(-1, 3)
    size = np.ptp(vertices, 0).max()
    boxes = np.zeros((0, 3)) if use == "part" else np.concatenate([box_points(corners_of(b), size) for b in cubes])
    if use in ("part", "part_space") and not len(part):
        raise ValueError(f"'{use}' needs the part (3.1 points found none): use 'all' or 'space'")
    if use in ("space", "replace"):  # the surfaces stay (replace adds what the new part covers): grown here, send 0
        points = only_empty_space(vertices, boxes)
        if use == "replace" and covered_points is not None and len(covered_points):
            points = np.concatenate([points, np.asarray(covered_points, float).reshape(-1, 3)])
        return points, 0
    if use == "part_space":
        return keep_the_rest(vertices, faces, part, boxes, grow, room), 0
    return np.concatenate([part, boxes]), grow


def voxels_of(model, points, grow=0, room=0.0):
    """How many voxels of the 64 grid the mask covers (as inpaint.py will make it), and how many points fell outside
    TRELLIS.2's cube (inpaint.py would pin those to the cube's wall)."""
    vertices = load(model)[0] if isinstance(model, str) else model[0]
    place = Placement(vertices, room)
    cells, ok = place.voxels(points)
    g = np.zeros((GRID,) * 3, bool)
    g[tuple(cells[ok].T)] = True
    return int(grown(g, grow).sum()), int((~ok).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("box", nargs="?", help="box.json (centre, size, turn or corners; use, grow, room)")
    p.add_argument("--fit", help="part_points.npy: write a box around them (one voxel of room) to --out")
    p.add_argument("--part", help="part_points.npy (for use part / part_space)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    vertices, faces = load(a.model)
    if a.fit:
        box = {**fit_box(vertices, np.load(a.fit)), "use": "space", "grow": GROW[2], "room": ROOM[2]}
        with open(a.out, "w") as out_:
            json.dump(box, out_, indent=1)
        print(f"box {np.round(box['size'], 3).tolist()} at {np.round(box['centre'], 3).tolist()}: {a.out}")
        return
    box = read_json(a.box)
    points, grow = mask((vertices, faces), box, np.load(a.part) if a.part else None)
    np.save(a.out, points)
    count, outside = voxels_of((vertices, faces), points, grow, box.get("room", 0.0))
    print(f"{box.get('use', 'space')}: {count} voxels of 64^3 (send --grow {grow}){f', {outside} points outside the cube' if outside else ''}: {a.out}")


if __name__ == "__main__":
    main()
