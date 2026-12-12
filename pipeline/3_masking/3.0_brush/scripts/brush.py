"""Node 3.0 brush: the area painted on the model by hand, in three colours (Samy, Dec 7), instead of the AI's point.

    red     delete: this goes, the new thing is made in its place (the toast)
    yellow  may change: the surroundings, reshaped so the new thing fits (the fingers that grip the knife)
    green   don't touch: kept exactly, even inside the cube (the sleeve)
    unpainted counts as green: only red and yellow can change

paint.json (the Studio writes it, in the model's own coordinates unposed, as points.json):
    {"strokes": [{"colour": "red" | "yellow" | "green" | "erase", "radius": r, "points": [[x, y, z], ...]}, ...]}
Strokes count in order: a later one paints over an earlier one; "erase" takes the colour off again.

From it:
    cubes   one around every painted piece (red and yellow; two boots: two), grown so the new thing has room; they go
            into points.json as the points' cubes, so 4 Area cube, 5 Six faces and 6 Mask go on as before
    mask    what VoxHammer makes new: the red and yellow surface, the empty space in the cubes, minus green and the
            unpainted surface (kept exactly), on TRELLIS.2's 64 grid (cube_area's Placement)

    from brush import read_paint, colours, cubes_from_paint, mask
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401
import json
import os

import numpy as np

import cube_area
from cube_area import GRID, Placement

CODES = {"erase": 0, "red": 1, "yellow": 2, "green": 3}
NAMES = {1: "red", 2: "yellow", 3: "green"}
ROOM_SHARE = 0.3  # the cube is this much bigger than the painted piece, on every side together: room for the new thing


def read_paint(folder):
    path = os.path.join(folder, "paint.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def painted(paint):
    """Is there any red or yellow in it (else there is nothing to make new)?"""
    return any(s.get("colour") in ("red", "yellow") and s.get("points") for s in (paint or {}).get("strokes", []))


def samples(vertices, faces):
    """The model's surface as points: its vertices and the middles of its faces (dense enough for the 64 grid)."""
    return np.concatenate([vertices, vertices[faces].mean(1)]) if len(faces) else vertices


def colours(points, paint):
    """The colour code of every point (0 unpainted, 1 red, 2 yellow, 3 green), the strokes painted in order."""
    from scipy.spatial import cKDTree
    label = np.zeros(len(points), np.uint8)
    if not len(points):
        return label
    tree = cKDTree(points)
    for stroke in (paint or {}).get("strokes", []):
        dabs = np.asarray(stroke.get("points") or [], float).reshape(-1, 3)
        if not len(dabs):
            continue
        hit = tree.query_ball_point(dabs, float(stroke["radius"]))
        index = np.unique(np.concatenate([np.asarray(h, int) for h in hit])) if len(hit) else []
        label[index] = CODES[stroke["colour"]]
    return label


def pieces(vertices, points, gap=2):
    """The painted points in pieces: points closer than `gap` voxels of the 64 grid are one piece (two boots: two)."""
    from scipy import ndimage
    place = Placement(vertices)
    cells, ok = place.voxels(points)
    cells = np.clip(cells, 0, GRID - 1)
    grid = np.zeros((GRID,) * 3, bool)
    grid[tuple(cells.T)] = True
    near = ndimage.binary_dilation(grid, iterations=gap)
    label, count = ndimage.label(near)
    return label[tuple(cells.T)] - 1, count


def colours_used(vertices, points, paint):
    """colours(), with yellow that touches no red left out when there is red: yellow is what may change AROUND what
    goes, so a yellow piece on its own (a few dots an eraser missed, Samy's robot, Dec 7) gets no cube and no mask."""
    label = colours(points, paint)
    red, yellow = label == 1, label == 2
    if red.any() and yellow.any():
        both = red | yellow
        piece, _ = pieces(vertices, points[both])
        with_red = set(piece[red[both]].tolist())
        alone = np.zeros(len(points), bool)
        alone[np.flatnonzero(both)] = ~np.isin(piece, list(with_red))
        label[alone & yellow] = 0
    return label


def cubes_from_paint(vertices, faces, paint, room_share=ROOM_SHARE):
    """One cube around every painted piece (red and yellow), a little bigger than it. Returns [(centre, box), ...],
    the centre in the red if there is red (where the new thing goes), else in the yellow."""
    points = samples(vertices, faces)
    label = colours_used(vertices, points, paint)
    out = []
    changing = points[(label == 1) | (label == 2)]
    if not len(changing):
        return out
    piece, count = pieces(vertices, changing)
    red = (label == 1)[(label == 1) | (label == 2)]
    for n in range(count):
        mine = piece == n
        if not mine.any():
            continue
        box = cube_area.fit_box(vertices, changing[mine], room=1)
        size = np.asarray(box["size"]) * (1 + room_share)
        box["size"] = size.round(6).tolist()
        heart = changing[mine & red] if (mine & red).any() else changing[mine]
        out.append((heart.mean(0).round(5).tolist(), box))
    out.sort(key=lambda o: -o[1]["size"][0] * o[1]["size"][1] * o[1]["size"][2])
    return out


def mask(vertices, faces, boxes, paint, room=0.0):
    """The points VoxHammer makes new (the centres of the 64 grid's cells; grow 0, all grown here) and a count of each
    kind: the red and yellow surface, the empty space inside the cubes, never green nor the unpainted surface."""
    from scipy import ndimage
    place = Placement(vertices, room)
    points = samples(vertices, faces)
    label = colours_used(vertices, points, paint)

    def grid_of(p):
        g = np.zeros((GRID,) * 3, bool)
        if len(p):
            cells, ok = place.voxels(p)
            g[tuple(cells[ok].T)] = True
        return g
    surface = grid_of(points)
    changing = grid_of(points[(label == 1) | (label == 2)])
    keep = grid_of(points[(label == 0) | (label == 3)]) & ~changing  # a cell with both: the paint wins at the edge
    green = grid_of(points[label == 3])
    size = float(np.ptp(vertices, 0).max())
    in_cubes = grid_of(np.concatenate([cube_area.box_points(cube_area.corners_of(b), size) for b in boxes])) if boxes else np.zeros_like(surface)
    inside = ndimage.binary_fill_holes(ndimage.binary_dilation(surface)) & ~surface  # within the model's shell
    inside_changing = inside & ndimage.binary_dilation(changing, iterations=2)  # the inside of the toast goes too
    empty = in_cubes & ~surface & ~inside
    m = (changing | empty | (inside_changing & in_cubes)) & ~keep & ~green
    return place.centres(np.argwhere(m)), {"painted": int(changing.sum()), "space": int((empty & m).sum()),
                                           "kept": int((keep & in_cubes).sum()), "green": int(green.sum()),
                                           "voxels": int(m.sum())}


def part_points(vertices, faces, paint):
    """The red surface (what goes): the part, for the steps that look at it (cube check, six faces)."""
    points = samples(vertices, faces)
    return points[colours(points, paint) == 1]
