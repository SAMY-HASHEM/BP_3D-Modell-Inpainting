"""A piece worn on the base body's part under it (the user's idea, Nov 24): a hollow piece alone leaves TRELLIS.2 to
guess its inside and thickness (demon's corset came out a front shell); worn on the body part it covers, the shape is
clear, and the body part lets the piece be snapped exactly onto the base body in 3D, then cut away.

1. compose(): the base body cut to the area under the piece (its filled outline + a margin of body to match on), the
   piece on top: front and back, coloured and grey, in the piece's own filled frame (frame.json: where it sits on the
   A-pose). Nothing new is painted.
2. the 3D of those pictures (make_model.py, as any part): the body part with the piece on it.
3. extract(): that model lined up with the base body's 3D (first by the pictures' boxes, then ICP on its vertices
   against the base body), then every face that lies on the base body's skin and has the skin's colour is removed:
   what is left is the piece, fitting the base body.

    python pipeline/99_archive/scripts/worn.py compose <project> <part>
    python pipeline/99_archive/scripts/worn.py extract <project> <part>
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.join(PROJECT, "playground", "outputs", "inpainting")
SIZE = 2048
BASE = "01_base_body"


def frame_box(part_dir):
    return json.load(open(os.path.join(part_dir, "frame.json")))["box"]


def to_piece_frame(base_img, base_box, piece_box):
    """The base body's filled picture redrawn in the piece's filled frame (both boxes: squares in A-pose pixels)."""
    bx0, by0, bx1, by1 = base_box
    px0, py0, px1, py1 = piece_box
    s_base = SIZE / (bx1 - bx0)  # filled pixels per A-pose pixel
    s_piece = SIZE / (px1 - px0)
    # a piece pixel (u, v) is A-pose (px0 + u / s_piece, ...), which is base pixel ((that - bx0) * s_base, ...)
    k = s_base / s_piece
    ox, oy = (px0 - bx0) * s_base, (py0 - by0) * s_base
    return base_img.transform((SIZE, SIZE), Image.AFFINE, (k, 0, ox, 0, k, oy), resample=Image.BICUBIC)


def compose(project, part_id, margin=0.03):
    from scipy import ndimage
    folder = os.path.join(ROOT, project, "parts")
    pdir, bdir = os.path.join(folder, part_id), os.path.join(folder, BASE)
    piece_box, base_box = frame_box(pdir), frame_box(bdir)
    figure_h = base_box[3] - base_box[1]
    out = {}
    for side in ("", "_back"):
        piece = Image.open(os.path.join(pdir, f"colour{side}_clear.png")).convert("RGBA")
        piece_grey = Image.open(os.path.join(pdir, f"grey{side}_clear.png")).convert("RGBA")
        body = to_piece_frame(Image.open(os.path.join(bdir, f"colour{side}_clear.png")).convert("RGBA"), base_box, piece_box)
        body_grey = to_piece_frame(Image.open(os.path.join(bdir, f"grey{side}_clear.png")).convert("RGBA"), base_box, piece_box)
        # the body under the piece: the piece's outline filled, grown by a margin of the figure's height
        outline = ndimage.binary_fill_holes(np.asarray(piece.getchannel("A")) > 128)
        grow = max(2, int(margin * figure_h * SIZE / (piece_box[2] - piece_box[0])))
        region = ndimage.binary_dilation(outline, iterations=grow)
        for name, b, p in (("colour", body, piece), ("grey", body_grey, piece_grey)):
            a = np.asarray(b).copy()
            a[..., 3] = np.where(region, a[..., 3], 0)
            worn = Image.fromarray(a, "RGBA")
            worn.alpha_composite(p)
            path = os.path.join(pdir, f"worn_{name}{side}_clear.png")
            worn.save(path)
            out[f"{name}{side}"] = path
    return out


DRESS = ("Dress the body in image 1 in the {piece} shown in image 2: exactly that {piece}, the same colours, pattern, "
         "cut and details, worn tightly and fitted to this body. Keep the body, its pose, size and position in image 1 "
         "exactly as they are; only the {piece} is added. Plain flat #808080 grey background.")


def short_name(description):
    """'black leather corset with fur trim and a heart cut-out' -> 'black leather corset' (before with/and/, )."""
    import re
    return re.split(r"\s+(?:with|and|featuring|that|which)\s+|,", description, maxsplit=1)[0].strip()


def dress(project, part_id, description, seed=1, margin=0.03):
    """The worn pictures painted instead of composed: the base body's part (in the piece's filled frame) dressed by
    the edit model in the piece, the piece's picture as the reference: the garment fits this body exactly (composed,
    the separately painted legs and leggings were a few pixels apart: skin showed beside them)."""
    import picture_tools as sp
    from scipy import ndimage
    folder = os.path.join(ROOT, project, "parts")
    pdir, bdir = os.path.join(folder, part_id), os.path.join(folder, BASE)
    piece_box, base_box = frame_box(pdir), frame_box(bdir)
    figure_h = base_box[3] - base_box[1]
    out = {}
    for side in ("", "_back"):
        piece = Image.open(os.path.join(pdir, f"colour{side}_clear.png")).convert("RGBA")
        body = to_piece_frame(Image.open(os.path.join(bdir, f"colour{side}_clear.png")).convert("RGBA"), base_box, piece_box)
        outline = ndimage.binary_fill_holes(np.asarray(piece.getchannel("A")) > 128)
        grow = max(2, int(margin * 3 * figure_h * SIZE / (piece_box[2] - piece_box[0])))  # room for the fit
        region = ndimage.binary_dilation(outline, iterations=grow)
        a = np.asarray(body).copy()
        a[..., 3] = np.where(region, a[..., 3], 0)
        body_part = Image.fromarray(a, "RGBA")
        ref = Image.new("RGB", piece.size, sp.GREY); ref.paste(piece, (0, 0), piece)
        on_grey = Image.new("RGB", body_part.size, sp.GREY); on_grey.paste(body_part, (0, 0), body_part)
        # the back: only the piece's short name (the description named the front's heart cut-out, and the back got one)
        words = description if not side else short_name(description)
        raw = sp.edit(on_grey, DRESS.format(piece=words), seed, reference=ref)
        worn, _ = sp.cut_out(raw, keep_frame=True)
        worn.save(os.path.join(pdir, f"worn_colour{side}_clear.png"))
        grey_clear, _ = sp.redo(worn, sp.GREY_CLAY, seed, match="shape", room=1.2)
        from PIL import ImageOps
        g = ImageOps.grayscale(grey_clear.convert("RGB")).convert("RGBA"); g.putalpha(grey_clear.getchannel("A"))
        g.save(os.path.join(pdir, f"worn_grey{side}_clear.png"))
        out[side or "front"] = os.path.join(pdir, f"worn_colour{side}_clear.png")
    return out


def load_mesh(path):
    import trimesh
    scene = trimesh.load(path, force="scene")
    return scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)


def face_colours(mesh):
    """Each face's colour from the texture (or vertex colours)."""
    import trimesh
    v = mesh.visual
    if isinstance(v, trimesh.visual.texture.TextureVisuals) and v.uv is not None and v.material is not None:
        tex = getattr(v.material, "baseColorTexture", None) or getattr(v.material, "image", None)
        if tex is not None:
            t = np.asarray(tex.convert("RGB"))
            uv = v.uv[mesh.faces].mean(1)
            x = np.clip((uv[:, 0] % 1) * (t.shape[1] - 1), 0, t.shape[1] - 1).astype(int)
            y = np.clip((1 - uv[:, 1] % 1) * (t.shape[0] - 1), 0, t.shape[0] - 1).astype(int)
            return t[y, x].astype(np.float32)
    cv = v.to_color().vertex_colors[:, :3].astype(np.float32)
    return cv[mesh.faces].mean(1)


def extract(project, part_id, report=print):
    """The piece alone, fitting the base body: parts/<id>/garment.glb (and model.glb, the page's)."""
    import trimesh
    folder = os.path.join(ROOT, project, "parts")
    pdir, bdir = os.path.join(folder, part_id), os.path.join(folder, BASE)
    from scipy import ndimage
    # TRELLIS.2's own colours (front + back): the MV-Adapter merge put dark blotches on the skin and the piece
    own = os.path.join(pdir, "worn_3d", "shape.glb")
    worn = load_mesh(own if os.path.isfile(own) else os.path.join(pdir, "worn_model.glb"))
    base = load_mesh(os.path.join(bdir, "model.glb"))
    # the garment is what lies inside the piece's own outline (its holes too: the skin in a cut-out is body): the worn
    # model was made from the worn pictures, which are in the piece's frame, so each face is projected onto the
    # piece's picture (by colour the body couldn't be told apart: the colour merge left dark patches on the skin)
    wa = np.asarray(Image.open(os.path.join(pdir, "worn_colour_clear.png")).getchannel("A")) > 128
    wys, wxs = np.nonzero(wa)
    piece_alpha = ndimage.binary_erosion(np.asarray(Image.open(os.path.join(pdir, "colour_clear.png")).getchannel("A")) > 128,
                                         iterations=3)  # a little inside the outline: a rim of skin stayed at the edges
    mb = worn.bounds
    cen = worn.triangles_center
    px = wxs.min() + (cen[:, 0] - mb[0, 0]) / (mb[1, 0] - mb[0, 0]) * (wxs.max() - wxs.min())
    py = wys.min() + (mb[1, 1] - cen[:, 1]) / (mb[1, 1] - mb[0, 1]) * (wys.max() - wys.min())
    px = np.clip(px.astype(int), 0, SIZE - 1); py = np.clip(py.astype(int), 0, SIZE - 1)
    inside = piece_alpha[py, px]
    piece_box, base_box = frame_box(pdir), frame_box(bdir)
    # 1. a first placement from the pictures: the base model's height is its filled picture's figure; the worn
    # model's height is the worn picture's content (piece + body margin)
    alpha = np.asarray(Image.open(os.path.join(pdir, "worn_colour_clear.png")).getchannel("A")) > 128
    ys, xs = np.nonzero(alpha)
    s_piece = (piece_box[2] - piece_box[0]) / SIZE  # A-pose pixels per worn-picture pixel
    worn_box = [piece_box[0] + xs.min() * s_piece, piece_box[1] + ys.min() * s_piece,
                piece_box[0] + xs.max() * s_piece, piece_box[1] + ys.max() * s_piece]  # in A-pose pixels
    base_alpha = np.asarray(Image.open(os.path.join(bdir, "colour_clear.png")).getchannel("A")) > 128
    bys, bxs = np.nonzero(base_alpha)
    s_base = (base_box[2] - base_box[0]) / SIZE
    body_box = [base_box[0] + bxs.min() * s_base, base_box[1] + bys.min() * s_base,
                base_box[0] + bxs.max() * s_base, base_box[1] + bys.max() * s_base]
    bb = base.bounds
    per_px = (bb[1, 1] - bb[0, 1]) / (body_box[3] - body_box[1])  # model units per A-pose pixel
    wb = worn.bounds
    k = (worn_box[3] - worn_box[1]) * per_px / (wb[1, 1] - wb[0, 1])
    worn.apply_scale(k)
    wb = worn.bounds
    # x: from the picture; y: up is -pixel y; z: the worn model's front on the base body's front at that height
    cx_px, cy_px = (worn_box[0] + worn_box[2]) / 2, (worn_box[1] + worn_box[3]) / 2
    bcx_px, bcy_px = (body_box[0] + body_box[2]) / 2, (body_box[1] + body_box[3]) / 2
    target_c = np.array([(bb[0, 0] + bb[1, 0]) / 2 + (cx_px - bcx_px) * per_px,
                         (bb[0, 1] + bb[1, 1]) / 2 - (cy_px - bcy_px) * per_px, 0.0])
    worn.apply_translation(target_c - (wb[0] + wb[1]) / 2 * np.array([1, 1, 0]))
    lo, hi = worn.bounds[0, 1], worn.bounds[1, 1]
    def front(m, a, b):
        band = m.vertices[(m.vertices[:, 1] > a) & (m.vertices[:, 1] < b)]
        return np.percentile(band[:, 2], 90) if len(band) else 0.0
    worn.apply_translation([0, 0, front(base, lo, hi) - front(worn, lo, hi)])
    # 2. ICP on the worn model's vertices against the base body (the body part is the base body's surface)
    from scipy.spatial import cKDTree
    base_pts = trimesh.sample.sample_surface(base, 200000, seed=0)[0]  # points on the skin (no rtree here)
    pts = worn.vertices[np.random.default_rng(0).choice(len(worn.vertices), min(20000, len(worn.vertices)), replace=False)]
    matrix, _, cost = trimesh.registration.icp(pts, base_pts, max_iterations=40, scale=False)
    worn.apply_transform(matrix)
    report(f"ICP cost {cost:.5f}")
    # 3. keep what is inside the piece's outline
    h = bb[1, 1] - bb[0, 1]
    dist, _ = cKDTree(base_pts).query(worn.triangles_center)
    colours = face_colours(worn)
    base_colours = face_colours(base)
    skin = np.median(base_colours, 0)
    skinlike = np.abs(colours - skin).mean(1) < 38
    # by colour near the body: the worn model's own skin (its arms, hips) lay further from the base body's skin than
    # the corset did (0.9 % against 0.4 % of the height), so the distance alone can't tell them apart (Nov 24)
    body = ~inside | (skinlike & (dist < 0.03 * h))  # outside the outline, or skin on the body inside it (the edges)
    keep = ~body
    garment = worn.copy()
    garment.update_faces(keep)
    garment.remove_unreferenced_vertices()
    # scraps left on the skin (the colour merge's dark patches) go: only the large connected pieces stay
    # (by sparse face neighbours: trimesh's split() ran out of memory on a million faces and the process was killed)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    adj = garment.face_adjacency
    n = len(garment.faces)
    graph = coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    if count > 1:
        sizes = np.bincount(labels)
        garment.update_faces(sizes[labels] >= 0.02 * sizes.max())
        garment.remove_unreferenced_vertices()
    # on top of the skin: where the garment lies under the base body's surface or within a hair of it, pushed out along
    # the base body's normal to just above it (it hugged the skin so tightly that the body poked through, Nov 24)
    tree = cKDTree(base_pts)
    _, idx = tree.query(garment.vertices)
    base_normals = trimesh.sample.sample_surface(base, 200000, seed=0)  # the same points again, with their faces
    normals = base.face_normals[base_normals[1]][idx]
    offset = np.einsum("ij,ij->i", garment.vertices - base_pts[idx], normals)
    gap = 0.002 * h
    push = np.clip(gap - offset, 0, 0.006 * h)  # only a little: pushing 3 % bent the corset's cups out of shape
    garment.vertices = garment.vertices + normals * push[:, None]
    # the garment in the base body's units and place; the page places it like the base body (place.json same_as)
    garment.export(os.path.join(pdir, "garment.glb"))
    report(f"{int(body.sum())} body faces removed, {int(keep.sum())} garment faces kept")
    return os.path.join(pdir, "garment.glb")


if __name__ == "__main__":
    what, project, part = sys.argv[1:4]
    if what == "dress":
        print(dress(project, part, sys.argv[4]))
    else:
        print(compose(project, part) if what == "compose" else extract(project, part))
