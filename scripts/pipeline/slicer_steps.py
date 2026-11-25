"""The Slicer one step at a time, as the user leads it (Nov 25): each step's pictures go into the project's chat on
the page and wait there for the user's word.

  python slicer_steps.py new   <name> <picture> [<picture> ...]   a test project from pictures (front, back, ...)
  python slicer_steps.py apose <name>                             step 1: the A-pose, front and back, without light
  python slicer_steps.py base  <name>                             step 2: the base body, front and back, uncoloured
  python slicer_steps.py sides <name>                             the side views (her left) of steps 1 and 2

Why without light: light comes from the 3D program's lamps and sun later. A picture with light painted in gives the
3D model baked-in shadows and highlights that are wrong under any other light (the user: "lighting is killing the
model"). And the back must keep exactly the front's pose: when they disagree (demon, v26: narrower legs, other
heels), TRELLIS.2 folds the surface and it renders speckled dark.
"""
import base64
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
import _paths  # noqa: F401,E402  (the other folders and the nodes' scripts)
import slicer_page as page  # noqa: E402

NO_LIGHT = ("Completely flat, even, shadowless lighting like an unlit base-colour texture: no shadows, no highlights, "
            "no shine, no reflections, no rim light, no dark or bright sides; every surface shows only its own colour. "
            "Plain flat #808080 grey background, no shadow on the floor, no text.")
APOSE = ("Show only this character, alone: remove anything held in the hands (weapons, tools) and any animal or "
         "object next to it. It stands in a wide A-pose seen exactly {side}: standing straight, the head straight, arms "
         "straight down and away from the body at 45 degrees, hands open, the legs straight and wide apart, the feet "
         "one and a half shoulder widths apart, flat on the ground, a clear gap between the legs all the way up. Keep "
         "its face, hair, headwear, body and every piece of its outfit exactly as they are, whole, nothing cut by the "
         "picture's edge. ")


KEEP = ("Every detail of the outfit stays exactly as it is in this picture, in the same place: every strap, belt and "
        "buckle, every chain, stud and seam, every fold. Nothing is added from other views and nothing is left out. ")
SIDE = ("The same character in the same wide A-pose, seen exactly from its left side in profile (the camera turned 90 "
        "degrees): it looks to the left of the picture, its body seen from the side, the arm nearest to the camera in "
        "front of the body, the legs one behind the other only as far as the wide stance shows from the side. The same "
        "height, the same size and the same position of head and feet in the picture as here. Every piece of the "
        "outfit as it looks from the side, matching the second picture (its back). ")


def new(name, pictures):
    files = [{"name": os.path.basename(p), "data": base64.b64encode(open(p, "rb").read()).decode()} for p in pictures]
    page.new_project(name, files)
    os.remove(os.path.join(page.ROOT, name, "plan_request.json"))  # no automatic plan: the user leads step by step
    chat = page.load_chat(name, page.state(name))  # and not its "planning the parts" note
    chat["messages"] = [m for m in chat["messages"] if "to plan the parts" not in m.get("text", "")]
    page.save(page.chat_path(name), chat)
    page.slicer_says(name, f"Test project with {len(pictures)} pictures: #1 front, #2 back. We go one step at a time.",
                     sources=list(range(len(pictures))))
    print("project", name)


def silhouette(picture):
    """The figure's outline (BiRefNet; the edit model's background is not exactly #808080, so a colour test
    took the whole canvas and every back scored 100 %)."""
    import slicer_pictures as sp
    cut = sp.cut_out(picture, keep_frame=True)
    cut = cut[0] if isinstance(cut, tuple) else cut
    return np.asarray(cut.getchannel("A").resize(picture.size)) > 128  # (BiRefNet's cut is 2048: back to the picture)


def matches(front, back):
    """How well the back's outline (mirrored) lies on the front's: the pose must be the same."""
    f, b = silhouette(front), silhouette(back)[:, ::-1]
    return (f & b).sum() / max((f | b).sum(), 1)


def apose(name):
    import slicer_pictures as sp
    folder = os.path.join(page.ROOT, name)
    plan = page.state(name)
    src = [os.path.join(page.PROJECT, s) for s in plan["sources"]]
    front_in, back_in = Image.open(src[0]).convert("RGB"), Image.open(src[1]).convert("RGB")
    front = sp.edit(front_in, APOSE.format(side="from the front, facing the camera") + KEEP + NO_LIGHT, seed=1)
    i_front = page.add_made(name, front)
    best = None
    for seed in (1, 2, 3):  # the back must be the front's pose: its outline mirrored on the front's
        back = sp.edit(back_in, APOSE.format(side="from behind, its back to the camera") + KEEP +
                       "Exactly the same pose, leg spread, arm angles, size and position as the second picture. " + NO_LIGHT,
                       seed=seed, reference=front)
        score = matches(front, back)
        print(f"back seed {seed}: outline on the front's {score:.0%}", flush=True)
        if best is None or score > best[0]:
            best = (score, back)
        if score > 0.85:
            break
    i_back = page.add_made(name, best[1])
    sp.stop()
    page.slicer_says(name, f"Step 1: the A-pose without light, front #{i_front + 1} and back #{i_back + 1}. "
                           f"The back's outline (mirrored) lies {best[0]:.0%} on the front's.",
                     sources=[i_front, i_back])
    print("front", i_front + 1, "back", i_back + 1, f"match {best[0]:.0%}")


BASE = ("Turn the character into a smooth bare mannequin body with exactly its body: remove all the clothes, the "
        "hat and headwear, the belts, the straps, the shoes, the hair, the jewellery and every accessory. Exactly the same body "
        "shape and size 1 to 1: the same shoulders, chest, waist, hips, bottom, thighs, legs and feet, the same height, "
        "the same wide A-pose, the same size and position in the picture, the same camera. Where clothes were wide, "
        "the body under them is a normal body of the same build. A smooth bald head with its face shape, smooth "
        "hands and bare feet standing flat. Like a shop mannequin it has no anatomical details: a smooth rounded chest "
        "without any points, a smooth plain crotch, no muscle lines. Uncoloured: one even matte light-grey clay "
        "material all over, like an untextured 3D model. "
        "Keep the character's own proportions exactly, also when it is a stylised cartoon or toy figure: the head as big "
        "as it is here (under any hat or hair), the torso as short or long, the arms and legs as short, long, thin or "
        "thick, the hands and feet as big as here, the same height and width in the picture as its body. Do not turn it "
        "into a realistic adult human and do not add muscles. ")


UNDRESS = ("Take off everything this character wears and carries: hats and headwear and what sticks out of them, "
           "collars, plates, bands, belts, aprons, skirts, rings, ropes, shoes, boots and every other piece. Show the "
           "character's own bare body underneath, exactly as this character is built: the same proportions (also when "
           "it is a cartoon or toy figure), the same head (its shape under any hat or hair), the same body, the same "
           "arms, hands, legs and feet, the same wide A-pose, size and position. A plain smooth doll body: no clothes, "
           "no nipples, no genitals, no muscles. ")


def bare(picture, words="", seed=1, reference=None):
    """The base body in two steps: the character undressed to its own bare body, then grey clay. (Asked for a
    "mannequin" in one go, the edit model drew a realistic muscular adult man for a toy-like mushroom figure, twice:
    the word pulls it to a shop mannequin whatever proportions are asked for, Nov 25.)"""
    import slicer_pictures as sp
    body = sp.edit(picture, UNDRESS + words + NO_LIGHT, seed=seed, reference=reference)
    return sp.edit(body, GREY_CLAY + NO_LIGHT, seed=1), body


def base(name):
    """Step 2: the base body every part is put on, then rigged. Uncoloured grey and without light: its shape is
    all it carries (colour comes at the very end)."""
    import slicer_pictures as sp
    plan = page.state(name)
    made = plan.get("made") or []
    front_apose, back_apose = (Image.open(os.path.join(page.PROJECT, plan["sources"][i])).convert("RGB") for i in made[:2])
    front, front_body = bare(front_apose, "Seen from the front. ")
    i_front = page.add_made(name, front)
    best = None
    for seed in (1, 2, 3):
        back, _ = bare(back_apose, "Seen from behind, the back to the camera: the same body, pose, size and position as "
                       "the second picture, seen from the back. ", seed=seed, reference=front_body)
        score = matches(front, back)
        print(f"back seed {seed}: outline on the front's {score:.0%}", flush=True)
        if best is None or score > best[0]:
            best = (score, back)
        if score > 0.9:
            break
    i_back = page.add_made(name, best[1])
    on_apose = matches(front, front_apose.transpose(Image.FLIP_LEFT_RIGHT))  # (matches mirrors its second picture)
    sp.stop()
    page.slicer_says(name, f"Step 2: the base body, uncoloured grey and without light, front #{i_front + 1} and back "
                           f"#{i_back + 1}. The back's outline lies {best[0]:.0%} on the front's.",
                     sources=[i_front, i_back])
    print("front", i_front + 1, "back", i_back + 1, f"match {best[0]:.0%}, base on the A-pose {on_apose:.0%}")


def rows(picture):
    m = silhouette(picture)
    ys = np.nonzero(m.any(1))[0]
    return ys.min(), ys.max()


def side(name, front, back, instruction, label, tries=3):
    """A side view (the character's left) made from the front, with the back as reference: front and back cannot
    show where things are forward or backward (the user, Nov 25). Kept only if head and feet are at the front's
    rows (the same height in the picture)."""
    import slicer_pictures as sp
    top, bottom = rows(front)
    best = None
    for seed in range(1, tries + 1):
        pic = sp.edit(front, instruction + NO_LIGHT, seed=seed, reference=back)
        t, b = rows(pic)
        off = (abs(t - top) + abs(b - bottom)) / max(bottom - top, 1)
        print(f"{label} side seed {seed}: head/feet off by {off:.1%} of the height", flush=True)
        if best is None or off < best[0]:
            best = (off, pic)
        if off < 0.02:
            break
    return best


def sides(name):
    """Step 1 and 2 side views for a project that has front and back already."""
    import slicer_pictures as sp
    plan = page.state(name)
    made = plan.get("made") or []
    pic = lambda i: Image.open(os.path.join(page.PROJECT, plan["sources"][made[i]])).convert("RGB")
    off, apose_side = side(name, pic(0), pic(1), SIDE + KEEP, "A-pose")
    i_a = page.add_made(name, apose_side)
    import slicer_pictures as sp_
    base_side, _ = bare(apose_side, "Seen exactly from its left side in profile, the same as this picture: the same "
                        "pose, height, size and position. ", reference=pic(2))
    off_b = 0.0
    i_b = page.add_made(name, base_side)
    sp.stop()
    page.slicer_says(name, f"Side views (her left), for forward and backward: the A-pose #{i_a + 1} (head and feet "
                           f"{off:.1%} off the front's) and the base body #{i_b + 1}.", sources=[i_a, i_b])
    print("A-pose side", i_a + 1, "base side", i_b + 1)


def detail(picture, box, reference, thing, seed=1, feather=0.12):
    """Small details drift when the edit model redraws a whole figure in a new pose (the gunner's bullets: fewer,
    misplaced, flat spikes on the side view). So one area is cut out (a square `box`), redrawn with that area of the
    original as the second picture, and pasted back with soft edges; pose and outline stay."""
    import slicer_pictures as sp
    from PIL import ImageFilter
    area = picture.crop(box)
    text = (f"Redraw only {thing} in this picture so that they look exactly like {thing} in the second picture: the "
            "same shapes, materials, number, spacing and way they are attached. Keep everything else in this picture "
            "exactly as it is: the pose, the camera angle, the outline, the clothes, the colours. " + NO_LIGHT)
    new = sp.edit(area, text, seed=seed, reference=reference).resize(area.size, Image.LANCZOS)
    w, h = area.size
    m = int(feather * w)
    mask = Image.new("L", area.size, 0)
    mask.paste(255, (m, m, w - m, h - m))
    mask = mask.filter(ImageFilter.GaussianBlur(m / 2))
    out = picture.copy()
    out.paste(new, box[:2], mask)
    return out


GREY_CLAY = ("The same picture as an unpainted grey clay sculpt: every shape, seam, fold, strap and detail kept exactly, "
             "one even matte light-grey material, no colours, no patterns. ")


def views_of(name, front_i, side_i, back_i):
    plan = page.state(name)
    return [Image.open(os.path.join(page.PROJECT, plan["sources"][i])).convert("RGB") for i in (front_i, side_i, back_i)]


def piece(name, label, keep, remove, sources=(2, 6, 3), seeds=(1, 2)):
    """One object of a major part, from the A-pose's front, side and back (keeping their frame, so it lies on the
    base body): coloured (for the colours at the very end) and grey clay (for the shape)."""
    import slicer_pictures as sp
    front_a, side_a, back_a = views_of(name, *sources)
    text = (f"Show only {keep}, exactly where and how it is in this picture: the same size, position, pose and "
            f"camera. Remove {remove}; nothing else is added. " + KEEP + NO_LIGHT)
    front = sp.edit(front_a, text + "Seen from the front.", seed=seeds[0])
    side = sp.edit(side_a, text + "Seen from her left side, the same as the second picture from the side.", seed=seeds[0],
                   reference=front)
    back = sp.edit(back_a, text + "Seen from behind, the same as the second picture from the back.", seed=seeds[0],
                   reference=front)
    colour = [page.add_made(name, p) for p in (front, side, back)]
    grey = [page.add_made(name, sp.edit(p, GREY_CLAY + NO_LIGHT, seed=1)) for p in (front, side, back)]
    sp.stop()
    page.slicer_says(name, f"{label}: coloured (only for the colours at the end):", sources=colour,
                     views=["front", "side", "back"])
    page.slicer_says(name, f"{label}: grey clay (for the 3D shape):", sources=grey, views=["front", "side", "back"])
    print(label, "colour", [i + 1 for i in colour], "grey", [i + 1 for i in grey])


def joints(name):
    """The rigged base body's 22 joints (glTF: x her left, y up, z front) by name."""
    sys.path.insert(0, os.path.join(HERE, "..", "rigging"))
    from rig_data import BONES
    r = np.load(os.path.join(page.ROOT, name, "base_3d", "rig.npz"))
    return dict(zip(BONES, r["gltf_joints"]))


def to_picture(name, picture, view):
    """Model coordinates -> this view's picture pixels: the base model's height spans the figure's rows in the
    picture (the base body was made from these pictures, in the same frame). front: x to the right; side (her
    left): z (her front) to the left; back: x to the left."""
    import trimesh
    m = trimesh.load(os.path.join(page.ROOT, name, "base_3d", "shape.glb"), force="mesh")
    lo, hi = m.bounds
    top, bottom = rows(picture)
    k = (bottom - top) / (hi[1] - lo[1])
    sil = silhouette(picture)
    cols = np.nonzero(sil[top + int(0.1 * (bottom - top)):top + int(0.5 * (bottom - top))].any(0))[0]
    centre_px = (cols.min() + cols.max()) / 2  # the shoulders/arms band: symmetric
    centre = (lo + hi) / 2
    def f(p):
        p = np.asarray(p, float)
        h = {"front": p[..., 0] - centre[0], "back": -(p[..., 0] - centre[0]), "side": -(p[..., 2] - centre[2])}[view]
        return np.stack([centre_px + h * k, top + (hi[1] - p[..., 1]) * k], -1)
    return f


def trim(name, picture, view, neck=True, hands=True, below=None):
    """Grey over what is not this object, by the base body's joints: the head above the neck, the hands beyond the
    wrists, the legs below a height (model y). So the edit model only has to take off what lies over the object,
    and keeps its size and place (asked to "show only" it, it redrew the whole figure smaller and freely, Nov 25)."""
    J = joints(name)
    f = to_picture(name, picture, view)
    a = np.asarray(picture.convert("RGB")).copy()
    a[~silhouette(picture)] = 128  # the edit model's background is not exactly #808080: the edit's crop took it all
    # in, and the model drew the torso larger to fill that band
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    gone = np.zeros((H, W), bool)
    if neck:
        nx, ny = f(J["neck"]) if view != "side" else f(J["neck"])
        width = abs(f(J["upper_arm_l"])[0] - f(J["upper_arm_r"])[0]) * 0.32 if view != "side" else 0.12 * H
        gone |= (yy < ny) & (np.abs(xx - nx) < max(width, 0.04 * H))
        gone |= yy < f(J["head"])[1]
    if hands:
        for s in ("l", "r"):
            w, e = f(J[f"hand_{s}"]), f(J[f"lower_arm_{s}"])
            d = (w - e) / np.linalg.norm(w - e)
            past = ((xx - w[0]) * d[0] + (yy - w[1]) * d[1]) > -0.004 * H  # past the wrist, along the forearm
            gone |= past & (np.hypot(xx - w[0], yy - w[1]) < 0.09 * H)  # and near it: the hand only
    if below is not None:
        gone |= yy > f([0, below, 0])[1]
    a[gone] = 128
    return Image.fromarray(a)


def worn_only(dressed, base, grow=3):
    """What was put on the grey base body, alone: the dressed picture minus the bare base picture (same frame, the
    mannequin plain grey), so no head, hands or legs come with it (the user: they would confuse the 3D, Nov 25).
    A pixel is the garment where it differs clearly from the base; small specks dropped, holes in it closed."""
    from scipy import ndimage
    a = np.asarray(dressed.convert("RGB")).astype(int)
    b = np.asarray(base.convert("RGB").resize(dressed.size)).astype(int)
    diff = np.abs(a - b).max(-1) > 38
    # the edit model moves the mannequin a little, so its edges differ too: the garment must also not look like the
    # mannequin (light, colourless grey): darker than it, or coloured (a gold zip)
    lum, sat = a.mean(-1), a.max(-1) - a.min(-1)
    mannequin = np.median(lum[np.abs(b - 128).max(-1) > 14])
    diff &= (lum < mannequin - 45) | (sat > 40)
    diff = ndimage.binary_closing(diff, iterations=4)  # lace: the mannequin shows through its holes
    diff = ndimage.binary_opening(diff, iterations=2)
    diff = ndimage.binary_closing(diff, iterations=grow)
    lab, n = ndimage.label(diff)
    if n:
        sizes = ndimage.sum(diff, lab, range(1, n + 1))
        diff = np.isin(lab, 1 + np.nonzero(sizes > 0.02 * sizes.max())[0])
    diff = ndimage.binary_fill_holes(diff)
    out = dressed.convert("RGBA")
    out.putalpha(Image.fromarray((diff * 255).astype(np.uint8)))
    return out


def place_on_base(name, part_id, base_front_i=4):
    """Where a part goes on the base body in the 3D view (the page's place.json: its height, and its centre from the
    base's centre, in base heights; the page lines up the depth): from its front picture, which shares the base
    body's frame. Also copies the model in as the part's model.glb."""
    import json
    import shutil
    folder = os.path.join(page.ROOT, name, "parts", part_id)
    base = Image.open(os.path.join(page.PROJECT, page.state(name)["sources"][base_front_i])).convert("RGB")
    bt, bb = rows(base)
    bcols = np.nonzero(silhouette(base).any(0))[0]
    bx, by, H = (bcols.min() + bcols.max()) / 2, (bt + bb) / 2, bb - bt
    a = np.asarray(Image.open(os.path.join(folder, "colour_clear.png")).getchannel("A")) > 128
    ys, xs = np.nonzero(a)
    place = {"h": (ys.max() - ys.min()) / H, "cx": ((xs.min() + xs.max()) / 2 - bx) / H,
             "cy": ((ys.min() + ys.max()) / 2 - by) / H}
    json.dump(place, open(os.path.join(folder, "place.json"), "w"))
    shutil.copy(os.path.join(folder, "3d", "shape.glb"), os.path.join(folder, "model.glb"))
    return place


def solid_mask(name, bones, room=0.02, grid=160):
    """The area VoxHammer makes new, as a solid: every point of a grid through the base body and the space around it
    (up to `room` of the body's height outside the skin: where the outfit sits) that belongs to one of `bones`
    (its nearest skin point's main bone). Solid, not a surface: the outfit and what is under it (the user, Nov 25:
    a mask from the pictures' few sides missed the arms' sides). Returns the points (model coordinates)."""
    import trimesh
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.join(HERE, "..", "rigging"))
    from rig_data import BONES
    base = os.path.join(page.ROOT, name, "base_3d")
    m = trimesh.load(os.path.join(base, "shape.glb"), force="mesh")
    w = np.load(os.path.join(base, "rig_weights.npz"))
    lo, hi = m.bounds
    H = hi[1] - lo[1]
    pad = room * H
    axes = [np.linspace(lo[k] - pad, hi[k] + pad, int(grid * (hi[k] - lo[k] + 2 * pad) / H) + 2) for k in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    # inside the body: filled voxels of the mesh; near it: within `room` of the skin
    vox = m.voxelized(H / grid).fill()
    inside = vox.is_filled(pts)
    tree = cKDTree(w["points"])
    dist, idx = tree.query(pts, workers=-1)
    near = inside | (dist < pad)
    main_bone = w["bones"][idx, np.argmax(w["weights"][idx], 1)]
    ids = [BONES.index(b) for b in bones]
    return pts[near & np.isin(main_bone, ids)]


# the 12 views: the 4 main directions level, and 4 diagonals from 45 degrees above and from 45 degrees below
# (azimuth: 0 her front, 90 her left; elevation: up +); from below they see between the legs, under the bottom
TWELVE = ([(az, 0) for az in (0, 90, 180, 270)] + [(az, 45) for az in (45, 135, 225, 315)] +
          [(az, -45) for az in (45, 135, 225, 315)])


def camera(az, el):
    """World -> camera axes (x right, y up, z towards the camera) for a camera at azimuth az, elevation el."""
    a, e = np.radians(az), np.radians(el)
    z = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def photograph(mesh_path, views=TWELVE, size=1024):
    """Photos of a 3D model (not generated: rasterised, an orthographic camera per view, all at one scale so every
    view shows the body the same size), in plain grey clay on #808080. Returns the pictures and, per view, the
    function from model points to picture pixels."""
    import nvdiffrast.torch as dr
    import torch
    import trimesh
    m = trimesh.load(mesh_path, force="mesh")
    v, f, vn = np.asarray(m.vertices), np.asarray(m.faces), np.asarray(m.vertex_normals)
    centre = (v.min(0) + v.max(0)) / 2
    scale = 0.92 / np.linalg.norm(v - centre, axis=1).max()  # the whole body fits every view
    ctx = dr.RasterizeCudaContext()
    ft = torch.tensor(f, dtype=torch.int32, device="cuda")
    pics, maps, depths = [], [], []
    for az, el in views:
        R = camera(az, el)
        p = (v - centre) @ R.T * scale
        clip = torch.tensor(np.stack([p[:, 0], p[:, 1], -p[:, 2] * 0.5, np.ones(len(p))], 1), dtype=torch.float32, device="cuda")
        rast, _ = dr.rasterize(ctx, clip[None], ft, (size, size))
        n, _ = dr.interpolate(torch.tensor(vn @ R.T, dtype=torch.float32, device="cuda")[None], rast, ft)
        n = torch.nn.functional.normalize(n[0], dim=-1).cpu().numpy()
        hit = rast[0, ..., 3].cpu().numpy() > 0
        dz, _ = dr.interpolate(torch.tensor(-p[:, 2:3], dtype=torch.float32, device="cuda")[None], rast, ft)
        depths.append(np.flipud(np.where(hit, dz[0, ..., 0].cpu().numpy(), np.inf)))  # nearest surface per pixel
        light = np.clip(0.35 + 0.65 * np.clip(n @ np.array([0.3, 0.5, 0.81]), 0, 1), 0, 1)  # soft clay shading
        img = np.full((size, size, 3), 128.0)
        img[hit] = (np.array([200, 200, 202]) * light[hit][:, None])
        pics.append(Image.fromarray(np.flipud(img).astype(np.uint8)))
        maps.append(lambda q, R=R: np.stack([((q - centre) @ R.T * scale)[..., 0] * size / 2 + size / 2,
                                             size / 2 - ((q - centre) @ R.T * scale)[..., 1] * size / 2,
                                             -((q - centre) @ R.T * scale)[..., 2]], -1))  # x, y pixels; depth
    photograph.depths = depths  # per view: the depth of the nearest surface at every pixel (as maps' third value)
    return pics, maps


def line_up(before, after):
    """The after picture moved and scaled (height and width apart) onto the before picture: the picture model
    stretches some views (the side views came back 7-10 % taller) and shifts the body a little. Fitted on the
    outlines (the bodysuit is tight, so after's outline is nearly the body's): a coarse search, small pictures."""
    from scipy import ndimage
    b = np.abs(np.asarray(before.convert("RGB")).astype(int) - 128).max(-1) > 6
    a_rgb = np.asarray(after.convert("RGB").resize(before.size)).astype(int)
    # the figure by BiRefNet (the edit model's background is a slightly different grey: a colour test took the whole
    # background around the body in, and the fit went wrong)
    a = silhouette(Image.fromarray(a_rgb.astype(np.uint8)))
    a &= ndimage.binary_dilation(b, iterations=40)  # a floor shadow away from the body does not count
    k = 256 / b.shape[0]
    bs = np.asarray(Image.fromarray(b.astype(np.uint8) * 255).resize((256, 256))) > 127
    ys, xs = np.nonzero(a)
    cy, cx = ys.mean(), xs.mean()
    best = (-1, None)
    for sy in np.arange(0.88, 1.03, 0.01):
        for sx in np.arange(0.9, 1.11, 0.02):
            ty0, tx0 = np.nonzero(bs)[0].mean() / k, np.nonzero(bs)[1].mean() / k
            for dy in range(-12, 13, 3):
                for dx in range(-12, 13, 3):
                    # after pixel (y, x) -> before: ((y - cy) * sy + ty0 + dy, (x - cx) * sx + tx0 + dx)
                    yy = ((ys - cy) * sy + ty0 + dy) * k
                    xx = ((xs - cx) * sx + tx0 + dx) * k
                    ok = (yy >= 0) & (yy < 256) & (xx >= 0) & (xx < 256)
                    m = np.zeros((256, 256), bool)
                    m[yy[ok].astype(int), xx[ok].astype(int)] = True
                    score = (m & bs).sum() / max((m | bs).sum(), 1)
                    if score > best[0]:
                        best = (score, (sy, sx, ty0 + dy - cy * sy, tx0 + dx - cx * sx))
    sy, sx, oy, ox = best[1]
    # inverse map for warping: before (y, x) <- after ((y - oy) / sy, (x - ox) / sx)
    moved = Image.fromarray(a_rgb.astype(np.uint8)).transform(
        before.size, Image.AFFINE, (1 / sx, 0, -ox / sx, 0, 1 / sy, -oy / sy), Image.BILINEAR, fillcolor=(128, 128, 128))
    return moved, best[0], (sy, sx)


def change_mask(before, after, band=5, near=30, dark=78, coloured=45):
    """Where the outfit is in one view: what changed from the photo of the bare base body (before) to the same photo
    with the outfit put on (after), after lining the two up (line_up). Light and shadow are NOT a change (the user,
    Nov 25: "why are you masking light and shadow"): the picture model lights the after picture its own way, and
    "darker than the mannequin" marked every shadowed inner thigh and underarm. So:
      colour   clearly dark (below `dark` of 255: black and dark cloth; a shadow on light grey clay stays far above)
               or clearly coloured (saturation above `coloured`: the clay is colourless, shading keeps it so)
      shape    outside the body's old outline, but close to it, and itself dark or coloured (a collar, a jacket)
      surface  fine pattern that is not on the bare body (lace, seams): the high frequencies only, never the soft
               change of light
    Only on the body or within `near` pixels of it: a shadow on the floor is not the outfit."""
    from scipy import ndimage
    after, fit, _ = line_up(before, after)
    a = np.asarray(after.convert("RGB")).astype(float)
    b = np.asarray(before.convert("RGB")).astype(float)
    body = np.abs(b - 128).max(-1) > 6
    around = ndimage.binary_dilation(body, iterations=near)
    figure = silhouette(after) & around
    lum, sat = a.mean(-1), a.max(-1) - a.min(-1)
    cloth = (lum < dark) | (sat > coloured)
    colour = cloth & ndimage.binary_dilation(body, iterations=band)
    shape = figure & ~ndimage.binary_dilation(body, iterations=band) & cloth
    detail = lambda x: np.abs(x.mean(-1) - ndimage.gaussian_filter(x.mean(-1), 3))  # fine pattern, not light
    surface = (ndimage.uniform_filter(np.maximum(detail(a) - detail(b), 0), 9) > 9) & ndimage.binary_erosion(body, iterations=band)
    change = (colour | shape | surface) & figure
    change = ndimage.binary_opening(change, iterations=2)
    change = ndimage.binary_closing(change, iterations=4)  # lace: the mannequin shows through its holes
    lab, k = ndimage.label(change)
    if k:
        sizes = ndimage.sum(change, lab, range(1, k + 1))
        change = np.isin(lab, 1 + np.nonzero(sizes > 0.01 * sizes.max())[0])
    return ndimage.binary_fill_holes(change), after, fit


GREEN = ("Paint the {thing} in one flat pure bright green colour #00FF00, exactly where it is and exactly its shape, "
         "every part of it, with no shading, no pattern, no shine. Everything else stays exactly as it is: the bare grey "
         "body, the head, the hands, the legs, the background, the pose and the camera.")


def marked(after, thing):
    """The outfit marked by the picture model itself: the after picture with the outfit painted flat green.
    Light and shadow cannot pass for the outfit then (by brightness they could: the picture model shades the far
    side of a leg nearly black, as dark as black cloth; Nov 25)."""
    import slicer_pictures as sp
    return sp.edit(after, GREEN.format(thing=thing), seed=1).resize(after.size)


def green_mask(before, green):
    """The green-marked outfit as a mask in the before picture's frame (lined up first, like change_mask)."""
    from scipy import ndimage
    lined, fit, _ = line_up(before, green)
    a = np.asarray(lined.convert("RGB")).astype(int)
    g = (a[..., 1] > a[..., 0] + 60) & (a[..., 1] > a[..., 2] + 60)
    g = ndimage.binary_opening(g, iterations=1)
    g = ndimage.binary_closing(g, iterations=3)  # lace left a few grey holes in the green
    lab, k = ndimage.label(g)
    if k:
        sizes = ndimage.sum(g, lab, range(1, k + 1))
        g = np.isin(lab, 1 + np.nonzero(sizes > 0.01 * sizes.max())[0])
    return ndimage.binary_fill_holes(g), lined, fit


def voxel_mask_from_views(model_path, masks, views=TWELVE, share=0.6, grid=64, near=2.5):
    """The mask VoxHammer uses, on its own grid: TRELLIS.2's 64^3 voxels around the model, placed exactly as
    inpaint.py places the model (Placement). Each view votes only for the voxels it can see (on the body's surface
    and in front of it, by the photo's depth): yes when the voxel falls on the outfit's 2D mask there. A voxel is in
    the mask when at least `share` of the views that see it say yes. (Asking every view, also those where the voxel
    is hidden, left out the bottom and the crotch: from the front they lie behind the thighs, Nov 25.) Then the
    inside is filled: a solid, the outfit and the body under it. Returns the voxel centres (model coordinates),
    their grid indices and the cube scale."""
    from scipy import ndimage
    sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
    from inpaint import Placement, load_model
    place = Placement(load_model(model_path).vertices)
    idx = np.stack(np.meshgrid(*[np.arange(grid)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = (idx + 0.5) / grid - 0.5  # cube: x, -z, y + lift (Z up)
    model = np.stack([cube[:, 0], cube[:, 2] - place.lift, -cube[:, 1]], 1) / place.scale + place.center
    size = masks[0].shape[0]
    _, maps = photograph(model_path, views, size=size)
    depths = photograph.depths
    voxel_px = size * 0.92 / grid  # about how wide a voxel is in these pictures
    voxel_depth = 2 * 0.92 / grid  # and how deep, in the photos' depth units
    yes = np.zeros(len(model), int)
    seen = np.zeros(len(model), int)
    for m, f, d in zip(masks, maps, depths):
        m = ndimage.binary_dilation(m, iterations=max(1, int(voxel_px / 2)))
        q = f(model)
        xy = np.round(q[:, :2]).astype(int)
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < size) & (xy[:, 1] >= 0) & (xy[:, 1] < size)
        # the nearest surface around the voxel's spot (a voxel covers several pixels): its smallest depth there
        dmin = ndimage.minimum_filter(np.where(np.isfinite(d), d, 1e9), size=int(voxel_px) | 1)
        visible = np.zeros(len(model), bool)
        # on the surface this camera sees: at its depth (within a voxel or so), not in the empty space in front of it
        # (counting the space in front too gave whole rays of red in front of every view)
        visible[ok] = np.abs(q[ok, 2] - dmin[xy[ok, 1], xy[ok, 0]]) <= near * voxel_depth
        hit = np.zeros(len(model), bool)
        hit[ok] = m[xy[ok, 1], xy[ok, 0]]
        seen += visible
        yes += visible & hit
    surface = (seen >= 3) & (yes >= share * np.maximum(seen, 1))
    g = np.zeros((grid,) * 3, bool)
    g[tuple(idx[surface].T)] = True
    # close gaps in the outfit's surface (a voxel or two where too few views agreed left square holes of bare body
    # in the torso), then fill: a solid, the outfit and the body under it
    g = ndimage.binary_closing(np.pad(g, 3), structure=ndimage.generate_binary_structure(3, 2), iterations=2)[3:-3, 3:-3, 3:-3]
    g = ndimage.binary_fill_holes(g)
    lab, k = ndimage.label(g)  # one piece: loose specks (a strip along a leg in two or three views) fall away
    if k > 1:
        g = lab == 1 + np.argmax(ndimage.sum(g, lab, range(1, k + 1)))
    keep = g[tuple(idx.T)]
    return model[keep], idx[keep], place.scale


# the body's sections as bone segments (joint names of rig_data.BONES: a joint is where its bone starts)
SEGMENTS = {
    "pelvis": [("hips", "spine"), ("hips", "upper_leg_l"), ("hips", "upper_leg_r")],
    "torso": [("spine", "chest"), ("chest", "upper_chest")],
    "upper_torso": [("upper_chest", "neck")],  # the top of the chest up to the neck's base
    "shoulders": [("upper_chest", "shoulder_l"), ("shoulder_l", "upper_arm_l"), ("upper_chest", "shoulder_r"),
                  ("shoulder_r", "upper_arm_r")],
    "upper_arms": [("upper_arm_l", "lower_arm_l"), ("upper_arm_r", "lower_arm_r")],
    "forearms": [("lower_arm_l", "hand_l"), ("lower_arm_r", "hand_r")],
    "hands": [("hand_l", "hand_l+"), ("hand_r", "hand_r+")],
    "neck": [("neck", "head")],
    "head": [("head", "head+")],
    "thighs": [("upper_leg_l", "lower_leg_l"), ("upper_leg_r", "lower_leg_r")],
    "shins": [("lower_leg_l", "foot_l"), ("lower_leg_r", "foot_r")],
    "feet": [("foot_l", "toe_l"), ("foot_r", "toe_r")],
}
VEST = ["pelvis", "torso", "upper_torso<0.6", "shoulders", "upper_arms", "forearms", "thighs<0.2"]  # a bodysuit with sleeves: a vest, its
# sleeves, and the top fifth of the thighs (the bottom and the crotch reach below the hip joints); its top ends below the
# neck (up to the neck, the new part grew round it and the head sank in)


def section_mask(name, model_path, sections, room=2, grid=64, smooth=1.0):
    """A mask of whole body sections (the user, Nov 25: whole smooth sections, the torso like a vest with its open
    places inside, the legs as columns; an object's exact outline left masked places that never got generated).
    On TRELLIS.2's 64^3 grid: the body's voxels (filled) and `room` voxels around them; each goes to its nearest bone
    segment (straight, smooth borders between sections); the sections' voxels taken, then smoothed (a blur of
    `smooth` voxels, half kept) and filled. Returns the voxel centres (model coordinates) and grid indices."""
    import trimesh
    from scipy import ndimage
    sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
    from inpaint import Placement, load_model
    J = joints(name)
    r = np.load(os.path.join(page.ROOT, name, "base_3d", "rig.npz"))
    fingers = r["gltf_fingers"]
    for s in ("l", "r"):  # the hand's far end: its fingers' middle; the head's top: above the head joint
        J[f"hand_{s}+"] = fingers[:15].mean(0) if s == "l" else fingers[15:].mean(0)
    if np.linalg.norm(J["hand_l+"] - J["hand_l"]) > np.linalg.norm(J["hand_r+"] - J["hand_l"]):
        J["hand_l+"], J["hand_r+"] = J["hand_r+"], J["hand_l+"]
    J["head+"] = J["head"] + (J["head"] - J["neck"]) * 2.5
    mesh = load_model(model_path)
    place = Placement(mesh.vertices)
    idx = np.stack(np.meshgrid(*[np.arange(grid)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = (idx + 0.5) / grid - 0.5
    model = np.stack([cube[:, 0], cube[:, 2] - place.lift, -cube[:, 1]], 1) / place.scale + place.center
    vsize = 1 / grid / place.scale
    m = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    filled = m.voxelized(vsize / 2).fill().is_filled(model).reshape((grid,) * 3)
    body = ndimage.binary_dilation(filled, iterations=room)  # the body and the room around it for the outfit
    names, segs = [], []
    for sec, pairs in SEGMENTS.items():
        for a, b in pairs:
            names.append(sec); segs.append((J[a], J[b]))
    A = np.array([a for a, _ in segs]); B = np.array([b for _, b in segs])
    pts = model[body.reshape(-1)]
    d = np.full((len(pts), len(segs)), np.inf)
    tt = np.zeros((len(pts), len(segs)))
    for k, (a, b) in enumerate(zip(A, B)):  # distance to each segment, and how far along it
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d[:, k] = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        tt[:, k] = t
    best = d.argmin(1)
    nearest = np.array(names)[best]
    along = tt[np.arange(len(pts)), best]
    chosen = np.zeros(len(pts), bool)
    for sec in sections:  # "thighs<0.2": the first fifth of the section's bones (from the joint nearer the body's
        # centre: hip, knee, shoulder, elbow); "shins>0.4": from 40 % on (the lower part of the shin, at the ankle)
        if ">" in sec:
            name_, _, frm = sec.partition(">")
            chosen |= (nearest == name_) & (along >= float(frm))
        else:
            name_, _, upto = sec.partition("<")
            chosen |= (nearest == name_) & (along <= (float(upto) if upto else 1.0))
    take = np.zeros(grid ** 3, bool)
    take[np.nonzero(body.reshape(-1))[0][chosen]] = True
    g = take.reshape((grid,) * 3)
    g = ndimage.gaussian_filter(g.astype(float), smooth) > 0.5  # smooth: no steps, no frayed edges
    g = ndimage.binary_fill_holes(g)
    lab, k = ndimage.label(g)
    if k > 1:  # loose specks go; real pieces stay (two boots are two pieces: keeping only the largest lost one)
        sizes = ndimage.sum(g, lab, range(1, k + 1))
        g = np.isin(lab, 1 + np.nonzero(sizes >= 0.2 * sizes.max())[0])
    keep = g.reshape(-1)
    return model[keep], idx[keep]


def size_check(before_path, after_path, steps=24, limit=0.04):
    """How much bigger the new model is than the old one, height by height (the user, Nov 25: "the new part is
    bigger, the head swims inside it"): at each height the body's width (across the torso, arms left out by keeping
    near the middle) and depth, before and after, in shares of the model's height. Returns the rows and the heights
    where the new one is bigger than `limit` (outfit room included) in width or depth."""
    import trimesh
    a = trimesh.load(before_path, force="mesh"); b = trimesh.load(after_path, force="mesh")
    lo, hi = a.bounds
    H = hi[1] - lo[1]
    rows_, big = [], []
    for k in range(steps):
        y = lo[1] + (k + 0.5) / steps * H
        def size(m):
            v = m.vertices[np.abs(m.vertices[:, 1] - y) < 0.004 * H]
            v = v[np.abs(v[:, 0] - (lo[0] + hi[0]) / 2) < 0.12 * H] if len(v) else v
            return (np.ptp(v[:, 0]) / H, np.ptp(v[:, 2]) / H) if len(v) > 10 else (0.0, 0.0)
        (wa, da), (wb, db) = size(a), size(b)
        rows_.append(((k + 0.5) / steps, wa, da, wb, db))
        if wb - wa > limit or db - da > limit:
            big.append(round((k + 0.5) / steps, 2))
    return rows_, big


def mask_glb(model_path, points, out, grid=64):
    """A VoxHammer mask for Blender: the model split into the part that is remade (red, `body_remade_red`) and the part
    kept (grey, `body_kept_grey`), and the mask's voxels as see-through red cubes (`mask_voxels`), all in the model's
    own coordinates (the voxels exactly as inpaint.py places them on its 64^3 grid)."""
    import trimesh
    sys.path.insert(0, os.path.join(HERE, "..", "inpainting"))
    from inpaint import Placement, load_model
    model = load_model(model_path)
    place = Placement(model.vertices)
    idx = np.unique(np.clip(((place.to_cube(points) + 0.5) * grid).astype(int), 0, grid - 1), axis=0)
    g = np.zeros((grid,) * 3, bool)
    g[tuple(idx.T)] = True
    m = trimesh.Trimesh(model.vertices, model.faces, process=False)
    ci = np.clip(((place.to_cube(m.triangles_center) + 0.5) * grid).astype(int), 0, grid - 1)
    inside = g[ci[:, 0], ci[:, 1], ci[:, 2]]
    def part(mask, colour):
        q = trimesh.Trimesh(m.vertices, m.faces[mask], process=False)
        q.remove_unreferenced_vertices()
        q.visual = trimesh.visual.ColorVisuals(q, face_colors=np.tile(colour, (len(q.faces), 1)))
        return q
    cube = (idx + 0.5) / grid - 0.5
    centres = np.stack([cube[:, 0], cube[:, 2] - place.lift, -cube[:, 1]], 1) / place.scale + place.center
    box = trimesh.creation.box(extents=[0.97 / grid / place.scale] * 3)
    cubes = trimesh.Trimesh(np.concatenate([box.vertices + c for c in centres]),
                            np.concatenate([box.faces + 8 * k for k in range(len(centres))]), process=False)
    cubes.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[0.9, 0.2, 0.15, 0.35], alphaMode="BLEND", doubleSided=True))
    scene = trimesh.Scene()
    scene.add_geometry(part(inside, [225, 45, 35, 255]), node_name="body_remade_red", geom_name="body_remade_red")
    scene.add_geometry(part(~inside, [175, 175, 180, 255]), node_name="body_kept_grey", geom_name="body_kept_grey")
    scene.add_geometry(cubes, node_name="mask_voxels", geom_name="mask_voxels")
    scene.export(out)
    return int(inside.sum()), len(idx)


if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "new":
        new(name, sys.argv[3:])
    elif cmd == "apose":
        apose(name)
    elif cmd == "base":
        base(name)
    elif cmd == "sides":
        sides(name)
    elif cmd == "piece":  # piece <name> <label> <keep> <remove>
        piece(name, sys.argv[3], sys.argv[4], sys.argv[5])
