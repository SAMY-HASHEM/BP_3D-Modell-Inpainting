"""Regenerate one area of an existing 3D model with TRELLIS.2 and keep everything else (3D inpainting).

The model is first read back into TRELLIS.2's own 3D form (its three latents: rough structure, fine
shape, colours) with TRELLIS.2's encoders. Then the three stages run again as usual, but at every step
the area outside the mask is reset to the existing model (with the right amount of noise for that
step). Only the masked area is really generated, and it is generated to fit what is around it.
This is the RePaint idea (Lugmayr et al. 2022) applied to TRELLIS.2's 3D latents.

Usage (TRELLIS.2 environment):
    source activate.sh
    python pipeline/3_inversion_generation/3.2_inversion/scripts/inpaint.py playground/outputs/tavern_1536_seed42.glb playground/pictures/house/tavern.jpg --select chimney.glb
    python pipeline/3_inversion_generation/3.2_inversion/scripts/inpaint.py playground/outputs/tavern_1536_seed42.glb playground/pictures/house/tavern.jpg --box 0.1 0.3 -0.2 0.3 0.6 0.1
    python pipeline/3_inversion_generation/3.2_inversion/scripts/inpaint.py playground/outputs/tavern_1536_seed42.glb playground/pictures/house/tavern.jpg   # no mask: only reconstruct

The mask is given in the model's own coordinates: --select is a mesh of the faces to regenerate (e.g.
exported from Blender), --box two corners. The picture guides the new area; another picture or seed
gives another result. Writes <model>_inpaint_seed<N>.glb in the same place and size as the model.

Steps:
    1. load the model, fit it into TRELLIS.2's cube (Z up), and read it into the three latents
    2. turn the selection into a 64^3 voxel mask (grown by --grow voxels)
    3. structure: generate the 16^3 structure latent, keeping the cells outside the mask; then take
       the new occupied voxels inside the mask and the old ones outside
    4. shape and colours: generate the latents on these voxels, keeping the old voxels outside the mask
    5. decode, export like generate.py, and move the result back to the model's place and size
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import _paths  # noqa: F401  (the scripts of the other folders)
import argparse
import gc
import io
import os
import time

import generate  # sets the environment variables and patches hole filling before TRELLIS.2 loads
import inversion

import numpy as np
import o_voxel
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

import trellis2.models as models
from trellis2.modules.sparse import SparseTensor

GRID = 64  # voxels per side of the latents at resolution 1024
RESOLUTION = 1024
SS_ENCODER = "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
SHAPE_ENCODER = "microsoft/TRELLIS.2-4B/ckpts/shape_enc_next_dc_f16c32_fp16"
TEX_ENCODER = "microsoft/TRELLIS.2-4B/ckpts/tex_enc_next_dc_f16c32_fp16"


# ---------------------------------------------------------------- loading and placing the model

def load_model(path):
    """The model as one textured trimesh (all meshes of the file joined)."""
    scene = trimesh.load(path)
    meshes = [g.copy().apply_transform(t) for t, g in
              ((scene.graph[n][0], scene.geometry[scene.graph[n][1]]) for n in scene.graph.nodes_geometry)]
    assert len(meshes) == 1, "a model with one mesh is expected (e.g. from generate.py)"
    return meshes[0]


class Placement:
    """Moves points between the model's glTF coordinates (Y up) and TRELLIS.2's cube (-0.5..0.5, Z up),
    the same way TRELLIS.2's texturing pipeline does. room: share of the cube kept free above the model
    (it is made smaller by that share and moved down), so that something new can grow on top of it,
    e.g. a crown on a head that otherwise touches the top of the cube."""

    def __init__(self, vertices, room=0.0):
        low, high = vertices.min(0), vertices.max(0)
        self.center = (low + high) / 2
        self.scale = 0.99999 * (1 - room) / (high - low).max()
        self.lift = -room / 2  # cube Z (up) of the model's centre

    def to_cube(self, points):
        p = (np.asarray(points) - self.center) * self.scale
        return np.stack([p[:, 0], -p[:, 2], p[:, 1] + self.lift], 1)

    def from_cube_matrix(self):
        """4x4 matrix from the exported result (glTF axes, still cube-sized) back to the model's place."""
        m = np.eye(4)
        m[:3, :3] /= self.scale
        m[:3, 3] = self.center - np.array([0, self.lift, 0]) / self.scale
        return m


# ---------------------------------------------------------------- reading the model into latents

def encode_shape(encoder, vertices, faces):
    """Fine shape latent (on a 64^3 grid) of a mesh in the cube, as TRELLIS.2's texturing pipeline does it."""
    voxels, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        torch.from_numpy(vertices).float(), torch.from_numpy(faces).long(), grid_size=RESOLUTION,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], face_weight=1.0, boundary_weight=0.2,
        regularization_weight=1e-2, timing=False)
    x = SparseTensor(feats=dual_vertices * RESOLUTION - voxels,
                     coords=torch.cat([torch.zeros_like(voxels[:, :1]), voxels], 1)).cuda()
    return encoder(x, x.replace(intersected).cuda())


def png(array):
    buffer = io.BytesIO()
    # TRELLIS.2's data tools take pictures from Blender, whose rows go bottom to top
    Image.fromarray(np.ascontiguousarray(array[::-1])).save(buffer, format="PNG")
    return {"image": buffer.getvalue(), "interpolation": "Linear", "extension": "REPEAT"}


def encode_colors(encoder, mesh, vertices):
    """Colour latent: the textures are put into 1024^3 voxels (as TRELLIS.2's data tools do), then encoded."""
    material = mesh.visual.material
    color = np.asarray(material.baseColorTexture.convert("RGBA"))
    pack = {"baseColorFactor": [1.0, 1.0, 1.0], "alphaFactor": 1.0, "metallicFactor": 0.0, "roughnessFactor": 0.5,
            "alphaMode": "OPAQUE", "alphaCutoff": 0.5, "baseColorTexture": png(color[..., :3]),
            "alphaTexture": None, "metallicTexture": None, "roughnessTexture": None}
    if getattr(material, "metallicRoughnessTexture", None) is not None:
        mr = np.asarray(material.metallicRoughnessTexture.convert("RGB"))
        pack.update(metallicFactor=1.0, roughnessFactor=1.0, metallicTexture=png(mr[..., 2]), roughnessTexture=png(mr[..., 1]))
    faces = np.asarray(mesh.faces)
    triangles = vertices[faces].astype(np.float32)
    normals = np.repeat(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])[:, None], 3, 1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12
    dump = {"materials": [pack], "objects": [{
        "vertices": vertices.astype(np.float32), "faces": faces.astype(np.int32), "normals": normals.astype(np.float32),
        "uvs": np.asarray(mesh.visual.uv, np.float32)[faces], "mat_ids": np.zeros(len(faces), np.int32)}]}
    coords, attrs = o_voxel.convert.blender_dump_to_volumetric_attr(
        dump, grid_size=RESOLUTION, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], mip_level_offset=0)
    feats = torch.cat([attrs[k] for k in ("base_color", "metallic", "roughness", "alpha")], -1).float() / 255 * 2 - 1
    x = SparseTensor(feats, torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).int()).cuda()
    return encoder(x)


# ---------------------------------------------------------------- the mask

def voxel_mask(points, grow):
    """64^3 boolean grid: the voxels the points fall in, grown by `grow` voxels in every direction."""
    mask = torch.zeros(GRID, GRID, GRID, dtype=torch.bool, device="cuda")
    if len(points):
        idx = torch.from_numpy(np.clip(((points + 0.5) * GRID).astype(int), 0, GRID - 1)).cuda()
        mask[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    if grow > 0:
        mask = F.max_pool3d(mask[None, None].float(), 2 * grow + 1, 1, grow)[0, 0] > 0
    return mask


def keys(coords):
    c = coords[:, 1:].long()
    return (c[:, 0] * GRID + c[:, 1]) * GRID + c[:, 2]


def positions(coords, known_coords):
    """For every voxel in `coords`: its position in `known_coords`, and whether it is there at all."""
    k, kk = keys(coords), keys(known_coords)
    order = torch.argsort(kk)
    pos = torch.searchsorted(kk[order], k).clamp(max=len(kk) - 1)
    return order[pos], kk[order][pos] == k


def lookup(coords, known_coords, known_feats):
    """For every voxel in `coords`: the known features at the same voxel, and whether there are any."""
    position, found = positions(coords, known_coords)
    return known_feats[position], found


# ---------------------------------------------------------------- sampling with a fixed known part

class KeepKnown:
    """While active, every sampler step resets the known part to the known latent, noised for that step:
    x_t = (1 - t) x_0 + (sigma_min + (1 - sigma_min) t) noise, TRELLIS.2's flow."""

    def __init__(self, sampler, known, x0, noise, on_step=None):
        self.sampler, self.known, self.x0, self.noise, self.on_step = sampler, known, x0, noise, on_step
        self.step = 0

    def blend(self, x, t):
        noisy = (1 - t) * self.x0 + (self.sampler.sigma_min + (1 - self.sampler.sigma_min) * t) * self.noise
        return torch.where(self.known, noisy, x)

    def __enter__(self):
        original = self.sampler.sample_once

        def sample_once(model, x_t, t, t_prev, cond=None, **kwargs):
            out = original(model, x_t, t, t_prev, cond, **kwargs)
            if isinstance(out.pred_x_prev, SparseTensor):
                out.pred_x_prev = out.pred_x_prev.replace(self.blend(out.pred_x_prev.feats, t_prev))
            else:
                out.pred_x_prev = self.blend(out.pred_x_prev, t_prev)
            self.step += 1
            if self.on_step:
                self.on_step(self.step)
            return out

        self.sampler.sample_once = sample_once
        return self

    def __exit__(self, *exc):
        del self.sampler.sample_once  # back to the class's own method


class OnGpu:
    """TRELLIS.2 keeps its models on the CPU (low_vram) and moves each one to the GPU only while it runs."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        return self.model.cuda()

    def __exit__(self, *exc):
        self.model.cpu()
        torch.cuda.empty_cache()


def normalization(stats, device):
    return (torch.tensor(stats["mean"], device=device)[None], torch.tensor(stats["std"], device=device)[None])


# ---------------------------------------------------------------- main

def box_points(box, size):
    """Points filling a box (two corners), dense enough for the 64^3 mask of a model of this size."""
    low, high = np.minimum(box[:3], box[3:]), np.maximum(box[:3], box[3:])
    axes = [np.linspace(low[i], high[i], max(2, int((high[i] - low[i]) / size * GRID * 2))) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


METHODS = ("repaint", "inversion")


def remove_background(pipeline, image):
    if pipeline.low_vram:
        pipeline.rembg_model.to(pipeline.device)
    rgba = pipeline.rembg_model(image)
    if pipeline.low_vram:
        pipeline.rembg_model.cpu()
    return np.asarray(rgba)


def picture_pair(pipeline, picture_path, source_path, mask_path):
    """The edited picture and the original's render of the same view, prepared for TRELLIS.2 with one
    and the same crop (as preprocess_image does it, around both objects together), and the 2D mask of
    the change, cropped alike. Saved as inpaint_input.png and inpaint_source_input.png for checking."""
    edited = Image.open(picture_path).convert("RGB")
    scale = min(1, 1024 / max(edited.size))
    size = (round(edited.width * scale), round(edited.height * scale))
    edited = edited.resize(size, Image.LANCZOS)
    source = Image.open(source_path).convert("RGB").resize(size, Image.LANCZOS)
    mask = Image.open(mask_path).convert("L").resize(size, Image.NEAREST)
    rgba = [remove_background(pipeline, image) for image in (edited, source)]
    ys, xs = np.nonzero(np.maximum(rgba[0][..., 3], rgba[1][..., 3]) > 0.8 * 255)
    center, side = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2), int(max(np.ptp(xs), np.ptp(ys)))
    box = (int(center[0]) - side // 2, int(center[1]) - side // 2, int(center[0]) + side // 2, int(center[1]) + side // 2)
    pictures = []
    for image, name in zip(rgba, ("inpaint", "inpaint_source")):
        crop = np.asarray(Image.fromarray(image).crop(box)).astype(np.float32) / 255
        picture = Image.fromarray((crop[..., :3] * crop[..., 3:4] * 255).astype(np.uint8))
        picture.save(os.path.join(generate.inputs_folder(), f"{name}_input.png"))
        pictures.append(picture)
    return pictures[0], pictures[1], mask.crop(box)


def mixed_cond(cond, source_cond, picture_mask, resolution, patch=16):
    """The picture condition with the edited picture's tokens inside the 2D mask (and its global tokens:
    class and registers), and the original's outside it (VoxHammer's swap of the cross-attention keys
    and values: in TRELLIS.2 they depend on each picture token alone, so swapping the tokens is the same)."""
    grid = resolution // patch
    tokens = cond["cond"].shape[1]
    assert 0 <= tokens - grid * grid <= 8, f"unexpected picture tokens: {tokens} for a {grid}x{grid} grid"
    inside = np.asarray(picture_mask.resize((grid * patch, grid * patch), Image.NEAREST)) > 127
    inside = inside.reshape(grid, patch, grid, patch).any(axis=(1, 3)).reshape(-1)
    new = torch.cat([torch.ones(tokens - grid * grid, dtype=torch.bool), torch.from_numpy(inside)]).to(cond["cond"].device)
    return {"cond": torch.where(new[None, :, None], cond["cond"], source_cond["cond"]), "neg_cond": cond["neg_cond"]}


def inpaint(pipeline, model_path, picture_path, points, out, grow=2, seed=42, steps=generate.DEFAULT_STEPS, report=print,
            method="repaint", source_path=None, start="inverted", soft=0, free=0, picture_mask_path=None, swap=True,
            solver="midpoint", inject=1.0, room=0.0, more_pictures=(), main_role="both", mode="stochastic", texture_guidance=None, faces=1_000_000, keep_shape=False, keep_structure=False,
            split_sheet=True, more_edits=(), loose=1.0):
    """Regenerates the area around `points` (model coordinates; none = only rebuild) and writes `out`.
    `report` gets a short text for every stage and step.
    method: "repaint" keeps the rest with fresh noise at every step (KeepKnown); "inversion" keeps it on
    the original's own path, with its keys and values injected (inversion.py). For "inversion":
    source_path is a picture of the original model (default: the picture itself), start is where the
    structure of the area starts ("inverted": the original's noise, "random": new noise), and soft is
    the width of the soft edge in voxels (0: hard).
    picture_mask_path: the 2D mask of what changed in the picture; source_path is then the original's
    render from the same view, and with `swap` TRELLIS.2 sees the original picture outside the mask.
    solver: "midpoint" (second order, as VoxHammer) or "euler" (half the evaluations, faster).
    inject: the keys and values are injected at times t <= inject only (1: always, as VoxHammer).
    room: share of TRELLIS.2's cube kept free above the model, for new parts on top (see Placement).
    more_pictures: more pictures of the same area, as (path, role) pairs; role "both" (shape and colours),
    "shape" (structure and shape only, e.g. a grey sculpt render) or "colour" (colours only, e.g. another
    version). main_role is the role of `picture_path`. They are combined as in multi_image.py (mode), repaint only.
    texture_guidance: how strictly the colours follow the pictures (TRELLIS.2's default 1 = off).
    faces: faces of the saved region (more keeps finer detail).
    more_edits: more sides of the same change, as (after, before, 2D mask) picture paths; each side has its own
    picture swap, the new area looks at all of them (multidiffusion)
    split_sheet: a picture with several views side by side (a turnaround sheet) is split into single views
    (data_sheet.py: split); refine_region.py turns it off, its crops are single views already
    keep_structure: the details step between shape and colours: the voxels stay where they are, only their fine shape
    (and colours) in the area are regenerated from the picture, so the part gets sharper without moving. The idea of a
    separate refinement on fixed voxels is from UltraShape (arXiv 2512.21185); this is our own code for TRELLIS.2.
    loose: new voxels of the area that hang together with nothing form loose pieces; a piece smaller than this share
    of the biggest one is left out before the shape is made (0.1: under a tenth of it; 1 = off). They became the
    small leftovers near new parts (the vent under the crown, horn tips beside Nefertiti's head).
    keep_shape: only the colours are regenerated; the structure and shape stay exactly the model's own
    (for parts whose shape is already right but whose colours are not, e.g. clothes)."""
    generate.inputs_folder(out)  # what TRELLIS.2 saw of the pictures: inputs/ next to the result
    assert method in METHODS and start in ("inverted", "random") and solver in ("midpoint", "euler")
    step = getattr(inversion, solver)
    start_time = time.time()
    device = pipeline.device
    mesh = load_model(model_path)
    place = Placement(mesh.vertices, room)
    vertices = place.to_cube(mesh.vertices)
    report(f"1/6 Reading the model into TRELLIS.2 ({len(mesh.faces):,} faces)")
    with torch.no_grad():
        encoder = models.from_pretrained(SHAPE_ENCODER).cuda().eval()
        shape_known = encode_shape(encoder, vertices, np.asarray(mesh.faces))
        encoder = models.from_pretrained(TEX_ENCODER).cuda().eval()
        tex_known = encode_colors(encoder, mesh, vertices)
        occupied = torch.zeros(1, 1, GRID, GRID, GRID, device=device)
        c = shape_known.coords[:, 1:].long()
        occupied[0, 0, c[:, 0], c[:, 1], c[:, 2]] = 1
        encoder = models.from_pretrained(SS_ENCODER).cuda().eval()
        ss_known = encoder(occupied, sample_posterior=False).float()
        del encoder
    torch.cuda.empty_cache()
    print(f"    {len(shape_known.coords):,} shape voxels, {len(tex_known.coords):,} colour voxels")

    points = np.asarray(points, float).reshape(-1, 3)
    mask = voxel_mask(place.to_cube(points) if len(points) else points, grow if len(points) else 0)
    report(f"2/6 Mask: {int(mask.sum()):,} of {GRID ** 3:,} voxels will be regenerated ({method})")

    if split_sheet and not picture_mask_path and not more_pictures:  # a sheet of several views: one picture per view
        import data_sheet
        views = data_sheet.split(pipeline, picture_path, generate.OUTPUT_DIR)
        if views:
            picture_path, more_pictures, mode = views[0], [(v, main_role) for v in views[1:]], "multidiffusion"
            report(f"    the picture shows {len(views)} views: all of them are used (multidiffusion)")
    if picture_mask_path:
        assert source_path, "a picture mask needs the original's render of the same view (source)"
        image, source, picture_mask = picture_pair(pipeline, picture_path, source_path, picture_mask_path)
    else:
        image = generate.prepare_image(pipeline, picture_path, "inpaint")
        source = generate.prepare_image(pipeline, source_path, "inpaint_source") if source_path else image
    images, roles = [image], [main_role]
    swaps = [(source, picture_mask)] if picture_mask_path else []
    for after, before, change in more_edits:
        assert picture_mask_path, "more sides need the first side's picture mask too"
        one, render, area = picture_pair(pipeline, after, before, change)
        images.append(one)
        roles.append(main_role)
        swaps.append((render, area))
        mode = "multidiffusion"
    for k, (path, role) in enumerate(more_pictures):
        assert role in ("both", "shape", "colour")
        images.append(generate.prepare_image(pipeline, path, f"inpaint_more{k + 1}"))
        roles.append(role)
    shape_rows = [i for i, r in enumerate(roles) if r in ("both", "shape")]
    colour_rows = [i for i, r in enumerate(roles) if r in ("both", "colour")]
    if not colour_rows:  # only a grey (shape) picture sees this area: its colours come from it too (with a warning)
        print("    warning: no colour picture; the shape picture also gives the colours", flush=True)
        colour_rows = list(shape_rows)
    assert shape_rows and colour_rows, f"no picture for the shape or for the colours: {roles}"
    if len(images) > 1:
        report(f"    {len(images)} pictures ({mode}): shape from {shape_rows}, colours from {colour_rows}")

    def all_pictures(flow, rows):
        """The flow model looking at all pictures of these rows (multi_image.py), or as it is for one picture."""
        if len(images) == 1:
            return flow
        from multi_image import MultiImageFlowModel
        return MultiImageFlowModel(flow, mode, rows)

    torch.manual_seed(seed)
    with torch.no_grad():
        cond_512 = pipeline.get_cond(images, 512)
        cond_1024 = pipeline.get_cond(images, 1024)
        # inversion follows the original with ONE picture, also when the new area looks at several
        source_512 = pipeline.get_cond([source], 512) if source_path or len(images) > 1 else cond_512
        source_1024 = pipeline.get_cond([source], 1024) if source_path or len(images) > 1 else cond_1024
        if picture_mask_path and swap:
            def mixed_rows(cond, resolution):  # every side with its own render and its own 2D mask
                rows = [mixed_cond({"cond": cond["cond"][i:i + 1], "neg_cond": cond["neg_cond"]},
                                   pipeline.get_cond([render], resolution), area, resolution)["cond"]
                        for i, (render, area) in enumerate(swaps)]
                return {"cond": torch.cat(rows), "neg_cond": cond["neg_cond"]}
            cond_512, cond_1024 = mixed_rows(cond_512, 512), mixed_rows(cond_1024, 1024)
            report("    picture: the edited one inside the 2D mask, the original's render outside")

        stage = "3/6 Structure"
        report(stage)
        progress = lambda what: lambda i: report(f"{stage}: {what} {i}/{steps}")
        sampler = pipeline.sparse_structure_sampler
        params = {**pipeline.sparse_structure_sampler_params, "steps": steps}
        flow = all_pictures(pipeline.models["sparse_structure_flow_model"], shape_rows)
        noise = torch.randn(1, flow.in_channels, flow.resolution, flow.resolution, flow.resolution, device=device)
        cell = GRID // flow.resolution
        # free: empty space within `free` voxels around the mask where the new part may also grow (a jacket stands off
        # the body, the user, Nov 25: "it can be outside it a bit, and not noise any other voxel around"): those cells'
        # structure is made new too, but only voxels that were empty and connect to the new part are taken from it;
        # everything that exists outside the mask stays exactly as it was
        old_occupied = occupied[0, 0] > 0
        free_zone = None
        if free > 0:
            grown = F.max_pool3d(mask[None, None].float(), 2 * free + 1, 1, free)[0, 0] > 0
            # not next to what is kept (2 voxels): grown round the neck, the bodysuit swallowed it and the head sank in
            # (the gunner, Nov 25); free space stays where an outfit really stands off the body
            kept_near = F.max_pool3d((old_occupied & ~mask)[None, None].float(), 5, 1, 2)[0, 0] > 0
            free_zone = grown & ~mask & ~old_occupied & ~kept_near
            report(f"    free zone: {int(free_zone.sum()):,} empty voxels around the mask where the new part may grow")
        cell_mask = F.max_pool3d((mask if free_zone is None else mask | free_zone)[None, None].float(), cell, cell)[0, 0] > 0
        if keep_shape or keep_structure:
            report("    the structure stays the model's own")
            z = None
        elif method == "repaint":
            with KeepKnown(sampler, ~cell_mask[None, None], ss_known, noise, progress("step")), OnGpu(flow):
                z = sampler.sample(flow, noise, **cond_512, **params, verbose=True,
                                   tqdm_desc="Sampling sparse structure").samples
        else:
            cells = torch.nonzero(~cell_mask.flatten()).squeeze(1)  # the kept cells, in the model's token order
            width = -(-soft // cell)  # the soft edge in cells
            weight = inversion.soft_weight(inversion.distance_to(cell_mask, width).flatten()[cells], width)
            kept = inversion.Kept(cells, cells, weight)
            z = follow_original(sampler, flow, params, steps, cond_512, source_512, ss_known, kept,
                                start=None if start == "inverted" else noise, progress=progress, step=step, inject=inject)
        if keep_shape or keep_structure:
            occupied = occupied[0, 0] > 0
        else:
            with OnGpu(pipeline.models["sparse_structure_decoder"]) as decoder:
                new_occupied = decoder(z)[0, 0] > 0
            if loose < 1:
                new_occupied = without_loose_pieces(new_occupied, mask, loose, report)
            occupied = torch.where(mask, new_occupied, old_occupied)
            if free_zone is not None:  # new voxels in the free zone, only those connected to the new part
                take = free_zone & new_occupied
                reach = mask & new_occupied
                for _ in range(free + 1):
                    reach = (F.max_pool3d(reach[None, None].float(), 3, 1, 1)[0, 0] > 0) & (reach | take)
                take &= reach
                report(f"    {int(take.sum()):,} new voxels grew outside the mask (into empty space only)")
                occupied = occupied | take
                mask = mask | take  # they are new: the shape and colour stages generate them
        coords = torch.argwhere(occupied).int()
        coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)
        inside = mask[coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()]
        print(f"    {len(coords):,} voxels, {int(inside.sum()):,} of them new or regenerated")
        if method == "inversion":
            distance = inversion.distance_to(mask, soft)[coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()]

        stage = "4/6 Shape"
        report(stage)
        sampler = pipeline.shape_slat_sampler
        params = {**pipeline.shape_slat_sampler_params, "steps": steps}
        mean, std = normalization(pipeline.shape_slat_normalization, device)
        flow = all_pictures(pipeline.models["shape_slat_flow_model_1024"], shape_rows)
        shape_feats = (shape_known.feats.float() - mean) / std
        noise = SparseTensor(feats=torch.randn(len(coords), flow.in_channels, device=device), coords=coords)
        if keep_shape:
            report("    the shape stays the model's own (keep shape)")
            x0, found = lookup(coords, shape_known.coords, shape_feats)
            shape = SparseTensor(feats=x0 * found[:, None], coords=coords)
        elif method == "repaint":
            x0, found = lookup(coords, shape_known.coords, shape_feats)
            with KeepKnown(sampler, (found & ~inside)[:, None], x0, noise.feats, progress("step")), OnGpu(flow):
                shape = sampler.sample(flow, noise, **cond_1024, **params, verbose=True,
                                       tqdm_desc="Sampling shape SLat").samples
        else:
            polish = keep_structure and start == "inverted"  # from the model's own noise: it stays close to the model
            kept, original = kept_tokens(coords, inside, distance, soft, shape_known.coords, shape_feats, whole=polish)
            shape = follow_original(sampler, flow, params, steps, cond_1024, source_1024, original, kept,
                                    start=noise, progress=progress, step=step, inject=inject, own_noise=polish)
        shape_norm = shape
        shape = shape * std + mean

        stage = "5/6 Colours"
        report(stage)
        sampler = pipeline.tex_slat_sampler
        params = {**pipeline.tex_slat_sampler_params, "steps": steps}
        if texture_guidance is not None:
            params["guidance_strength"] = texture_guidance
        tmean, tstd = normalization(pipeline.tex_slat_normalization, device)
        flow = all_pictures(pipeline.models["tex_slat_flow_model_1024"], colour_rows)
        tex_feats = (tex_known.feats.float() - tmean) / tstd
        noise = shape_norm.replace(torch.randn(len(coords), flow.in_channels - shape_norm.feats.shape[1], device=device))
        if method == "repaint":
            x0, found = lookup(coords, tex_known.coords, tex_feats)
            with KeepKnown(sampler, (found & ~inside)[:, None], x0, noise.feats, progress("step")), OnGpu(flow):
                tex = sampler.sample(flow, noise, concat_cond=shape_norm, **cond_1024, **params, verbose=True,
                                     tqdm_desc="Sampling texture SLat").samples
        else:
            kept, original = kept_tokens(coords, inside, distance, soft, tex_known.coords, tex_feats)
            original_shape, has = lookup(original.coords, shape_known.coords, shape_feats)  # its shape, as the model needs it
            original_shape = original_shape * has[:, None]
            tex = follow_original(sampler, flow, params, steps, cond_1024, source_1024, original, kept,
                                  start=noise, progress=progress, step=step, inject=inject, concat_cond=shape_norm,
                                  original_kwargs={"concat_cond": original.replace(original_shape)})
        tex = tex * tstd + tmean

        report("6/6 Decoding and saving" + (" the colours on the same mesh" if keep_shape else " (takes a few minutes)"))
        result = pipeline.decode_latent(shape, tex, RESOLUTION)[0]
    if keep_shape:  # the mesh stays: no new mesh and no UV unwrapping (xatlas took over an hour per block on the server)
        del shape, tex, shape_norm, noise, z, shape_known, tex_known, ss_known
        gc.collect()
        torch.cuda.empty_cache()
        save_colours_on_mesh(result, mesh, vertices, out, mask)
        del result
        torch.cuda.empty_cache()
        report(f"Done in {time.time() - start_time:.0f} s")
        return out
    # the export needs most of the GPU: drop everything else first
    del shape, tex, shape_norm, noise, z, shape_known, tex_known, ss_known, cond_512, cond_1024, source_512, source_1024
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    {len(result.faces):,} faces; GPU memory still in use: {torch.cuda.memory_allocated() / 2**30:.1f} GB")
    generate.save_glb(result, str(RESOLUTION), out, remesh=False, faces=faces)  # remeshing ~24M faces runs out of memory
    del result
    torch.cuda.empty_cache()
    scene = trimesh.load(out)
    scene.apply_transform(place.from_cube_matrix())
    scene.export(out, extension_webp=True)
    report(f"Done in {time.time() - start_time:.0f} s")
    return out


def save_colours_on_mesh(result, mesh, cube_vertices, out, mask, chunk=8_000_000):
    """The regenerated colours written into the model's own texture (its own UV map), as TRELLIS.2's texturing
    pipeline does it: the same mesh comes out, only the area's texels are new, all others stay as they were."""
    import flex_gemm
    import nvdiffrast.torch as dr
    material = mesh.visual.material
    base = material.baseColorTexture.convert("RGB")
    width, height = base.size
    uv = torch.from_numpy(np.mod(np.asarray(mesh.visual.uv, np.float32), 1.0)).cuda()
    clip = torch.stack([uv[:, 0] * 2 - 1, (1 - uv[:, 1]) * 2 - 1, torch.zeros_like(uv[:, 0]), torch.ones_like(uv[:, 0])], 1)[None]
    faces = torch.from_numpy(np.asarray(mesh.faces, np.int32)).cuda()
    positions = torch.from_numpy(np.asarray(cube_vertices, np.float32)).cuda()
    rast, _ = dr.rasterize(dr.RasterizeCudaContext(), clip, faces, resolution=[height, width])
    covered = rast[0, ..., 3] > 0
    points = dr.interpolate(positions[None], rast, faces)[0][0][covered]
    cell = ((points + 0.5) * GRID).long().clamp(0, GRID - 1)
    in_area = mask[cell[:, 0], cell[:, 1], cell[:, 2]]
    points = points[in_area]
    coords = torch.cat([torch.zeros_like(result.coords[:, :1]), result.coords], 1).int().cuda()
    feats = result.attrs.cuda()
    values = []
    for k in range(0, len(points), chunk):
        grid = ((points[k:k + chunk] + 0.5) * RESOLUTION).reshape(1, -1, 3)
        values.append(flex_gemm.ops.grid_sample.grid_sample_3d(feats, coords, shape=result.voxel_shape, grid=grid,
                                                               mode="trilinear").reshape(-1, feats.shape[1]).cpu())
    values = torch.cat(values).numpy()
    found = np.abs(values).sum(1) > 1e-6  # texels outside the voxels keep their old colour
    where = np.argwhere(covered.cpu().numpy())[in_area.cpu().numpy()][found]
    rows, cols = where[:, 0], where[:, 1]

    def write(image, picks):
        pixels = np.array(image)
        for channel, value in picks:
            pixels[rows, cols, channel] = np.clip(values[found, value] * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(pixels)

    layout = result.layout
    colour = write(base, [(k, layout["base_color"].start + k) for k in range(3)])
    surface = getattr(material, "metallicRoughnessTexture", None)
    surface = surface.convert("RGB") if surface is not None else Image.new("RGB", base.size, (0, 128, 0))
    surface = surface.resize(base.size, Image.BILINEAR)
    surface = write(surface, [(1, layout["roughness"].start), (2, layout["metallic"].start)])
    new = trimesh.visual.material.PBRMaterial(baseColorTexture=colour, metallicRoughnessTexture=surface,
                                              metallicFactor=1.0, roughnessFactor=1.0)
    result_mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False,
                                  visual=trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=new))
    trimesh.Scene(result_mesh).export(out, extension_webp=True)
    print(f"    {found.sum():,} texels repainted on the same mesh", flush=True)


def without_loose_pieces(new_occupied, mask, share, report=print):
    """The new voxels of the area without its small loose pieces: of the pieces that hang together (also over a
    corner), only those with at least `share` of the biggest one's voxels stay."""
    from scipy import ndimage
    new = (new_occupied & mask).cpu().numpy()
    labels, count = ndimage.label(new, structure=np.ones((3, 3, 3)))
    if count < 2:
        return new_occupied
    sizes = ndimage.sum(new, labels, range(1, count + 1))
    small = [k + 1 for k, size in enumerate(sizes) if size < share * sizes.max()]
    if not small:
        return new_occupied
    gone = np.isin(labels, small)
    report(f"    {len(small)} loose piece(s) of the new part left out ({int(gone.sum())} voxels; the biggest piece has {int(sizes.max())})")
    return new_occupied & ~torch.from_numpy(gone).to(new_occupied.device)


def kept_tokens(coords, inside, distance, soft, known_coords, known_feats, whole=False):
    """For inversion in the shape and colour stages: the kept tokens (voxels of the original outside the
    area) as a map between the edited latent and the original's latent of just these voxels, which is
    what gets inverted (as VoxHammer does). whole: all the original's voxels are inverted (the details step starts
    from the model's own noise also inside the area), the kept ones stay the same."""
    position, found = positions(coords, known_coords)
    target = torch.nonzero(found & ~inside).squeeze(1)
    weight = inversion.soft_weight(distance[target], soft)
    if whole:
        everything = torch.nonzero(found).squeeze(1)
        rank = torch.cumsum(found.long(), 0) - 1  # a voxel's place among the inverted ones
        original = SparseTensor(feats=known_feats[position[everything]], coords=coords[everything])
        return inversion.Kept(target, rank[target], weight), original
    original = SparseTensor(feats=known_feats[position[target]], coords=coords[target])
    return inversion.Kept(target, torch.arange(len(target), device=coords.device), weight), original


def follow_original(sampler, flow, params, steps, cond, source_cond, original, kept, start, progress,
                    original_kwargs=None, step=inversion.midpoint, inject=1.0, own_noise=False, **model_kwargs):
    """One stage with inversion: invert the original's latent (with the original's picture, without
    guidance), then regenerate from `start` (None: the original's noise) along it, with the kept tokens'
    keys and values injected. Returns the new latent."""
    from multi_image import MultiImageFlowModel
    original_kwargs = original_kwargs or {}
    plain = flow.model if isinstance(flow, MultiImageFlowModel) else flow  # the original's pass: one picture, no mixing
    times = inversion.schedule(steps, params["rescale_t"])
    unguided = {"guidance_strength": 1.0, "guidance_interval": [0.0, 1.0], "guidance_rescale": 0.0}
    with OnGpu(flow):
        source = inversion.Velocity(sampler, plain, source_cond["cond"], source_cond["neg_cond"], unguided,
                                    **original_kwargs)
        path = inversion.invert(source, original, times, progress("inverting"), step=step)
        edit = inversion.Velocity(sampler, flow, cond["cond"], cond["neg_cond"], params, **model_kwargs)
        if start is None:
            start = path.at(1.0)
        elif own_noise:  # every voxel that the model has starts from the model's noise, the others from `start`
            at_end = path.at(1.0)
            known, found = lookup(start.coords, at_end.coords, at_end.feats)
            start = start.replace(torch.where(found[:, None], known, start.feats))
        # the kept tokens' keys and values of all layers: on the GPU if they fit well, else in the RAM
        size = len(kept.target) * len(flow.blocks) * 2 * flow.model_channels * 2
        offload = size > 0.35 * torch.cuda.mem_get_info()[0]
        print(f"    inversion: {len(kept.target):,} kept tokens, keys and values {size / 2**30:.1f} GB "
              f"({'RAM' if offload else 'GPU'})")
        with inversion.KVInjection(flow, kept, offload) as injection:
            return inversion.regenerate(edit, start, times, path, kept, injection,
                                        record=lambda t: source(path.at(t), t), on_step=progress("step"),
                                        step=step, inject_below=inject)


def main():
    parser = argparse.ArgumentParser(description="Regenerate one area of a 3D model with TRELLIS.2 (3D inpainting)")
    parser.add_argument("model", help="the model to change (.glb with one textured mesh)")
    parser.add_argument("picture", help="picture that guides the new area (usually the model's own picture)")
    parser.add_argument("--select", help="mesh of the faces to regenerate, in the model's coordinates")
    parser.add_argument("--points", help="a .npy of points (N, 3) in the model's coordinates: every voxel with a point "
                                         "in it is regenerated (a solid mask: the outfit and what is under it)")
    parser.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                        help="regenerate everything inside this box (model coordinates)")
    parser.add_argument("--grow", type=int, default=2, help="grow the mask by this many voxels of 64 (default 2)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=generate.DEFAULT_STEPS)
    parser.add_argument("--method", choices=METHODS, default="repaint",
                        help="repaint: the rest kept with fresh noise; inversion: on the original's own path, "
                             "with its keys and values injected (inversion.py)")
    parser.add_argument("--source", help="inversion: a picture of the original model (default: the picture)")
    parser.add_argument("--start", choices=["inverted", "random"], default="inverted",
                        help="inversion: where the area's structure starts (the original's noise or new noise)")
    parser.add_argument("--free", type=int, default=0, help="the new part may also grow this many voxels (of 64) out of "
                                                           "the mask into empty space; nothing that exists there changes")
    parser.add_argument("--soft", type=int, default=0, help="inversion: soft edge in voxels (default 0: hard)")
    parser.add_argument("--room", type=float, default=0.0,
                        help="share of the cube kept free above the model, for new parts on top (e.g. 0.2)")
    parser.add_argument("--keep-structure", action="store_true", help="the details step: the voxels stay, only the fine shape")
    parser.add_argument("--texture-guidance", type=float, help="how strictly the colours follow the picture")
    parser.add_argument("--out", help="output file (default: <model>_inpaint_seed<N>.glb)")
    args = parser.parse_args()

    pipeline = generate.load_pipeline()
    points = [np.zeros((0, 3))]
    if args.select:
        selected = trimesh.load(args.select, force="mesh")
        points += [selected.vertices, trimesh.sample.sample_surface(selected, 200000, seed=0)[0]]
    if args.points:
        points.append(np.load(args.points))
    if args.box:
        size = np.ptp(load_model(args.model).vertices, 0).max()
        points.append(box_points(np.array(args.box), size))
    out = args.out or os.path.splitext(args.model)[0] + f"_inpaint_seed{args.seed}.glb"
    inpaint(pipeline, args.model, args.picture, np.concatenate(points), out, args.grow, args.seed, args.steps,
            method=args.method, source_path=args.source, start=args.start, soft=args.soft, free=args.free, room=args.room,
            keep_structure=args.keep_structure, texture_guidance=args.texture_guidance)
    print(out)


if __name__ == "__main__":
    main()
