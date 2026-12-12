"""Node 2.0 import: the user's own 3D model, ready to inpaint (the scenario's second choice: "I have a model").

    1. read it (.glb, .gltf, .obj, .ply, .stl; .fbx through Blender) and look inside: meshes, materials, a skeleton?
    2. one textured mesh, as inpaint.py needs it: every mesh in its place, joined; their textures packed into one;
       a mesh with only a colour (no texture) or with vertex colours gets a texture of it; one without colours is grey
    3. the decision "is it rigged?":  yes, it has a skeleton (a glTF skin): it goes on as it is
                                      no: it goes through the rigging (1.9 rig_from_glb.py: the rig head, for humanoids)
    4. the meeting point: <project>/base_3d/ holds the same as when the model was made first (1 model generation):
       shape.glb (one textured mesh), the skeleton (rig.npz + rig_rigged.glb by our rig, or the user's own in
       uploaded.glb), and ready.json (where it came from, whether and how it is rigged)

    python pipeline/2_inpainting/2.0_import/scripts/import_model.py model.glb --project <folder> [--no-rig] [--z-up]

glTF is Y up with the front at +Z; an .stl from a CAD program is often Z up (--z-up turns it). The rig head is made
for humanoids standing in a T or A pose, facing +Z.
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time

import numpy as np


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


FORMATS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".fbx")
BLENDER = os.environ.get("BLENDER") or os.path.join(_paths.PROJECT, "blender", "blender")
GREY = (180, 180, 182)


def gltf_json(path):
    """The JSON part of a .glb or .gltf (no buffers read)."""
    if path.lower().endswith(".gltf"):
        return read_json(path)
    with open(path, "rb") as f:
        magic, _, _ = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError("not a .glb file")
        length, kind = struct.unpack("<I4s", f.read(8))
        if kind != b"JSON":
            raise ValueError("a .glb without its JSON part")
        return json.loads(f.read(length))


def inspect(path):
    """What is in the file: its format, meshes, materials, textures, skeleton (skins, joints), animations."""
    ext = os.path.splitext(path)[1].lower()
    info = {"file": os.path.basename(path), "format": ext.lstrip("."), "bytes": os.path.getsize(path)}
    if ext in (".glb", ".gltf"):
        j = gltf_json(path)
        skins = j.get("skins") or []
        info.update(meshes=len(j.get("meshes") or []), materials=len(j.get("materials") or []),
                    textures=len(j.get("textures") or []), animations=len(j.get("animations") or []),
                    skins=len(skins), joints=max((len(s.get("joints") or []) for s in skins), default=0),
                    joint_names=[(j.get("nodes") or [])[k].get("name", "") for k in (skins[0].get("joints") or [])[:80]]
                    if skins else [])
    else:
        info.update(skins=0, joints=0, animations=0)  # .obj, .ply, .stl carry no skeleton
    info["rigged"] = info["joints"] > 0
    return info


def from_fbx(path, out):
    """An .fbx as .glb through Blender (its skeleton and skin come along)."""
    script = ("import bpy, sys; a = sys.argv[sys.argv.index('--') + 1:]; "
              "bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=a[0]); "
              "bpy.ops.export_scene.gltf(filepath=a[1], export_format='GLB')")
    done = subprocess.run([BLENDER, "-b", "--python-expr", script, "--", path, out], capture_output=True, text=True)
    if done.returncode or not os.path.isfile(out):
        raise RuntimeError("Blender could not read the .fbx: " + (done.stderr or done.stdout)[-400:])
    return out


def standard_materials(path):
    """A .glb whose materials keep their colours in KHR_materials_pbrSpecularGlossiness (diffuseFactor, diffuseTexture)
    rewritten to the standard metallic-roughness ones, in place: trimesh reads no colours from the old form and the
    page's 3D view (three.js) draws it white (Furia's red skin, Nov 29). Returns how many materials were rewritten."""
    with open(path, "rb") as f:
        data = f.read()
    magic, version, _ = struct.unpack("<III", data[:12])
    length, kind = struct.unpack("<II", data[12:20])
    doc = json.loads(data[20:20 + length])
    rest = data[20 + length:]
    done = 0
    for m in doc.get("materials", []):
        sg = (m.get("extensions") or {}).pop("KHR_materials_pbrSpecularGlossiness", None)
        if sg is None:
            continue
        pbr = {"baseColorFactor": sg.get("diffuseFactor", [1, 1, 1, 1]), "metallicFactor": 0.0,
               "roughnessFactor": round(1.0 - float(sg.get("glossinessFactor", 1.0)), 3)}
        if "diffuseTexture" in sg:
            pbr["baseColorTexture"] = sg["diffuseTexture"]
        m["pbrMetallicRoughness"] = pbr
        if not m["extensions"]:
            del m["extensions"]
        done += 1
    if not done:
        return 0
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in doc:
            doc[key] = [e for e in doc[key] if e != "KHR_materials_pbrSpecularGlossiness"]
            if not doc[key]:
                del doc[key]
    body = json.dumps(doc, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 4)
    out = struct.pack("<II", len(body), kind) + body + rest
    with open(path, "wb") as f:
        f.write(struct.pack("<III", magic, version, 12 + len(out)) + out)
    return done


OUTLINE = ("inverted", "outline", "stroke")  # toon outline shells: a black copy drawn a little bigger around a part

BAKE = r"""
import bpy, sys
a = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a[0])
outline = tuple(a[2].split(","))
dropped = 0
for ob in list(bpy.data.objects):
    if ob.type == "MESH" and any(any(w in (m.name or "").lower() for w in outline) for m in ob.data.materials if m):
        bpy.data.objects.remove(ob, do_unlink=True)
        dropped += 1
for ob in bpy.data.objects:
    if ob.type == "ARMATURE":
        ob.data.pose_position = "POSE"  # the skeleton as the file shows it (its first frame); its rest pose can be distorted
scene = bpy.context.scene
scene.frame_set(int(scene.frame_start))
bpy.context.view_layer.update()
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
for ob in meshes:
    bpy.context.view_layer.objects.active = ob
    for mod in list(ob.modifiers):
        if mod.type == "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=mod.name)  # every vertex where its skin puts it
bpy.context.view_layer.update()
places = {ob.name: ob.matrix_world.copy() for ob in meshes}  # parts on a bone (bone parenting) keep the bone's place
for ob in meshes:
    ob.parent = None
    ob.matrix_world = places[ob.name]
for ob in [o for o in bpy.data.objects if o.type in ("ARMATURE", "EMPTY")]:
    bpy.data.objects.remove(ob, do_unlink=True)
bpy.ops.export_scene.gltf(filepath=a[1], export_format="GLB", export_skins=False, export_animations=False)
print("DROPPED", dropped)
"""


def baked(path, out):
    """A skinned .glb as plain meshes, through Blender: the skeleton at rest and every skinned vertex where its skin
    puts it (read without the skin, the Among Us character's glasses and arms lay 13,000 units away, Nov 29), the toon
    outline shells left out. Returns (out, how many shells were left out)."""
    done = subprocess.run([BLENDER, "-b", "--python-expr", BAKE, "--", path, out, ",".join(OUTLINE)],
                          capture_output=True, text=True)
    if done.returncode or not os.path.isfile(out):
        raise RuntimeError("Blender could not bake the skinned model: " + (done.stderr or done.stdout)[-400:])
    dropped = next((int(l.split()[1]) for l in done.stdout.splitlines() if l.startswith("DROPPED")), 0)
    return out, dropped


def solid_texture(colour):
    from PIL import Image
    return Image.new("RGB", (8, 8), tuple(int(c) for c in colour[:3]))


def textured(mesh):
    """The mesh with a base colour texture and UVs, whatever colours it had. Returns it and how its colours came."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    visual = mesh.visual
    if isinstance(visual, trimesh.visual.TextureVisuals) and visual.uv is not None and len(visual.uv) == len(mesh.vertices):
        material = visual.material
        if hasattr(material, "to_pbr") and not isinstance(material, PBRMaterial):  # an .obj's SimpleMaterial
            material = material.to_pbr()
            mesh.visual = trimesh.visual.TextureVisuals(uv=visual.uv, material=material)
        if getattr(material, "baseColorTexture", None) is not None:
            return mesh, "texture"
        factor = np.asarray(getattr(material, "baseColorFactor", None) if getattr(material, "baseColorFactor", None)
                            is not None else GREY, float)
        factor = factor * (255 if factor.max() <= 1.0 else 1)
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(mesh.vertices), 2), 0.5),
                                                     material=PBRMaterial(baseColorTexture=solid_texture(factor)))
        return mesh, "one colour"
    if isinstance(visual, trimesh.visual.TextureVisuals) and getattr(getattr(visual, "material", None), "baseColorFactor", None) is not None \
            and getattr(visual.material, "baseColorTexture", None) is None:  # a material colour, no UVs (Furia's red skin)
        factor = np.asarray(visual.material.baseColorFactor, float)
        factor = factor * (255 if factor.max() <= 1.0 else 1)
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(mesh.vertices), 2), 0.5),
                                                     material=PBRMaterial(baseColorTexture=solid_texture(factor)))
        return mesh, "one colour"
    colours = None
    if isinstance(visual, trimesh.visual.ColorVisuals) and visual.kind in ("vertex", "face"):
        colours = np.asarray(visual.vertex_colors)[:, :3]
    if colours is not None and np.ptp(colours, 0).max() > 2:  # real vertex colours: a texture with one row per colour
        from PIL import Image
        unique, index = np.unique(colours, axis=0, return_inverse=True)
        side = int(np.ceil(np.sqrt(len(unique))))
        image = np.zeros((side * side, 3), np.uint8)
        image[:len(unique)] = unique
        image = image.reshape(side, side, 3)
        index = index.reshape(-1)
        uv = np.stack([(index % side + 0.5) / side, 1 - (index // side + 0.5) / side], 1)
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=PBRMaterial(baseColorTexture=Image.fromarray(image)))
        return mesh, "vertex colours (as a texture of its colours: colours between vertices are not blended)"
    colour = colours[0] if colours is not None else GREY
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(mesh.vertices), 2), 0.5),
                                                 material=PBRMaterial(baseColorTexture=solid_texture(colour)))
    return mesh, "one colour" if colours is not None else "no colours (grey)"


def matte(mesh):
    """Only the colours, as a matte surface: the joined mesh got an all-zero metallic-roughness texture (roughness 0,
    a mirror) and the page's 3D view drew Furia's colours washed out by reflections (Nov 29)."""
    material = getattr(mesh.visual, "material", None)
    if material is not None and hasattr(material, "metallicRoughnessTexture"):
        material.metallicRoughnessTexture = None
        material.metallicFactor = 0.0
        material.roughnessFactor = 1.0


STRAY = 10  # a part this many times bigger than the main part, or this many of its sizes away, is not the model's


def without_strays(meshes):
    """The parts that belong to the model: the main part (the one with the most faces) and what is near it and not far
    bigger. The Among Us upload came with arms, glasses and paper 13,000 to 48,000 units big and far away beside a
    body 350 tall (props its app hides): the model's size and the 3D view went by them (Nov 29). Returns (parts, left out)."""
    if len(meshes) < 2:
        return meshes, 0
    main = max(meshes, key=lambda m: len(m.faces))
    low, high = main.bounds
    size, centre = float(np.linalg.norm(high - low)), (low + high) / 2
    keep = [m for m in meshes if m is main or (float(np.linalg.norm(m.bounds[1] - m.bounds[0])) <= STRAY * size
                                               and float(np.linalg.norm(m.bounds.mean(0) - centre)) <= STRAY * size)]
    return keep, len(meshes) - len(keep)


def one_mesh(path, z_up=False):
    """Every mesh of the file in its place, textured, joined into one (their textures packed into one).
    Returns the mesh and notes on what was done."""
    import trimesh
    scene = trimesh.load(path, process=False)
    if isinstance(scene, trimesh.Trimesh):
        meshes = [scene]
    else:
        meshes = [scene.geometry[g].copy().apply_transform(t) for t, g in
                  ((scene.graph[n][0], scene.graph[n][1]) for n in scene.graph.nodes_geometry)]
        meshes = [m for m in meshes if isinstance(m, trimesh.Trimesh) and len(m.faces)]
    if not meshes:
        raise ValueError("there is no mesh with faces in the file")
    notes, kinds = [], []
    meshes, strays = without_strays(meshes)
    if strays:
        notes.append(f"{strays} stray part(s) left out (far bigger than the model, or far from it)")
    for k, m in enumerate(meshes):
        meshes[k], kind = textured(m)
        kinds.append(kind)
    for kind in sorted(set(kinds)):
        notes.append(f"{kinds.count(kind)} mesh(es): {kind}")
    mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    before = len(mesh.vertices)
    mesh.merge_vertices()  # a corner shared by faces is one vertex (Blender's export repeats it per face); UV seams stay
    if len(mesh.vertices) < before:
        notes.append(f"{before - len(mesh.vertices):,} repeated vertices merged")
    if len(meshes) > 1:
        notes.append(f"{len(meshes)} meshes joined into one, their textures packed into one")
    if z_up:  # Z up -> glTF's Y up
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        notes.append("turned from Z up to Y up")
    return mesh, notes


SIZE = 2.0  # the largest side of an imported model, in glTF units (the base bodies made here are 1 to 2 tall)


def placement(mesh):
    """Scale and move that put a model at the project's size: its largest side SIZE, centred, feet on the ground.
    An uploaded Among Us character was 66,433 units tall and 13,000 away from the middle: the page's 3D view showed
    nothing (Nov 29). Returns (scale, translation) for v' = scale * v + translation."""
    low, high = mesh.bounds
    scale = SIZE / float(max(high - low))
    centre = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    return scale, -scale * centre


def glb_placed(src, dst, scale, translation, z_up=False):
    """A copy of a .glb with one new top node that scales and moves the whole scene (its skeleton and animation stay
    as they are): what the page shows of a model with its own skeleton, at shape.glb's place."""
    import struct
    with open(src, "rb") as f:
        data = f.read()
    magic, version, _ = struct.unpack("<III", data[:12])
    length, kind = struct.unpack("<II", data[12:20])
    doc = json.loads(data[20:20 + length])
    rest = data[20 + length:]
    scene = doc.get("scene", 0)
    roots = doc["scenes"][scene]["nodes"]
    node = {"name": "placed", "children": list(roots), "scale": [scale] * 3, "translation": [float(t) for t in translation]}
    if z_up:  # Z up -> glTF's Y up, before the scale and move (a quaternion of -90 degrees about x)
        node["rotation"] = [-np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
    doc["nodes"].append(node)
    doc["scenes"][scene]["nodes"] = [len(doc["nodes"]) - 1]
    body = json.dumps(doc, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 4)
    out = struct.pack("<II", len(body), kind) + body + rest
    with open(dst, "wb") as f:
        f.write(struct.pack("<III", magic, version, 12 + len(out)) + out)


def mark_ready(base, source, rigged, how, notes=(), skeleton=None):
    """The meeting point of the scenario's two paths: base_3d/ready.json (both paths write it the same way)."""
    ready = {"source": source, "rigged": rigged, "how": how, "skeleton": skeleton, "notes": list(notes),
             "model": "shape.glb", "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(base, "ready.json"), "w") as out_:
        json.dump(ready, out_, indent=1)
    return ready


def rig(base, report=print):
    """1.9's rigging (the rig head) on base_3d/shape.glb, as make_model.py --rig does: base_3d/rig.npz, rig_rigged.glb."""
    done = subprocess.run([sys.executable, _paths.script("rig_from_glb.py"), os.path.join(base, "shape.glb"),
                           "--out", os.path.join(base, "rig")], capture_output=True, text=True)
    with open(os.path.join(base, "log_rig.txt"), "w") as log:
        log.write(done.stdout + done.stderr)
    if done.returncode or not os.path.isfile(os.path.join(base, "rig.npz")):
        raise RuntimeError("the rigging failed: see " + os.path.join(base, "log_rig.txt"))
    report("rigged by the rig head (1.9)")


def import_model(path, project, rig_it=True, z_up=False, report=print):
    """The user's model into <project>/base_3d/, rigged when it was not. Returns ready.json's content."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in FORMATS:
        raise ValueError(f"a 3D model is one of {', '.join(FORMATS)}")
    base = os.path.join(project, "base_3d")
    os.makedirs(base, exist_ok=True)
    kept = os.path.join(base, "uploaded" + (".glb" if ext == ".fbx" else ext))
    if ext == ".fbx":
        from_fbx(path, kept)
    elif os.path.abspath(path) != os.path.abspath(kept):
        shutil.copy(path, kept)
    rewritten = standard_materials(kept) if kept.endswith(".glb") else 0
    info = inspect(kept)
    with open(os.path.join(base, "uploaded.json"), "w") as out_:
        json.dump(info, out_, indent=1)
    report(f"{info['file']}: {info.get('meshes', 1)} mesh(es), " +
           (f"rigged ({info['joints']} joints)" if info["rigged"] else "not rigged"))
    source, dropped = kept, 0
    if info["rigged"] and kept.endswith(".glb"):  # skinned: its parts where the skeleton puts them, no outlines
        source, dropped = baked(kept, os.path.join(base, "baked.glb"))
    mesh, notes = one_mesh(source, z_up)
    if rewritten:
        notes.append(f"{rewritten} material(s) read from the old specular-glossiness form")
    if dropped:
        notes.append(f"{dropped} toon outline shell(s) left out")
    cleaned = dropped or any("stray part" in n for n in notes)
    scale, move = placement(mesh)
    if abs(scale - 1) > 0.01 or float(np.abs(move).max()) > 0.01 * SIZE:
        notes.append(f"brought to the project's size: x{scale:.3g}, centred, feet on the ground")
    mesh.apply_scale(scale)
    mesh.apply_translation(move)
    matte(mesh)
    mesh.export(os.path.join(base, "shape.glb"))
    notes.append(f"{len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")
    if info["rigged"]:  # yes: it goes on with its own skeleton (shown at shape.glb's place)
        placed = os.path.join(base, "uploaded_placed.glb")
        if cleaned and os.path.isfile(placed):
            os.remove(placed)  # an earlier import's copy (this one is not made: parts were left out)
        if kept.endswith(".glb") and not cleaned:  # parts left out: the page shows shape.glb, what is edited
            glb_placed(kept, placed, scale, move, z_up)
        return mark_ready(base, "uploaded", True, f"its own skeleton ({info['joints']} joints)", notes,
                          os.path.basename(placed) if os.path.isfile(placed) else "shape.glb")
    if not rig_it:
        return mark_ready(base, "uploaded", False, "not rigged (left so)", notes)
    rig(base, report)  # no: through the rigging
    return mark_ready(base, "uploaded", True, "rigged by the rig head (1.9)", notes, "rig_rigged.glb")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("model")
    p.add_argument("--project", required=True, help="the project's folder (base_3d/ goes in it)")
    p.add_argument("--no-rig", action="store_true", help="leave a model without a skeleton so")
    p.add_argument("--z-up", action="store_true", help="the model is Z up (turn it to glTF's Y up)")
    p.add_argument("--inspect", action="store_true", help="only say what is in the file")
    a = p.parse_args()
    if a.inspect:
        print(json.dumps(inspect(a.model), indent=1))
        return
    print(json.dumps(import_model(a.model, a.project, not a.no_rig, a.z_up), indent=1))


if __name__ == "__main__":
    main()
