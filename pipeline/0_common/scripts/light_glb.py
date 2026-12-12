"""A light copy of a 3D model, only for looking at it in the Studio's 3D view (Samy, Dec 12: "the viewer so lagging").

A VoxHammer result is 0.4 to 0.9 million faces and 20 to 31 MB with a 4096 x 2048 texture; two side by side made the
browser lag (and short of graphics memory it may drop a texture: the model white). The light copy is decimated to
about FACES faces (Blender's Decimate keeps the texture coordinates, so the colours stay) with its textures at most
TEXTURE pixels, as WebP. The full model stays for everything that counts: VoxHammer, the judges, the brush (the paint
is kept as 3D points), downloads. A model with a skeleton is left alone (its skin weights would not survive).

    python pipeline/0_common/scripts/light_glb.py <model.glb> <light.glb> [faces] [texture]
Exit code 0: made; 3: not needed or not possible (small already, or a skeleton): use the model itself.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
PROJECT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
BLENDER = os.environ.get("BLENDER") or os.path.join(PROJECT, "blender", "blender")
FACES, TEXTURE = 150_000, 2048
SKIP = 3


def make(src, dst, faces=FACES, texture=TEXTURE, timeout=600):
    """Runs Blender on this file; True when dst was made, False when the model itself should be shown."""
    tmp = dst + ".tmp.glb"
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "-noaudio", "--python", os.path.realpath(__file__), "--",
                        src, tmp, str(faces), str(texture)], capture_output=True, text=True, timeout=timeout)
    if r.returncode == 0 and os.path.isfile(tmp):
        os.replace(tmp, dst)
        return True
    if os.path.isfile(tmp):
        os.remove(tmp)
    if r.returncode != SKIP:
        sys.stderr.write((r.stdout or "")[-1500:] + (r.stderr or "")[-1500:])
    return False


def all_textures_whole(path):
    """Every texture of the .glb has its picture (directly or through EXT_texture_webp)."""
    import json
    import struct
    with open(path, "rb") as f:
        head = f.read(20)
        doc = json.loads(f.read(struct.unpack("<I", head[12:16])[0]))
    return all("source" in t or "source" in t.get("extensions", {}).get("EXT_texture_webp", {}) for t in doc.get("textures", []))


def in_blender(src, dst, faces, texture):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if any(o.type == "ARMATURE" for o in bpy.context.scene.objects) or any(o.find_armature() for o in objects):
        print("light_glb: a skeleton: the model itself"); sys.exit(SKIP)
    total = sum(len(o.data.polygons) for o in objects)
    big_texture = any(max(i.size) > texture for i in bpy.data.images if i.size[0])
    if total <= faces * 1.2 and not big_texture:
        print(f"light_glb: {total} faces, small already"); sys.exit(SKIP)
    if total > faces:
        for o in objects:
            m = o.modifiers.new("light", "DECIMATE")
            m.decimate_type = "COLLAPSE"
            m.ratio = faces / total
            m.use_collapse_triangulate = True
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.modifier_apply(modifier=m.name)
    for image in bpy.data.images:
        w, h = image.size
        if w and max(w, h) > texture:
            f = texture / max(w, h)
            image.scale(max(1, round(w * f)), max(1, round(h * f)))
    for image_format in ("WEBP", "AUTO"):  # WebP is far smaller, but Blender drops a grayscale image (the uploaded
        # robot's glow map, Dec 12): a texture left without its picture, which the browser cannot load; then as they were
        bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_image_format=image_format, export_apply=True,
                                  export_animations=False, export_skins=False, export_morph=False,
                                  export_normals=False)  # as the generated models: normals split every vertex (3x the size)
        if all_textures_whole(dst):
            break
    else:
        print("light_glb: a texture lost its picture"); sys.exit(SKIP)
    print(f"light_glb: {total} -> {sum(len(o.data.polygons) for o in objects)} faces")


if __name__ == "__main__":
    if "--" in sys.argv:  # inside Blender
        a = sys.argv[sys.argv.index("--") + 1:]
        in_blender(a[0], a[1], int(a[2]), int(a[3]))
    else:
        a = sys.argv[1:]
        ok = make(a[0], a[1], int(a[2]) if len(a) > 2 else FACES, int(a[3]) if len(a) > 3 else TEXTURE)
        print("made" if ok else "not needed: show the model itself")
        sys.exit(0 if ok else SKIP)
