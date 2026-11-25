"""The pipeline as a graph of nodes: one description, shown in Blender (a Geometry Nodes tree) and on the Inpainting page page
(developer mode, the "Dev" button). Every node holds its script, the script's address in the project, what it does and
the day the script was last changed (git).

    python pipeline/5_front_ends/scripts/pipeline_graph.py                        # playground/outputs/pipeline.json (what the page reads)
    blender -b --python pipeline/5_front_ends/scripts/pipeline_graph.py -- --blend playground/outputs/pipeline_nodes.blend

In Blender: open the file, the Geometry Nodes editor shows the tree "Inpainting"; select the node "Model generation" and
press Tab to go inside its pipeline (Tab again to come out). Each step is a node in a frame; the frame shows its script,
address, description and last change, and the node's own properties (sidebar, N) hold the same.
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import json
import os
import subprocess
import sys

PROJECT = _paths.PROJECT

# the groups and their steps, in the order they run (the gunner and the mushroom, Nov 25)
PIPELINE = [
    {"name": "Model generation", "description": "One or more pictures of a character become a rigged 3D model built "
     "from the inside to the outside, object by object; the colours come last.",
     "steps": [
         {"name": "Upload", "script": "pipeline/5_front_ends/scripts/inpainting_page.py", "call": "new_project / picture_steps.new",
          "description": "The character's pictures (front, back, more views) into a new project on the Inpainting page page."},
         {"name": "A-pose", "script": "scripts/pipeline/picture_steps.py", "call": "apose",
          "description": "The character alone in a wide A-pose, front and back, without lamp light; the back made with "
                         "the front as reference and checked to keep its pose (outline match)."},
         {"name": "Picture generation", "script": "pipeline/1_model_generation/1.0_pictures/scripts/picture_generation.py",
          "call": "generate(picture, command)", "folder": "pipeline/1_model_generation/1.0_pictures",
          "description": "A picture and a command in, the picture made from them out: Qwen-Image-Edit 2511 (local, "
                         "ComfyUI), cut to the figure's shape, then Real-ESRGAN to 2048. Its scripts and models are in "
                         "its node folder."},
         {"name": "Base body", "script": "scripts/pipeline/picture_steps.py", "call": "base / bare",
          "description": "The character undressed to its own bare body (its own proportions, also a toy figure's), "
                         "then grey clay; front and back."},
         {"name": "Side views", "script": "scripts/pipeline/picture_steps.py", "call": "sides",
          "description": "The A-pose and the base body from the side (its left), head and feet at the front's height: "
                         "forward and backward."},
         {"name": "Base 3D", "script": "pipeline/1_model_generation/scripts/make_model.py", "call": "--pictures front side back",
          "description": "TRELLIS.2 multi-diffusion from the base body's front, side and back at 1536 "
                         "(pipeline/1_model_generation/1.4_shape/scripts/multi_image.py)."},
         {"name": "Rig", "script": "pipeline/1_model_generation/1.9_rig/scripts/rig_from_glb.py", "call": "rig head",
          "description": "22 body bones and 30 finger bones from the rig head on TRELLIS.2's latent; every point "
                         "weighted to its bones."},
         {"name": "12 views", "script": "scripts/pipeline/picture_steps.py", "call": "photograph / TWELVE",
          "description": "Photos of the current model (not generated): 4 level, 4 from 45 degrees above, 4 from 45 "
                         "degrees below; every camera known exactly."},
         {"name": "Object reference", "script": "pipeline/5_front_ends/scripts/inpainting_auto.py", "call": "object_reference",
          "description": "The object's own area cut from the A-pose through the skeleton: what the picture model "
                         "copies the object's design from."},
         {"name": "Put on", "script": "pipeline/5_front_ends/scripts/inpainting_auto.py", "call": "DRESS",
          "description": "The object put on the photos (generated), copying the reference's design and proportions."},
         {"name": "Line up", "script": "scripts/pipeline/picture_steps.py", "call": "line_up",
          "description": "Each after picture moved and scaled onto its before by the outline (BiRefNet): the picture "
                         "model shifts and stretches."},
         {"name": "Green marking", "script": "scripts/pipeline/picture_steps.py", "call": "marked / green_mask",
          "description": "The picture model paints the object flat green in each view: the 2D mask, without light or "
                         "shadow."},
         {"name": "Voxel mask", "script": "scripts/pipeline/picture_steps.py",
          "call": "voxel_mask_from_views / section_mask",
          "description": "On TRELLIS.2's 64^3 grid: each view votes for the voxels it sees; whole smooth sections by "
                         "the skeleton (vest, leg columns), filled solid."},
         {"name": "Mask in Blender", "script": "scripts/pipeline/picture_steps.py", "call": "mask_glb",
          "description": "The mask as a Blender file: body remade (red), kept (grey), the voxels; on Sciebo."},
         {"name": "VoxHammer", "script": "pipeline/3_inversion_generation/3.2_inversion/scripts/inpaint.py", "call": "--method inversion --free / --keep-structure",
          "description": "The model read back into TRELLIS.2's latents, inverted (pipeline/3_inversion_generation/3.2_inversion/scripts/inversion.py), the "
                         "mask made new with key-value injection; a free zone of empty space to grow into, or the "
                         "body's structure kept for tight objects."},
         {"name": "Checks", "script": "scripts/pipeline/picture_steps.py", "call": "size_check / changed share",
          "description": "Did the masked place really change, did the model grow (the head swam in the bodysuit)? "
                         "Else another seed, or the original back."},
         {"name": "Renders", "script": "pipeline/4_judge/scripts/clay_views.py", "call": "front, side, back",
          "description": "Blender pictures of every step's model for the chat and Sciebo."},
         {"name": "Colours", "script": "pipeline/1_model_generation/1.7_colours/scripts/albedo.py", "call": "albedo / paint",
          "description": "At the very end: the light taken out of the pictures (colour / clay shading), painted onto "
                         "the finished shapes from all sides (pipeline/1_model_generation/1.7_colours/scripts/paint_views.py)."},
         {"name": "Inpainting page", "script": "pipeline/5_front_ends/web/inpainting.html", "call": "3D view, chat, Dev",
          "description": "The chat with every step, the 3D view (parts, skeleton, one by one), developer mode."},
     ]},
]


def last_change(path):
    """The day the file was last committed (git), else its file date."""
    try:
        day = subprocess.run(["git", "-C", PROJECT, "log", "-1", "--format=%cs", "--", path],
                             capture_output=True, text=True).stdout.strip()
        if day:
            return day
    except OSError:
        pass
    full = os.path.join(PROJECT, path)
    if os.path.exists(full):
        import time
        return time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(full)))
    return "?"


def graph():
    """The pipeline with every step's address checked and its last change filled in."""
    out = []
    for group in PIPELINE:
        steps = [{**s, "address": s["script"], "exists": os.path.exists(os.path.join(PROJECT, s["script"])),
                  "modified": last_change(s["script"])} for s in group["steps"]]
        out.append({**group, "steps": steps, "modified": max(s["modified"] for s in steps)})
    return out


def blend(path):
    """The graph as Geometry Nodes in Blender: the tree "Inpainting" with a group node per group; inside a group, its steps
    as group nodes in a chain, each in a frame whose text shows its script, address, description and last change."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    def geometry_group(name):
        g = bpy.data.node_groups.new(name, "GeometryNodeTree")
        g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        return g
    top = geometry_group("Inpainting")
    t_in, t_out = top.nodes.new("NodeGroupInput"), top.nodes.new("NodeGroupOutput")
    t_in.location, t_out.location = (-400, 0), (600, 0)
    prev = t_in
    for gi, group in enumerate(graph()):
        inner = geometry_group(group["name"])
        g_in, g_out = inner.nodes.new("NodeGroupInput"), inner.nodes.new("NodeGroupOutput")
        g_in.location = (-400, 0)
        last = g_in
        for k, step in enumerate(group["steps"]):
            sub = geometry_group(f"{k + 1:02d} {step['name']}")
            a, b = sub.nodes.new("NodeGroupInput"), sub.nodes.new("NodeGroupOutput")
            b.location = (300, 0)
            sub.links.new(a.outputs[0], b.inputs[0])
            sub["script"], sub["address"] = step["script"], step["address"]
            sub["description"], sub["modified"] = step["description"], step["modified"]
            node = inner.nodes.new("GeometryNodeGroup")
            node.node_tree = sub
            node.label = f"{k + 1:02d} {step['name']}"
            node.width = 220
            col, row = k % 6, k // 6
            node.location = (col * 520, -row * 520)
            for key in ("script", "address", "description", "modified", "call"):
                node[key] = step[key]
            text = bpy.data.texts.new(f"{k + 1:02d} {step['name']}")
            text.write(f"{step['name']}\n\nscript: {os.path.basename(step['script'])}\naddress: {step['address']}\n"
                       f"call: {step['call']}\nlast change: {step['modified']}\n\n{step['description']}\n")
            frame = inner.nodes.new("NodeFrame")
            frame.label = f"{k + 1:02d} {step['name']}  ({step['modified']})"
            frame.text = text
            frame.shrink = False
            frame.width, frame.height = 480, 440
            frame.location = (node.location.x - 20, node.location.y + 60)
            node.parent = frame
            inner.links.new(last.outputs[0], node.inputs[0])
            last = node
        g_out.location = (6 * 520, 0)
        inner.links.new(last.outputs[0], g_out.inputs[0])
        inner["description"], inner["modified"] = group["description"], group["modified"]
        gnode = top.nodes.new("GeometryNodeGroup")
        gnode.node_tree = inner
        gnode.label = group["name"]
        gnode.width = 260
        gnode.location = (gi * 400, 0)
        gnode["description"], gnode["modified"] = group["description"], group["modified"]
        top.links.new(prev.outputs[0], gnode.inputs[0])
        prev = gnode
    top.links.new(prev.outputs[0], t_out.inputs[0])
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.active_object
    cube.name = "Inpainting pipeline (open the Geometry Nodes editor)"
    mod = cube.modifiers.new("Inpainting", "NODES")
    mod.node_group = top
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(path))
    print("wrote", path)


if __name__ == "__main__":
    if "--" in sys.argv and "--blend" in sys.argv:
        blend(sys.argv[sys.argv.index("--blend") + 1])
    else:
        out = os.path.join(PROJECT, "playground", "outputs", "pipeline.json")
        json.dump(graph(), open(out, "w"), indent=1)
        print("wrote", out)
