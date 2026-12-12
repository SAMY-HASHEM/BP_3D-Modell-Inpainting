"""Node 2.0's judge: is <project>/base_3d/ ready for inpainting (the meeting point of both paths)? Measured.

    python pipeline/2_inpainting/2.0_import/scripts/import_check.py <project folder>

Verdict "ok", "look" or "redo":
    no model        shape.glb is missing or has no faces
    not one mesh    inpaint.py takes exactly one textured mesh
    no texture      the mesh has no base colour texture (inpaint.py reads its colours from it)
    not rigged      the scenario rigs every model before inpainting (body sections and the centre point's fallback
                    need the skeleton); a model left unrigged still works with the cube
    coarse          fewer than 20,000 faces: TRELLIS.2 reads it in again at 1024; a coarse model keeps its facets
    grey            it came without colours: the new parts get colours, the old stay grey
    size            not about 2 units across, centred and on the ground (an upload 66,433 units tall was not seen in
                    the page's 3D view, Nov 29; the import now brings every model there)
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


COARSE = 20_000


def check(project):
    import trimesh
    base = os.path.join(project, "base_3d")
    findings = []
    path = os.path.join(base, "shape.glb")
    ready = read_json(os.path.join(base, "ready.json")) if os.path.isfile(os.path.join(base, "ready.json")) else {}
    if not os.path.isfile(path):
        findings.append(("redo", "no model", "base_3d/shape.glb is missing"))
    else:
        scene = trimesh.load(path, process=False)
        meshes = [scene] if isinstance(scene, trimesh.Trimesh) else list(scene.geometry.values())
        faces = sum(len(m.faces) for m in meshes)
        if not faces:
            findings.append(("redo", "no model", "the model has no faces"))
        if len(meshes) != 1:
            findings.append(("redo", "not one mesh", f"{len(meshes)} meshes: inpaint.py takes one"))
        elif getattr(getattr(meshes[0].visual, "material", None), "baseColorTexture", None) is None:
            findings.append(("redo", "no texture", "the mesh has no base colour texture"))
        if 0 < faces < COARSE:
            findings.append(("look", "coarse", f"only {faces:,} faces: it keeps its facets"))
        if faces:  # the project's size, centred, on the ground (import_model.placement): else the 3D view shows nothing
            low, high = scene.bounds
            side = float(max(high - low))
            middle = [(low[0] + high[0]) / 2, (low[2] + high[2]) / 2]
            if not 0.5 <= side <= 5 or max(abs(m) for m in middle) > 0.25 * side or abs(low[1]) > 0.05 * side:
                findings.append(("redo", "size", f"{side:.3g} units across, its middle at {middle[0]:.3g}, {middle[1]:.3g}: "
                                                 "not at the project's size and place (about 2, centred, on the ground)"))
    if not ready.get("rigged"):
        findings.append(("look", "not rigged", "no skeleton: the cube works, body sections do not"))
    if any("no colours" in n for n in ready.get("notes", [])):
        findings.append(("look", "grey", "it came without colours"))
    verdict = "redo" if any(f[0] == "redo" for f in findings) else "look" if findings else "ok"
    return {"verdict": verdict, "rigged": ready.get("rigged"), "how": ready.get("how"),
            "findings": [{"level": a, "what": b, "say": c} for a, b, c in findings]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("project")
    print(json.dumps(check(p.parse_args().project), indent=1))


if __name__ == "__main__":
    main()
