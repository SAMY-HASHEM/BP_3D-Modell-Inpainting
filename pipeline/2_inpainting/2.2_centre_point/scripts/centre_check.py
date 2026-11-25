"""Node 2.2's judge: can the centre point be trusted, or should the user look at it (or put it by hand)? Measured.

    python pipeline/2_inpainting/2.2_centre_point/scripts/centre_check.py <edit folder>

Verdict "ok", "look" (show the user the point and the box first) or "redo" (other words, or the point by hand).
    not found     neither the photos nor the skeleton know the words
    skeleton      not seen in the photos: the skeleton's region was taken (right for a part to add, a hat on a bald
                  head; the user checks where it sits)
    few photos    seen in fewer than 3 of the 12 photos: maybe something else was taken for it
    the whole model  the part is most of the model: the words named the whole thing
    many places   found in more than 2 separate pieces (two boots are fine)
A point the user moved is theirs: ok.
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


WHOLE = 0.5  # share of the model's surface inside the part's voxels


def check(result, share=None):
    """result: centre.json's content. share: how much of the model's surface lies in the part (surface_share)."""
    findings = []
    if result.get("moved"):
        return {"verdict": "ok", "findings": [{"level": "ok", "what": "moved", "say": "the point was put by the user"}]}
    how = result.get("how")
    if how == "none":
        findings.append(("redo", "not found", f"'{result['words']}' was not found: other words (in English), or put "
                         "the point by hand"))
    elif how == "skeleton":
        findings.append(("look", "skeleton", f"not seen in the photos: the skeleton's {result.get('region')} was taken "
                         "(a part to add goes there); check the point"))
    elif result.get("found_in", 0) < 3:
        findings.append(("look", "few photos", f"seen in only {result.get('found_in')} of {result.get('of', 12)} photos"))
    if share is not None and share > WHOLE:
        findings.append(("redo", "the whole model", f"the part is {share:.0%} of the model's surface: "
                         "name the part more exactly"))
    if result.get("pieces", 0) > 2:
        findings.append(("look", "many places", f"found in {result['pieces']} places: is each one the part?"))
    verdict = "redo" if any(f[0] == "redo" for f in findings) else "look" if findings else "ok"
    return {"verdict": verdict, "findings": [{"level": a, "what": b, "say": c} for a, b, c in findings]}


def surface_share(model_path, part_points):
    """The share of the model's surface (its vertices) that lies in the part's voxels: boots about a tenth, the whole
    figure nearly all of it."""
    import numpy as np
    import cube_area
    vertices, _ = cube_area.load(model_path)
    place = cube_area.Placement(vertices)
    part = np.zeros((cube_area.GRID,) * 3, bool)
    cells, ok = place.voxels(part_points)
    part[tuple(cells[ok].T)] = True
    cells, ok = place.voxels(vertices)
    return float(part[tuple(cells[ok].T)].mean())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="the edit's folder (centre.json)")
    p.add_argument("--model", help="the model, for 'the whole model'")
    a = p.parse_args()
    result = read_json(os.path.join(a.folder, "centre.json"))
    part = os.path.join(a.folder, "part_points.npy")
    share = None
    if a.model and os.path.isfile(part):
        import numpy as np
        share = surface_share(a.model, np.load(part))
    print(json.dumps({**check(result, share), "surface_share": None if share is None else round(share, 3)}, indent=1))


if __name__ == "__main__":
    main()
