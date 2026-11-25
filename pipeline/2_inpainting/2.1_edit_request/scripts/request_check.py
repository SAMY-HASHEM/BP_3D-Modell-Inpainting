"""Node 2.1's judge: is the request clear enough for the AI? Measured, no AI.

    python pipeline/2_inpainting/2.1_edit_request/scripts/request_check.py <edit folder>

Verdict "ok", "look" or "redo":
    no part / no change   one of the two is empty
    not English           the part's words are found by Grounding DINO, which reads English
    long part             the part is said in many words: a short name is found best ("boots", not a sentence)
    small picture         the part's picture is under 256 pixels: its design can hardly be copied
    no model              there is no model to edit (make one first, or upload one)
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os

LONG = 5  # words


def check(request, folder=None):
    findings = []
    part, change = (request.get("part") or "").strip(), (request.get("change") or "").strip()
    if not part:
        findings.append(("redo", "no part", "say which part to edit"))
    if not change:
        findings.append(("redo", "no change", "say what the part should become"))
    if part and not part.isascii():
        findings.append(("look", "not English", "the part is found by its English name (Grounding DINO reads English)"))
    if len(part.split()) > LONG:
        findings.append(("look", "long part", "a short name is found best: 'boots', 'the hat'"))
    if request.get("picture") and folder:
        from PIL import Image
        with Image.open(os.path.join(folder, request["picture"])) as image:
            if min(image.size) < 256:
                findings.append(("look", "small picture", f"the part's picture is {image.size[0]} x {image.size[1]}"))
    if not os.path.isfile(request.get("model") or ""):
        findings.append(("redo", "no model", "there is no model to edit"))
    verdict = "redo" if any(f[0] == "redo" for f in findings) else "look" if findings else "ok"
    return {"verdict": verdict, "findings": [{"level": a, "what": b, "say": c} for a, b, c in findings]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="the edit's folder (request.json)")
    folder = p.parse_args().folder
    with open(os.path.join(folder, "request.json"), encoding="utf-8") as f:
        print(json.dumps(check(json.load(f), folder), indent=1))


if __name__ == "__main__":
    main()
