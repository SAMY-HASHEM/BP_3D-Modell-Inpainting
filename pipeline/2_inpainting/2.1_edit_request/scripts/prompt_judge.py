"""Node 2.1's judge after the prompt: how many objects does the edit concern, so how many points and how many cubes?

The user, Nov 26: "the one after prompt to see how many objects, how many points, how many area boxes". Boots are two
objects (two legs): two points, two cubes. A hat is one. The vision AI (Qwen3-VL) sees a photo of the model and the
request and answers; without it a word list decides (boots, gloves, earrings ... are pairs).

    python pipeline/2_inpainting/2.1_edit_request/scripts/prompt_judge.py <edit folder> [--no-ai]

Writes prompt_judge.json:
    objects    how many objects (= points = cubes)
    find       the words that find the part on the model now (the feet, when boots are wanted on bare feet)
    new        the words that find the new thing on the expected photo (boots)
    kind       "change" (the part is there and becomes something else) or "add" (it is not there yet, or worn onto
               the body: a hat on the head; then the body stays and only the space around it is made new)
    side       the side that shows it best (front, back, left, right): the expected photo (2.2c) is taken from there
    clear      whether the request can be done as it is; question: what to ask the user if not
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import re
import time

PAIRS = ("boots", "boot", "shoes", "shoe", "sneakers", "sandals", "socks", "gloves", "glove", "gauntlets", "hands",
         "feet", "earrings", "ears", "eyes", "sleeves", "bracers", "bracelets", "pauldrons", "shoulder pads", "greaves",
         "horns", "wings", "legs", "arms")
BODY = ("head", "face", "neck", "hands", "hand", "feet", "foot", "arms", "arm", "legs", "leg", "torso", "chest",
        "shoulders", "shoulder", "ears", "ear", "back", "waist", "hips", "knees", "wrists", "ankles", "body")
FILLER = {"the", "a", "an", "his", "her", "its", "their", "my", "in", "on", "of", "at", "left", "right", "both", "two",
          "and", "with", "from"}
QUESTION = """The photo shows a 3D figure. The user wants to edit it:
  the part: "{part}"
  it should become: "{change}"
Count the separate objects this edit makes or changes on the figure: two boots are 2 (one on each leg), a pair of
gloves 2, a hat 1, a belt 1, a pair of wings 2, two earrings 2. Each object gets its own point and its own box.
Also say: the words that find the part on the figure as it is now (if the boots are not there yet, the feet), the
words that find the new thing once it is made (boots), whether the part is there now ("change") or must be added
("add"), which side of the figure shows it best ("front", "back", "left" or "right": a backpack the back), whether
the request is clear enough to do (if not, the one question to ask the user), and whether it needs an arm or a leg
moved into another position ("new_pose": a sword pointing up or arms crossed need it; a hand holding a knife, boots or
a hat don't). If it does, "keep_pose_words": the same wish changed so that the arms and legs stay where they are
now: what is held hangs with the hand (a sword pointing up -> "a short steel sword held in the hanging hand, its blade
pointing down"), never "without moving the arm" (the picture model moves it anyway).
Answer only with JSON, no other text:
{{"objects": 2, "find": "feet", "new": "boots", "kind": "change", "side": "front", "clear": true, "question": "", "new_pose": false, "keep_pose_words": "", "why": "a few words"}}"""


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


def by_words(part, change):
    """Without the AI: a pair word in the part or the change makes two objects."""
    text = " " + re.sub(r"[^a-z ]", " ", f"{part} {change}".lower()) + " "
    pair = next((w for w in PAIRS if f" {w} " in text), None)
    new = re.sub(r"^(a|an|the|some|two|2)\s+", "", change.strip().lower()).split(",")[0]
    return {"objects": 2 if pair else 1, "find": part, "new": new[:60] or part, "kind": "change", "side": "front", "clear": True,
            "question": "", "why": f"the word '{pair}' is a pair" if pair else "one object", "by": "words"}


def photo(model_path, size=640):
    from views12 import photograph
    pictures, _ = photograph(model_path, [(0, 0)], size, colours=True)
    return pictures[0]


def judge(folder, ai=True, report=print):
    request = read_json(os.path.join(folder, "request.json"))
    part, change = request["part"], request["change"]
    words = by_words(part, change)
    answer = {}
    if ai:
        try:
            import torch
            import organise_pictures as vision
            picture = photo(request["model"])
            model, processor = vision.load(vision.MODELS[0], cpu=False)
            answer, _ = vision.ask(model, processor, [picture], QUESTION.format(part=part, change=change), 300)
            del model, processor
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001 (no vision AI: the words decide)
            answer = {"error": f"{type(e).__name__}: {e}"[:200]}
    good = isinstance(answer.get("objects"), int) and 1 <= answer["objects"] <= 8
    result = {**words, **({k: answer[k] for k in ("objects", "find", "new", "kind", "side", "clear", "question", "why",
                                                  "new_pose", "keep_pose_words")
                           if k in answer and answer[k] not in (None, "")} if good else {}),
              "by": "the vision AI" if good else "words", **({"ai_error": answer["error"]} if "error" in answer else {})}
    if good and answer["objects"] != words["objects"]:
        result["words_said"] = words["objects"]
    words_of = lambda s: set(re.sub(r"[^a-z ]", " ", str(s).lower()).split())
    found = words_of(result["find"]) - FILLER
    if found and found <= set(BODY) and not words_of(result["new"]) & set(BODY):
        result["kind"] = "add"  # something worn onto the body (a hat on the head, boots on the feet): the body stays
        # (the AI called the hat a change that "replaces the head", Nov 26). Only when the part IS a body part: "toast
        # in his left hand" -> knife is a change (it was made "put a knife on the toast", Dec 7)
    if request.get("kind") in ("change", "add"):  # the user said it in the Studio's node 2: that wins
        result["kind"], result["kind_by"] = request["kind"], "you"
    if (words_of(result["find"]) | words_of(result["new"])) & {"back", "backpack", "cape", "cloak", "quiver", "wings"}:
        result["side"] = "back"  # seen from the back (the AI said front for a backpack: it was painted on the chest, Nov 26)
    if result.get("new_pose") is True and result.get("clear", True):  # masking can't move an arm: ask first, with
        # a wording that keeps the pose (the night's sword pointing up: the arm was raised on the photo, nothing made)
        better = str(result.get("keep_pose_words") or "").strip()
        result["clear"] = False
        result["question"] = ("This needs an arm or a leg in another position, which an edit by masking can't make"
                              + (f": shall it be \"{better}\" instead?" if better else ": can it keep the pose?"))
    result["points"] = result["boxes"] = result["objects"]
    result["verdict"] = "ok" if result.get("clear", True) else "ask"
    result["say"] = (f"{result['objects']} object(s): {result['objects']} point(s), {result['objects']} cube(s); "
                     f"find '{result['find']}' now, '{result['new']}' on the expected photo ({result['kind']})"
                     if result["verdict"] == "ok" else f"not clear yet: {result.get('question') or 'say it differently'}")
    result["made"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(os.path.join(folder, "prompt_judge.json"), result)
    report("2.1 prompt judge: " + result["say"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="the edit's folder (request.json)")
    p.add_argument("--no-ai", action="store_true")
    a = p.parse_args()
    print(json.dumps(judge(a.folder, not a.no_ai), indent=1))


if __name__ == "__main__":
    main()
