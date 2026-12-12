"""The Inpainting page's web page: a character picture sliced into parts that are each made alone, seen as it grows.

Two halves (swappable): left the Inpainting page (the source picture, the locked settings, the inpainting prompt, and the parts
in order, the centre always first, each with its prompt and its two reference pictures, coloured and grey), right the
3D environment (every part's model shown live as soon as it is there, each one on or off).

A project is a folder playground/outputs/inpainting/<name>/ with its plan, inpainting.json, and per part parts/<id>/:
colour.png (the coloured reference), grey.png (the same as grey clay), model.glb (the part in 3D). The page asks
every two seconds and loads what is new, so a part made by a script (or by hand) appears by itself.

    python pipeline/5_front_ends/scripts/inpainting_page.py            # then open http://127.0.0.1:8780
    on the uni server, as a website of its own (as ComfyUI on :8189; the chair's advice, Dec 1):
        python pipeline/5_front_ends/scripts/inpainting_page.py --host 0.0.0.0 --accounts   # http://nc.hcigroup.de:8780/
      log in with an account of accounts.py (python pipeline/5_front_ends/scripts/accounts.py add <name>)
    or through JupyterHub: https://nc.hcigroup.de/user/<your name>/proxy/8780/ (JupyterHub's login; jupyter-server-proxy)
    or from your PC: ssh -L 8780:127.0.0.1:8780 <server>, then http://127.0.0.1:8780

Every address in the page is relative, so it works behind such a path too.

Only on this computer (127.0.0.1): it can change the plans.
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import base64
import json
import re
import mimetypes
import os
import sys
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROJECT = _paths.PROJECT
PAGE = os.path.join(PROJECT, "pipeline", "5_front_ends", "web", "inpainting.html")
ROOT = os.path.join(PROJECT, "playground", "outputs", "inpainting")
FILES = ("colour.png", "grey.png", "colour_back_clear.png", "grey_back_clear.png", "model.glb")  # what a part can have
EDITABLE = ("prompt", "grey_prompt", "what", "name")  # what the page may change in a part


def plan_path(name):
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"no project {name!r}")
    path = os.path.join(ROOT, name, "inpainting.json")
    if not os.path.isfile(path):
        raise ValueError(f"no project {name!r}")
    return path


def projects():
    if not os.path.isdir(ROOT):
        return []
    return sorted(n for n in os.listdir(ROOT) if not n.startswith(".") and os.path.isfile(os.path.join(ROOT, n, "inpainting.json")))


class _Lock:
    """One writer at a time for the plans and the chats, across threads and across programs (the page server and
    the worker both write a chat: a file lock, playground/outputs/inpainting/.lock)."""
    def __init__(self):
        self.thread = threading.RLock()
        self.depth = 0

    def __enter__(self):
        import fcntl
        self.thread.acquire()
        if self.depth == 0:
            os.makedirs(ROOT, exist_ok=True)
            self.file = open(os.path.join(ROOT, ".lock"), "w")
            fcntl.flock(self.file, fcntl.LOCK_EX)
        self.depth += 1

    def __exit__(self, *exc):
        import fcntl
        self.depth -= 1
        if self.depth == 0:
            fcntl.flock(self.file, fcntl.LOCK_UN)
            self.file.close()
        self.thread.release()


LOCK = _Lock()
ACTIONS = {"make_pictures": "Make it", "remake_pictures": "Make it again", "make_3d": "Good, make it 3D",
           "skip": "Skip this part", "replan": "Plan the parts again", "restart": "Start again from step 1",
           "make_back": "Make the back view"}


def chat_path(name):
    return os.path.join(os.path.dirname(plan_path(name)), "chat.json")


def save(path, data):
    with open(path + ".tmp", "w") as f:  # closed (and so written out) before it takes the old file's place
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)  # whole or not at all


def step_message(plan, index):
    part = plan["parts"][index]
    return {"who": "inpainting", "part": part["id"], "kind": "step",
            "text": f"Step {index + 1} of {len(plan['parts'])}: **{part['name']}**\n{part.get('what', '')}\n\n"
                    + ("This is the prompt I'll give the image model. Change it below if you want, then press Make it."
                       if part.get("kind") != "piece" else "I cut it out of the A-pose picture and let the image model "
                       "complete only what was hidden. The prompt is below; press Make it."),
            "buttons": ["make_pictures", "skip"]}


def new_chat(name, plan):
    if plan.get("test"):  # a night test (night_tests.py): its first message says which
        return {"messages": [{"who": "inpainting", "text": f"A test project: **{name}**. Its edits, step by step and judge by judge, follow."}],
                "step": 0, "announced": {}, "planned": True}
    if plan.get("start") == "model":  # the scenario's second choice: an own 3D model, inpainted right away
        return {"messages": [{"who": "inpainting", "text": f"A new project from your own 3D model: **{name}**.\nI'm importing "
                              "it now; when it is ready you choose the parts to edit, one at a time."}],
                "step": 0, "announced": {}, "planned": True}
    if not plan.get("sources") and not plan.get("source"):
        return {"messages": [{"who": "inpainting", "text": f"A new character: **{name}**.\nSend me one or more pictures of "
                              "it with the picture button below (or drop or paste them here). Front, back, coloured or grey: all help. "
                              "Write anything I should know with them."}],
                "step": 0, "announced": {}, "planned": False}
    if not plan["parts"]:
        n = len(plan.get("sources") or [1])
        return {"messages": [{"who": "inpainting", "image": "sources",
                              "text": f"Got your {n} picture{'s' if n > 1 else ''}. I'm looking at "
                                      f"{'them' if n > 1 else 'it'} to plan the parts (about a minute)…",
                              "kind": "working", "part": "_plan"}],
                "step": 0, "announced": {}, "planned": False}
    return {**planned_messages(name, plan), "step": 0, "announced": {}, "planned": True}


def planned_messages(name, plan):
    names = ", ".join(p["name"] for p in plan["parts"])
    L = plan.get("locked", {})
    who = f" ({plan['character']})" if plan.get("character") else ""
    first = {"who": "inpainting", "image": "source",
             "text": f"Here is {name}{who}. I'll slice this character into {len(plan['parts'])} parts, and we make them "
                     f"together, one at a time: {names}.\n\nLocked for every picture: {L.get('pose', '')}, "
                     f"{L.get('size', '')}, {L.get('background', '')} background. Each part gets a coloured "
                     "picture and the same as grey clay, then its 3D model, shown on the right."}
    return {"messages": [first, step_message(plan, 0)]}


def load_chat(name, plan):
    path = chat_path(name)
    chat = json.load(open(path)) if os.path.isfile(path) else new_chat(name, plan)
    chat.setdefault("planned", bool(plan["parts"]))
    for i, m in enumerate(chat["messages"]):
        m.setdefault("n", i)
    return chat


def follow(name, plan, chat):
    """The Inpainting page's own messages: a part's pictures or model just appeared, then the next step."""
    changed = False
    if not chat["planned"] and plan["parts"]:  # the plan has just been made
        chat["planned"] = True
        chat["messages"].extend(planned_messages(name, plan)["messages"])
        return True
    for index, part in enumerate(plan["parts"]):
        seen = chat["announced"].setdefault(part["id"], {})
        files = part["files"]
        stamp = {k: v.split("?t=")[-1] for k, v in files.items()}
        if "colour" in files and seen.get("colour") != stamp["colour"]:
            seen["colour"] = stamp["colour"]; changed = True
            # the step's picture gets a number in the chat too (#N), so it can be named and started from
            clear = os.path.join(ROOT, name, "parts", part["id"], "colour_clear.png")
            numbered = []
            if os.path.isfile(clear):
                from PIL import Image
                index = add_made(name, Image.open(clear))
                raw = json.load(open(plan_path(name)))
                raw.setdefault("step_pictures", {})[part["id"]] = index
                save(plan_path(name), raw)
                numbered = [index]
            apose_done = part.get("no3d") and index == chat["step"]
            chat["messages"].append({"who": "inpainting", "part": part["id"],
                "text": f"The pictures for **{part['name']}** are ready: coloured" + (f" (#{numbered[0] + 1})" if numbered else "")
                        + " and grey" + (", front and back" if "colour_back_clear" in files else "") + ". Are they right?",
                **({"sources": numbered} if numbered else {}),
                "images": ([] if numbered else [files["colour"]]) + ([files["grey"]] if "grey" in files else [])
                          + [files[k] for k in ("colour_back_clear", "grey_back_clear") if k in files],
                "buttons": ["remake_pictures"] if part.get("no3d") else ["make_3d", "remake_pictures"]})
            if apose_done:  # the reference has no 3D step: on to the next part
                next_step(plan, chat)
        if "model" in files and seen.get("model") != stamp["model"] and part.get("quiet"):  # the scenario's own
            seen["model"] = stamp["model"]; changed = True  # models (an import, the edits) say themselves what they are
            continue
        if "model" in files and seen.get("model") != stamp["model"]:
            seen["model"] = stamp["model"]; changed = True
            chat["messages"].append({"who": "inpainting", "part": part["id"],
                "text": f"**{part['name']}** is in 3D now: it's on the right. Turn it with the mouse to check it."})
            if index == chat["step"]:
                changed |= next_step(plan, chat)
    return changed


def next_step(plan, chat):
    if chat["step"] + 1 < len(plan["parts"]):
        chat["step"] += 1
        chat["messages"].append(step_message(plan, chat["step"]))
    else:
        chat["step"] = len(plan["parts"])
        made = [p["name"] for p in plan["parts"] if p.get("status") == "made"]
        pictured = [p["name"] for p in plan["parts"] if p.get("status") == "pictures"]
        missing = [p["name"] for p in plan["parts"] if p.get("status") == "planned"]
        lines = ["That was the last step."]
        if made:
            lines.append(f"In 3D: {', '.join(made)}. Switch the right half to Assembled to see them together.")
        if pictured:
            lines.append(f"Pictures only (no 3D yet): {', '.join(pictured)}.")
        if missing:
            lines.append(f"Skipped, nothing made yet: {', '.join(missing)}.")
        chat["messages"].append({"who": "inpainting", "text": "\n".join(lines), "buttons": ["restart"], "part": "_plan"})
    return True


def chat_state(name):
    with LOCK:
        plan = state(name)
        chat = load_chat(name, plan)
        changed = follow(name, plan, chat) or not os.path.isfile(chat_path(name))
        if changed:
            save(chat_path(name), chat)
    for i, m in enumerate(chat["messages"]):
        m["n"] = i
    return {"messages": chat["messages"], "step": chat["step"], "parts": {p["id"]: p for p in plan["parts"]},
            "source_url": plan.get("source_url"), "source_urls": plan.get("source_urls", []), "waiting": waiting(name),
            "thinking": unanswered(name) is not None, "start": plan.get("start"), "ready": plan.get("ready"),
            "importing": plan.get("importing"), "edits": plan.get("edits", []),
            "worker": worker_state(), "queued": queued(name)}


def worker_state():
    """What the worker is doing (worker.json, written by inpainting_worker.py at every step), for the loading bars:
    {idle} or {project, job, text, done, of, expect, started, step_started}; "alive" false when its process is gone;
    "now": this server's clock, so the page counts the seconds on the same clock."""
    try:
        with open(os.path.join(ROOT, "worker.json")) as f:
            w = json.load(f)
    except (OSError, ValueError):  # a worker from before Dec 7 writes no worker.json: is its process there at all?
        alive = False
        for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
            try:
                if pid.isdigit() and b"inpainting_worker.py" in open(f"/proc/{pid}/cmdline", "rb").read():
                    alive = True
                    break
            except OSError:
                pass
        return {"alive": alive, "unknown": True, "now": time.time()}
    alive = True
    try:
        os.kill(int(w.get("pid") or 0), 0)
    except (OSError, ValueError, TypeError):
        alive = False
    if not w.get("pid"):
        alive = False
    return dict(w, alive=alive, now=time.time())


def queued(name):
    """This project's work the worker has not started yet (its request files): it waits in line."""
    folder = os.path.join(ROOT, name)
    found = [k for k, f in (("plan", "plan_request.json"), ("import", "import_request.json")) if os.path.isfile(os.path.join(folder, f))]
    edits = os.path.join(folder, "edits")
    for e in sorted(os.listdir(edits)) if os.path.isdir(edits) else []:
        if os.path.isfile(os.path.join(edits, e, "run.json")):
            found.append("edit")
    parts = os.path.join(folder, "parts")
    for pid in sorted(os.listdir(parts)) if os.path.isdir(parts) else []:
        if os.path.isfile(os.path.join(parts, pid, "request.json")):
            found.append("part")
    return found


def waiting(name):
    """What has been asked for and not made yet (a request file in the part's folder)."""
    folder = os.path.join(ROOT, name, "parts")
    found = []
    if os.path.isfile(os.path.join(ROOT, name, "plan_request.json")):
        found.append({"part": "_plan", "do": "plan"})
    if os.path.isfile(os.path.join(ROOT, name, "edit_running.json")):
        found.append({"part": "_edit", "do": "edit"})
    if os.path.isdir(folder):
        for pid in sorted(os.listdir(folder)):
            req = os.path.join(folder, pid, "request.json")
            if os.path.isfile(req):
                found.append(json.load(open(req)))
    return found


def say(name, text, action=None, part_id=None, files=None):
    """You wrote in the chat (with pictures or not), or pressed a button: saved; a button asks for the work."""
    with LOCK:
        plan_file = plan_path(name)
        plan = state(name)
        chat = load_chat(name, plan)
        if action and action not in ACTIONS:
            raise ValueError(f"no action {action!r}")
        text = (text or "").strip() or ACTIONS.get(action, "")
        if not text and not files:
            raise ValueError("an empty message")
        busy = [w for w in waiting(name) if w.get("do") in ("edit", "make_pictures", "remake_pictures", "make_3d", "plan")]
        if busy and not action:
            raise ValueError("Wait a moment: a picture is being made, and the chat answers again when it is done.")
        message = {"who": "you", "text": text[:4000], "time": time.strftime("%H:%M"),
                   **({"action": action, "part": part_id} if action else {})}
        folder = os.path.dirname(plan_file)
        if files:
            raw = json.load(open(plan_file))
            sources = raw.get("sources") or []
            new = add_pictures(name, folder, files, sources)
            raw["sources"] = sources + new
            raw.setdefault("source", raw["sources"][0])
            save(plan_file, raw)
            message["sources"] = list(range(len(sources), len(sources) + len(new)))
            again = sorted(set(add_pictures.repeated))
            if again:
                message["repeated"] = again
        chat["messages"].append(message)
        if files and not message["sources"]:  # nothing new
            chat["messages"].append({"who": "inpainting", "text": "I have " + ("this picture" if len(again) == 1 else "these pictures")
                                     + " already (picture " + ", ".join(str(i + 1) for i in again) + "), so I didn't add "
                                     + ("it" if len(again) == 1 else "them") + " again."})
            chat["answered"] = len(chat["messages"]) - 2
            save(chat_path(name), chat)
            return
        if files and not plan["parts"]:
            if not os.path.isfile(os.path.join(folder, "plan_request.json")):
                ask_plan(folder, text)
                chat["answered"] = len(chat["messages"]) - 1
                n = len(message["sources"])
                chat["messages"].append({"who": "inpainting", "kind": "working", "part": "_plan",
                                         "text": f"Got {'them' if n > 1 else 'it'}. I'm looking at the "
                                                 f"picture{'s' if n > 1 else ''} to plan the parts (about a minute)…"})
        elif files and not text:  # no words with them: no need to ask the model
            chat["messages"].append({"who": "inpainting", "buttons": ["replan"], "part": "_plan",
                                     "text": "I added the picture(s) to the references. Should I plan the parts again "
                                             "with them? (The parts already made stay where they are.)"})
            chat["answered"] = len(chat["messages"]) - 2
        if action == "restart":
            chat["step"] = 0
            chat["messages"].append(step_message(plan, 0))
        elif action == "replan":
            ask_plan(folder, text)
            raw = json.load(open(plan_file))
            raw["parts_before"] = raw.get("parts", [])
            raw["parts"] = []
            save(plan_file, raw)
            chat.update(planned=False, step=0, announced={})
            chat["messages"].append({"who": "inpainting", "kind": "working", "part": "_plan",
                                     "text": "Planning the parts again…"})
        elif action:
            part = next((p for p in plan["parts"] if p["id"] == part_id), None)
            if part is None:
                raise ValueError(f"no part {part_id!r}")
            if action == "skip":
                chat["messages"].append({"who": "inpainting", "text": f"Skipped **{part['name']}**."})
                if plan["parts"].index(part) == chat["step"]:
                    next_step(plan, chat)
            else:
                req = {"part": part["id"], "do": action, "prompt": part.get("prompt", ""),
                       "grey_prompt": part.get("grey_prompt", ""), "asked": time.strftime("%Y-%m-%d %H:%M:%S")}
                os.makedirs(os.path.join(ROOT, name, "parts", part["id"]), exist_ok=True)
                save(os.path.join(ROOT, name, "parts", part["id"], "request.json"), req)
                chat["messages"].append({"who": "inpainting", "part": part["id"], "kind": "working",
                    "text": {"make_pictures": "Making the coloured and the grey picture…",
                             "remake_pictures": "Making the pictures again…",
                             "make_back": "Making the back view…",
                             "make_3d": "Making the 3D model (the full pipeline: de-light, TRELLIS.2, MV-Adapter colours; "
                                        "about 20 to 30 minutes)…"}[action]})
        save(chat_path(name), chat)


def unanswered(name):
    """Your newest message that got no answer yet (typed text, not a button), or None."""
    path = chat_path(name)
    if not os.path.isfile(path):
        return None
    chat = json.load(open(path))
    done = chat.get("answered", -1)
    for i in range(len(chat["messages"]) - 1, done, -1):
        m = chat["messages"][i]
        if m["who"] == "you" and not m.get("action") and m.get("text"):
            return i
    return None


def answer(name, upto, text, new_prompt=None):
    """The worker's answer to your messages up to `upto`; with new_prompt, the current step's prompt changes."""
    with LOCK:
        plan = state(name)
        chat = load_chat(name, plan)
        chat["answered"] = max(chat.get("answered", -1), upto)
        message = {"who": "inpainting", "text": text}
        theirs = chat["messages"][upto] if upto < len(chat["messages"]) else {}
        if theirs.get("sources") and plan["parts"]:
            message.update(buttons=["replan"], part="_plan")
        if new_prompt and chat["step"] < len(plan["parts"]):
            part_id = plan["parts"][chat["step"]]["id"]
            raw = json.load(open(plan_path(name)))
            for p in raw["parts"]:
                if p["id"] == part_id:
                    p["prompt"] = new_prompt
            save(plan_path(name), raw)
            message["text"] += "\n\nI changed the prompt of this step (you can see it above, under the step)."
        chat["messages"].append(message)
        save(chat_path(name), chat)


def add_made(name, picture):
    """A picture the Inpainting page made (a PIL picture): saved in sources/ as the next numbered picture; returns its index."""
    with LOCK:
        plan_file = plan_path(name)
        raw = json.load(open(plan_file))
        sources = raw.get("sources") or ([raw["source"]] if raw.get("source") else [])
        folder = os.path.join(os.path.dirname(plan_file), "sources")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{len(sources) + 1:02d}_made.png")
        picture.save(path)
        raw["sources"] = sources + [os.path.relpath(path, PROJECT)]
        raw.setdefault("source", raw["sources"][0])
        raw.setdefault("made", []).append(len(sources))
        save(plan_file, raw)
        return len(sources)


def restore(trashed):
    """Undo a deleted project (Dec 12, golden rule 6: easy reversal): .trash/<name>_<stamp> back as <name>."""
    import shutil
    trashed = os.path.basename(str(trashed or ""))
    here = os.path.join(ROOT, ".trash", trashed)
    name = re.sub(r"_\d{8}-\d{6}$", "", trashed)
    if not trashed or not os.path.isdir(here) or name == trashed:
        raise ValueError("that project is not in the trash")
    with LOCK:
        if os.path.exists(os.path.join(ROOT, name)):
            raise ValueError(f"there is a project {name!r} again: rename it first")
        shutil.move(here, os.path.join(ROOT, name))
    return name


def delete(name, what, target=None):
    """Delete from the page: a whole project, a part's pictures and model, or one numbered picture. Nothing is gone
    at once: it is moved to playground/outputs/inpainting/.trash/ (a project) or playground/outputs/inpainting/<name>/trash/ (the rest)."""
    import shutil
    with LOCK:
        folder = os.path.dirname(plan_path(name))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if what == "project":
            os.makedirs(os.path.join(ROOT, ".trash"), exist_ok=True)
            shutil.move(folder, os.path.join(ROOT, ".trash", f"{name}_{stamp}"))
            return f"project {name} moved to playground/outputs/inpainting/.trash/{name}_{stamp}"
        trash = os.path.join(folder, "trash", stamp)
        os.makedirs(trash, exist_ok=True)
        plan = json.load(open(plan_path(name)))
        chat = load_chat(name, state(name))
        if what == "part":
            part = next((p for p in plan["parts"] if p["id"] == target), None)
            if part is None:
                raise ValueError(f"no part {target!r}")
            here = os.path.join(folder, "parts", target)
            if os.path.isdir(here):
                shutil.move(here, os.path.join(trash, target))
            chat["announced"].pop(target, None)
            chat["messages"].append({"who": "inpainting", "text": f"Deleted the pictures and the model of **{part['name']}**."})
            save(chat_path(name), chat)
            return f"part {target} moved to trash"
        if what == "picture":
            i = int(target)
            sources = plan.get("sources") or []
            if not 0 <= i < len(sources) or not os.path.isfile(os.path.join(PROJECT, sources[i])):
                raise ValueError(f"no picture #{i + 1}")
            base = os.path.splitext(os.path.join(PROJECT, sources[i]))[0]
            for extra in ("", "_grey", "_raw"):  # the picture with its grey and raw versions
                for ext in (".png", ".jpg", ".jpeg", ".webp"):
                    path = base.replace("_made", "_made" + extra) + ext if extra else base + ext
                    if os.path.isfile(path):
                        shutil.move(path, os.path.join(trash, os.path.basename(path)))
            chat["messages"].append({"who": "inpainting", "text": f"Deleted picture #{i + 1}."})
            save(chat_path(name), chat)
            return f"picture #{i + 1} moved to trash"
        raise ValueError(f"can't delete {what!r}")


def place_by_hand(name, part_id, manual):
    """A part moved, turned or scaled by hand in the 3D view: saved as parts/<id>/manual.json (None: back to auto)."""
    with LOCK:
        plan = json.load(open(plan_path(name)))
        if not any(p["id"] == part_id for p in plan["parts"]):
            raise ValueError(f"no part {part_id!r}")
        path = os.path.join(os.path.dirname(plan_path(name)), "parts", part_id, "manual.json")
        if manual is None:
            if os.path.isfile(path):
                os.remove(path)
            return
        keep = {k: [float(x) for x in manual[k]] for k in ("position", "quaternion", "scale")}
        save(path, keep)


def inpainting_says(name, text, part_id=None, images=(), kind=None, sources=None, views=None):
    """For the one doing the work (a script, or Claude in the terminal): a message from the Inpainting page in the chat."""
    with LOCK:
        plan = state(name)
        chat = load_chat(name, plan)
        chat["messages"].append({"who": "inpainting", "text": text, **({"part": part_id} if part_id else {}),
                                 **({"images": list(images)} if images else {}), **({"kind": kind} if kind else {}),
                                 **({"sources": list(sources)} if sources else {}),
                                 **({"views": list(views)} if views else {})})  # front / side / back: one row
        save(chat_path(name), chat)


def state(name):
    """The plan with what is there of every part (each file's address carries its time: a new one is loaded)."""
    plan = json.load(open(plan_path(name)))
    folder = os.path.join(ROOT, name)
    def files(rel):
        found = {}
        for f in FILES:
            path = os.path.join(folder, rel, f)
            if os.path.isfile(path):
                found[f.split(".")[0]] = f"files/{name}/{rel}/{f}?t={int(os.path.getmtime(path))}"
        return found
    for part in plan.get("parts", []):
        part["files"] = files(os.path.join("parts", part["id"]))
        hand = os.path.join(folder, "parts", part["id"], "manual.json")  # moved by hand on the page
        if os.path.isfile(hand):
            try:
                part["manual"] = json.load(open(hand))
            except ValueError:
                pass
        where = os.path.join(folder, "parts", part["id"], "place.json")
        if os.path.isfile(where):
            try:
                part["place"] = json.load(open(where))
            except ValueError:
                pass
        part["status"] = ("made" if "model" in part["files"] else "pictures" if part["files"] else "planned")
    sources = plan.get("sources") or ([plan["source"]] if plan.get("source") else [])
    plan["source_urls"] = [f"source/{name}?i={i}&t={int(os.path.getmtime(os.path.join(PROJECT, src)))}"
                           if os.path.isfile(os.path.join(PROJECT, src)) else None for i, src in enumerate(sources)]
    if any(plan["source_urls"]):
        plan["source_url"] = next(u for u in plan["source_urls"] if u)
    base = os.path.join(folder, "base_3d")  # the scenario's meeting point: a rigged model, ready to edit
    ready = _json(os.path.join(base, "ready.json"))
    if ready is None and os.path.isfile(os.path.join(base, "shape.glb")):
        ready = {"source": "generated", "rigged": os.path.isfile(os.path.join(base, "rig.npz")), "how": "made first"}
    plan["ready"] = ready
    plan["importing"] = os.path.isfile(os.path.join(folder, "import_request.json"))
    plan["edits"] = edits_state(name)
    return plan


NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
PICTURE = (".png", ".jpg", ".jpeg", ".webp")


def new_project(name, files):
    """A new project from uploaded pictures: sources/, a plan without parts, and the request to plan it."""
    name = (name or "").strip().lower().replace(" ", "_")
    if not NAME.match(name):
        raise ValueError("a name with letters, digits, - and _ only (at most 40)")
    folder = os.path.join(ROOT, name)
    if os.path.exists(folder):
        raise ValueError(f"there is a project {name!r} already")
    if files and len(files) > 12:
        raise ValueError("at most 12 pictures")
    os.makedirs(os.path.join(folder, "sources"))
    try:
        return made(name, folder, files)
    except Exception:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)  # nothing half made stays
        raise


def made(name, folder, files):
    sources = add_pictures(name, folder, files, []) if files else []
    save(os.path.join(folder, "inpainting.json"), {"name": name, "sources": sources,
                                                **({"source": sources[0]} if sources else {}), "parts": []})
    if sources:
        ask_plan(folder)
    return name


def add_pictures(name, folder, files, sources):
    """Uploaded pictures into sources/ (numbered after the ones there); checked to be real pictures."""
    from PIL import Image
    if len(files) + len(sources) > 12:
        raise ValueError("at most 12 pictures per character")
    os.makedirs(os.path.join(folder, "sources"), exist_ok=True)
    new = []
    repeated = add_pictures.repeated = []  # pictures sent before (their numbers), not added again
    for f in files:
        ext = os.path.splitext(str(f.get("name", "")))[1].lower()
        if ext not in PICTURE:
            raise ValueError(f"{f.get('name')!r} is not a picture (png, jpg, webp)")
        data = base64.b64decode(str(f.get("data", "")).split(",", 1)[-1])
        import hashlib
        digest = hashlib.sha1(data).hexdigest()
        have = {hashlib.sha1(open(os.path.join(PROJECT, x), "rb").read()).hexdigest(): i
                for i, x in enumerate(sources + new) if os.path.isfile(os.path.join(PROJECT, x))}
        if digest in have:
            repeated.append(have[digest])
            continue
        if len(data) > 30e6:
            raise ValueError(f"{f.get('name')!r} is over 30 MB")
        path = os.path.join(folder, "sources", f"{len(sources) + len(new) + 1:02d}{ext}")
        open(path, "wb").write(data)
        try:
            Image.open(path).verify()
        except Exception:
            os.remove(path)
            raise ValueError(f"{f.get('name')!r} could not be read as a picture")
        new.append(os.path.relpath(path, PROJECT))
    return new


def ask_plan(folder, note=""):
    save(os.path.join(folder, "plan_request.json"), {"do": "plan", "note": note, "asked": time.strftime("%Y-%m-%d %H:%M:%S")})


# ---- the scenario's second choice (an own 3D model, 2.0 import) and the edits part by part (2.1 to 2.5)
MODEL_FILES = (".glb", ".gltf", ".obj", ".ply", ".stl", ".fbx")
EDIT_FILES = ("points.jpg", "expected_place.jpg", "check.jpg", "before.png", "after_seed1.png", "before_side.png",
              "after_side_seed1.png", "part_picture.png", "model_seed1.glb", "model_seed2.glb", "mask_blender.glb",
              "faces_1.jpg", "faces_2.jpg", "faces_3.jpg", "faces_4.jpg", "paint.json")
BASE_FILES = ("shape.glb", "rig_rigged.glb", "uploaded.glb", "rig.jpg")
SERVABLE = set(FILES) | set(EDIT_FILES) | set(BASE_FILES)
# 5 Six faces (Dec 7): an edit's faces/ pictures, before and after from every side of every cube
LIGHT_MAKING = {}  # model path -> its thread: the light copy being made
LIGHT_LOCK = threading.Lock()


def light_copy(path, wait=25):
    """The light copy of a model for the 3D view (Samy, Dec 12: "the viewer so lagging"): <model>.light.glb beside it,
    about 150 000 faces and 2048 px textures (pipeline/0_common/scripts/light_glb.py), made the first time it is asked
    for. The path of what to send: the light copy, or the model itself while it is not ready after wait seconds (or a
    skeleton, or small already: then light_glb leaves a .light.none beside it)."""
    light, none = path[:-4] + ".light.glb", path[:-4] + ".light.none"
    fresh = lambda p: os.path.isfile(p) and os.path.getmtime(p) >= os.path.getmtime(path)
    if fresh(light):
        return light
    if fresh(none):
        return path

    def make():
        sys.path.insert(0, os.path.join(PROJECT, "pipeline", "0_common", "scripts"))
        import light_glb
        try:
            if not light_glb.make(path, light):
                open(none, "w").close()
        except Exception as e:  # the model itself is shown: never worse than before
            print("light copy failed:", path, e, file=sys.stderr)
            open(none, "w").close()
        finally:
            with LIGHT_LOCK:
                LIGHT_MAKING.pop(path, None)

    with LIGHT_LOCK:
        t = LIGHT_MAKING.get(path)
        if t is None:
            t = LIGHT_MAKING[path] = threading.Thread(target=make, daemon=True)
            t.start()
    t.join(wait)
    return light if fresh(light) else path


FACE_FILE = re.compile(r"^(pair_\d{1,2}_(front|back|left|right|top|bottom)_(before|after)(_clean|_raw)?\.(jpg|png)|pairs_\d{1,2}\.jpg)$")
EDIT_ID = re.compile(r"^\d\d_[a-z0-9_]{1,30}$")


def new_model_project(name, model, rig=False):
    """A new project from the user's own 3D model: sources/model.<ext> and the request to import it (the worker reads
    it, joins its meshes and, only when rig (the user's choice at upload, Dec 7), rigs it when it has no skeleton)."""
    name = (name or "").strip().lower().replace(" ", "_")
    if not NAME.match(name):
        raise ValueError("a name with letters, digits, - and _ only (at most 40)")
    ext = os.path.splitext(str((model or {}).get("name", "")))[1].lower()
    if ext not in MODEL_FILES:
        raise ValueError(f"a 3D model is one of {', '.join(MODEL_FILES)}")
    data = base64.b64decode(str(model.get("data", "")).split(",", 1)[-1])
    if not data:
        raise ValueError("the model file is empty")
    if len(data) > 400e6:
        raise ValueError("the model is over 400 MB")
    folder = os.path.join(ROOT, name)
    if os.path.exists(folder):
        raise ValueError(f"there is a project {name!r} already")
    os.makedirs(os.path.join(folder, "sources"))
    path = os.path.join(folder, "sources", "model" + ext)
    with open(path, "wb") as f:
        f.write(data)
    save(os.path.join(folder, "inpainting.json"), {"name": name, "start": "model", "sources": [], "parts": []})
    save(os.path.join(folder, "import_request.json"), {"file": os.path.relpath(path, PROJECT), "file_name": model.get("name"),
                                                      "rig": bool(rig), "asked": time.strftime("%Y-%m-%d %H:%M:%S")})
    return name


def _json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def edits_state(name):
    """Every edit of the project, for the page: the request, where it stands, the point and the box, the judges, the
    result, and its pictures and models (addresses with their times)."""
    folder = os.path.join(ROOT, name, "edits")
    out = []
    for edit in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        here = os.path.join(folder, edit)
        request = _json(os.path.join(here, "request.json"))
        if not EDIT_ID.match(edit) or not request:
            continue
        files = {f.replace(".", "_"): f"files/{name}/edits/{edit}/{f}?t={int(os.path.getmtime(os.path.join(here, f)))}"
                 for f in EDIT_FILES if os.path.isfile(os.path.join(here, f))}
        points, result, run = (_json(os.path.join(here, f)) for f in ("points.json", "result.json", "run.json"))
        # a job asked for: "finding" the points, "facing" (5: the six faces painted), "masking" (6: the mask made),
        # "working" (7: Make, VoxHammer)
        stage = ("done" if result else "working" if run and run.get("until") is None else
                 "placed" if run and run.get("until") == "points" and points and points.get("how") == "brush" else
                 {"faces": "facing", "mask": "masking"}.get(run.get("until"), "finding") if run else
                 "placed" if points else "asked")
        faces = _json(os.path.join(here, "faces.json"))
        if faces:
            stamp = lambda f: f"files/{name}/edits/{edit}/{f}?t={int(os.path.getmtime(os.path.join(here, f)))}" \
                if os.path.isfile(os.path.join(here, f)) else None
            faces = {"made": faces.get("made"), "key": faces.get("key"), "seed": faces.get("seed"),
                     "fresh": bool(points) and faces.get("made") is not None and faces.get("key") == _boxes_key(points),
                     "cubes": [{"index": c["index"], "sheet": stamp(c["sheet"]) if c.get("sheet") else None,
                                "faces": [{"face": f["face"], "before": stamp(f["before"]), "after": stamp(f["after"]),
                                           "good": (f.get("fit") or {}).get("good", True),
                                           "say": (f.get("fit") or {}).get("say", "")}
                                          for f in c["faces"]]} for c in faces.get("cubes", [])]}
        out.append({"id": edit, "part": request.get("part"), "change": request.get("change"), "stage": stage,
                    "draft": bool(request.get("draft")), "simple": bool(request.get("simple")), "from": request.get("from"),
                    "model": os.path.relpath(request.get("model", ""), os.path.join(ROOT, name)),
                    "points": points and {k: points.get(k) for k in ("points", "mask", "how", "found_in", "of", "region",
                                                                     "expected", "found_objects", "moved", "confirmed",
                                                                     "paint_key")},
                    "ai_part": os.path.isfile(os.path.join(here, "part_points.npy")) and (points or {}).get("how") != "brush",
                    "prompt_judge": _json(os.path.join(here, "prompt_judge.json")),
                    "mask_judge": _json(os.path.join(here, "mask_judge.json")),
                    "mask": _json(os.path.join(here, "mask.json")), "result": result, "files": files, "faces": faces,
                    "mask_fresh": bool(points) and mask_fresh(here), "job": run})
    return out


def _boxes_key(points):
    from centre_point import boxes_key
    return boxes_key([o["box"] for o in points.get("points", [])])


def edit_folder(name, edit):
    if not EDIT_ID.match(str(edit or "")):
        raise ValueError(f"no edit {edit!r}")
    folder = os.path.join(os.path.dirname(plan_path(name)), "edits", edit)
    if not os.path.isfile(os.path.join(folder, "request.json")):
        raise ValueError(f"no edit {edit!r}")
    return folder


def new_edit(name, part, change, picture=None, kind=None, where=None):
    """2.1: a request (which part, what it should become, its picture), and the AI is asked for the centre point."""
    import tempfile
    from edit_request import new_request
    project = os.path.dirname(plan_path(name))
    running = [e for e in edits_state(name) if e["stage"] in ("finding", "facing", "masking", "working")]
    if running:
        raise ValueError(f"wait: the edit of the {running[0]['part']} is still being made")
    path = None
    if picture:
        data = base64.b64decode(str(picture.get("data", "")).split(",", 1)[-1])
        if len(data) > 100e6:
            raise ValueError("the part's picture or model is over 100 MB")
        path = os.path.join(tempfile.mkdtemp(), "part" + (os.path.splitext(str(picture.get("name", "")))[1].lower() or ".png"))
        with open(path, "wb") as f:
            f.write(data)
    if kind not in (None, "", "change", "add"):
        raise ValueError("replace (change) or add")
    folder = new_request(project, part, change, path, kind or None)
    if where == "paint":  # 3 Paint (Dec 7): painted by hand at once; the worker still reads the request and paints
        save(os.path.join(folder, "points.json"), brush_start(part))  # the expected photo, but finds no point
    save(os.path.join(folder, "run.json"), {"until": "points", "asked": time.strftime("%Y-%m-%d %H:%M:%S")})
    return os.path.basename(folder)


# ---- The simple panel (Samy, Dec 7, as in the video): the model, painted at once, under it the prompt and a picture
# or .glb, then Make: everything on to VoxHammer without a stop. A draft edit holds the paint until Make (no run.json:
# the worker leaves it alone); every result is a step of the history, and a draft can start from any of them.
def _is_draft(folder):
    return bool((_json(os.path.join(folder, "request.json")) or {}).get("draft"))


def show_part(name, part_id, model, title, what):
    """A model into the page's 3D view as a part (parts/<id>/model.glb), listed in the plan once."""
    import shutil
    out = os.path.join(ROOT, name, "parts", part_id)
    os.makedirs(out, exist_ok=True)
    shutil.copy(model, os.path.join(out, "model.glb.tmp"))
    os.replace(os.path.join(out, "model.glb.tmp"), os.path.join(out, "model.glb"))
    with LOCK:
        raw = _json(plan_path(name))
        if not any(p["id"] == part_id for p in raw["parts"]):
            raw["parts"].append({"id": part_id, "name": title, "kind": "base" if part_id.startswith("01") else "piece",
                                 "what": what, "prompt": "", "quiet": True})  # its own message says what it is
            raw["parts"].sort(key=lambda p: p["id"])
            save(plan_path(name), raw)


def drop_part(name, part_id):
    """A part out of the 3D view (its model and its line in the plan)."""
    import shutil
    with LOCK:
        raw = _json(plan_path(name))
        if any(p["id"] == part_id for p in raw["parts"]):
            raw["parts"] = [p for p in raw["parts"] if p["id"] != part_id]
            save(plan_path(name), raw)
    shutil.rmtree(os.path.join(ROOT, name, "parts", part_id), ignore_errors=True)


def edit_draft(name, base=None):
    """A draft edit to paint on: from `base` (an earlier edit's id: its result; "base": the model as uploaded) or,
    without, from the newest accepted result. Unused drafts (nothing made) are dropped first. Returns its id."""
    import shutil
    from edit_request import current_model, edits as list_edits, write_json as wj
    project = os.path.dirname(plan_path(name))
    if not os.path.isfile(os.path.join(project, "base_3d", "shape.glb")):
        raise ValueError("no model yet: upload one first")
    running = [e for e in edits_state(name) if e["job"] or e["stage"] in ("finding", "facing", "masking", "working")]
    if running:
        raise ValueError(f"wait: the edit of the {running[0]['part'] or 'painted area'} is still being made")
    if base == "base":
        model = os.path.join(project, "base_3d", "shape.glb")
    elif base:
        done = _json(os.path.join(edit_folder(name, base), "result.json")) or {}
        if not done.get("model") or not os.path.isfile(done["model"]):
            raise ValueError("that step has no finished model to start from")
        model = done["model"]
    else:
        model = current_model(project)
    edits_dir = os.path.join(project, "edits")
    for e in list_edits(project):
        here = os.path.join(edits_dir, e)
        if _is_draft(here) and not os.path.isfile(os.path.join(here, "run.json")) and not os.path.isfile(os.path.join(here, "result.json")):
            trash = os.path.join(project, "trash")  # an unused draft: kept a while, out of the way
            os.makedirs(trash, exist_ok=True)
            shutil.move(here, os.path.join(trash, f"{e}_{int(time.time())}"))
    number = max([int(e[:2]) for e in list_edits(project)] + [0]) + 1
    folder = os.path.join(edits_dir, f"{number:02d}_draft")
    os.makedirs(folder, exist_ok=True)
    wj(os.path.join(folder, "request.json"), {"part": "", "change": "", "picture": None, "model": model, "draft": True,
                                              "from": base or "newest", "asked": time.strftime("%Y-%m-%d %H:%M:%S")})
    save(os.path.join(folder, "points.json"), brush_start(""))
    # the 3D view shows the model this draft is painted on: an edit's result as "Character so far" (02), the model as
    # uploaded alone; a result not taken over (03, shown to look at) goes
    drop_part(name, "03_try")
    if os.path.realpath(model).startswith(os.path.realpath(edits_dir) + os.sep):
        show_part(name, "02_character", model, "Character so far", "the model with every edit so far")
    else:
        drop_part(name, "02_character")
    return os.path.basename(folder)


MAX_REFERENCES = 5  # as in the video Samy showed (Meshy: Reference 0/5)


def edit_start(name, edit, prompt, picture=None, kind=None):
    """Make (the simple panel): the draft's prompt (one line: what the painted area becomes) and its picture or .glb
    saved, then the whole chain without a stop (run.json auto): the prompt judge and the expected photo, the cubes from
    the paint, the mask, VoxHammer."""
    import base64 as b64
    import tempfile
    import brush
    folder = edit_folder(name, edit)
    request = _json(os.path.join(folder, "request.json")) or {}
    if not (request.get("draft") or request.get("simple")):  # a simple one stopped on the way may be made again
        raise ValueError("this edit was asked for in the nodes: go on there")
    if os.path.isfile(os.path.join(folder, "run.json")) or os.path.isfile(os.path.join(folder, "result.json")):
        raise ValueError("this edit is already being made")
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("say what the painted area should become")
    if not brush.painted(brush.read_paint(folder)):
        raise ValueError("paint the area first: red (goes) or yellow (may change)")
    if kind not in (None, "", "change", "add"):
        raise ValueError("replace (change) or add")
    if request.get("change") and (request.get("change") != prompt or picture):  # asked again: judge and photo anew
        import glob
        for old in ["prompt_judge.json", "photos.json"] + glob.glob(os.path.join(folder, "after*_seed*.png")) + \
                glob.glob(os.path.join(folder, "after_seed*.png")) + glob.glob(os.path.join(folder, "photo_check_seed*.json")):
            old = os.path.join(folder, old)
            if os.path.isfile(old):
                os.remove(old)
    request.update({"part": prompt, "change": prompt, "draft": False, "simple": True,
                    "asked": time.strftime("%Y-%m-%d %H:%M:%S")})
    request.pop("kind", None)
    if kind:
        request["kind"] = kind
    given = picture if isinstance(picture, list) else [picture] if picture else []
    if len(given) > MAX_REFERENCES:
        raise ValueError(f"at most {MAX_REFERENCES} references")
    if given:  # new references replace the old ones
        import glob
        for old in glob.glob(os.path.join(folder, "part_picture*.png")) + glob.glob(os.path.join(folder, "part_model*")):
            os.remove(old)
        for key in ("picture", "pictures", "part_model", "part_model_drawn"):
            request.pop(key, None)
    names = []
    for k, one in enumerate(given):
        data = b64.b64decode(str(one.get("data", "")).split(",", 1)[-1])
        if len(data) > 100e6:
            raise ValueError("a picture or model is over 100 MB")
        ext = os.path.splitext(str(one.get("name", "")))[1].lower() or ".png"
        if ext in (".glb", ".gltf", ".obj", ".ply", ".stl"):
            if request.get("part_model"):
                raise ValueError("one 3D model as a reference (with pictures beside it)")
            with open(os.path.join(folder, "part_model" + ext), "wb") as f:
                f.write(data)
            request["part_model"] = "part_model" + ext  # drawn from two sides by the worker (picture_of_part)
        else:
            from PIL import Image
            path = os.path.join(tempfile.mkdtemp(), "part" + ext)
            with open(path, "wb") as f:
                f.write(data)
            image = Image.open(path); image.load()
            name = "part_picture.png" if not names else f"part_picture{len(names) + 1}.png"
            (image.convert("RGBA") if image.mode in ("RGBA", "LA", "P") else image.convert("RGB")).save(
                os.path.join(folder, name))
            names.append(name)
    if names:
        request["pictures"], request["picture"] = names, names[0]
    save(os.path.join(folder, "request.json"), request)
    save(os.path.join(folder, "run.json"), {"until": "points", "auto": True, "asked": time.strftime("%Y-%m-%d %H:%M:%S")})
    return edit


# ---- 3 Paint (Samy, Dec 7): the area painted on the model, red (delete), yellow (may change), green (don't touch);
# brush.py (3.0) makes the cubes and the mask from it. paint.json: {"strokes": [{"colour", "radius", "points"}]}
PAINT_COLOURS = ("red", "yellow", "green", "erase")


def brush_start(words):
    """points.json for an area to paint: no points yet (they come from the paint when it is confirmed)."""
    return {"words": words, "how": "brush", "points": [], "mask": {"use": "brush", "grow": 0, "room": 0.0},
            "moved": False, "confirmed": {}, "made": time.strftime("%Y-%m-%d %H:%M:%S")}


def _paint_guard(folder):
    if os.path.isfile(os.path.join(folder, "result.json")):
        raise ValueError("this edit is done: ask for a new one")
    run = _json(os.path.join(folder, "run.json"))
    if run and (run.get("until") != "points" or run.get("auto")):  # the worker on 5, 6 or 7 (or the simple panel's
        # whole chain): the paint they were made from stays
        raise ValueError("wait: the worker is still on this edit")


def edit_paint(name, edit, strokes):
    """The paint as it is now (every stroke, in order). Changed: the points (3) and every step after are taken back."""
    import hashlib
    import centre_point
    folder = edit_folder(name, edit)
    _paint_guard(folder)
    if not isinstance(strokes, list) or len(strokes) > 5000:
        raise ValueError("the paint is a list of at most 5000 strokes")
    clean, total = [], 0
    for st in strokes:
        if not isinstance(st, dict) or st.get("colour") not in PAINT_COLOURS:
            raise ValueError(f"a stroke's colour is one of {', '.join(PAINT_COLOURS)}")
        radius = st.get("radius")
        pts = st.get("points") or []
        if not isinstance(radius, (int, float)) or radius <= 0:
            raise ValueError("a stroke needs a radius")
        if not all(isinstance(q, list) and len(q) == 3 and all(isinstance(v, (int, float)) for v in q) for q in pts):
            raise ValueError("a stroke's points are three numbers each")
        total += len(pts)
        if pts:
            near_model(folder, pts[0], "stroke")
            clean.append({"colour": st["colour"], "radius": round(float(radius), 6), "points": [[round(v, 5) for v in q] for q in pts]})
    if total > 300000:
        raise ValueError("too much paint at once (over 300,000 dabs)")
    paint = {"strokes": clean, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    with LOCK:
        save(os.path.join(folder, "paint.json"), paint)
        path = os.path.join(folder, "points.json")
        points = _json(path) or brush_start(_json(os.path.join(folder, "request.json")).get("part"))
        points["paint_key"] = hashlib.sha1(json.dumps(clean, sort_keys=True).encode()).hexdigest()[:16]
        if points.get("how") != "brush":  # an AI-found edit painted by hand from now on
            points["how"] = "brush"
            points["mask"] = {"use": "brush", "grow": 0, "room": (points.get("mask") or {}).get("room", 0.0)}
        centre_point.unconfirm(points, "points")
        save(path, points)
    return points


def edit_paint_ai(name, edit):
    """The AI's find (3.1: the part's points on the 12 photos) painted red, to correct by hand."""
    import numpy as np
    folder = edit_folder(name, edit)
    _paint_guard(folder)
    part = os.path.join(folder, "part_points.npy")
    found = np.load(part) if os.path.isfile(part) else np.zeros((0, 3))
    if not len(found):
        raise ValueError("the AI found no part to paint: paint it by hand")
    import cube_area
    vertices = cube_area.load(_json(os.path.join(folder, "request.json"))["model"])[0]
    cell = float(np.ptp(vertices, 0).max()) / cube_area.GRID
    paint = _json(os.path.join(folder, "paint.json")) or {"strokes": []}
    return edit_paint(name, edit, paint["strokes"] + [{"colour": "red", "radius": cell * 0.9,
                                                        "points": found.round(5).tolist()}])


def brush_cubes(folder):
    """3 Paint confirmed: one cube around every painted piece (brush.cubes_from_paint), as points.json's points, and
    the red as the part (part_points.npy), so 4 Area cube and the steps after go on as with the AI's points."""
    import numpy as np
    import brush
    import cube_area
    paint = brush.read_paint(folder)
    if not brush.painted(paint):
        raise ValueError("paint the area first: red (goes) or yellow (may change)")
    model = _json(os.path.join(folder, "request.json"))["model"]
    vertices, faces = cube_area.load(model)
    cubes = brush.cubes_from_paint(vertices, faces, paint)
    path = os.path.join(folder, "points.json")
    points = _json(path) or brush_start("")
    points["points"] = [{"centre": c, "ai_centre": c, "box": b, "ai_box": b, "voxels": 0} for c, b in cubes]
    points["how"] = "brush"
    room = (points.get("mask") or {}).get("room", 0.0)
    top = float(vertices[:, 1].max())
    if any(cube_area.corners_of(b)[:, 1].max() > top for _, b in cubes):  # a cube above the model (a helmet, a hat):
        room = max(room, 0.15)  # room above in TRELLIS.2's cube, or that part is pinned to its wall (the mask judge)
    points["mask"] = {"use": "brush", "grow": 0, "room": room}
    np.save(os.path.join(folder, "part_points.npy"), brush.part_points(vertices, faces, paint))
    save(path, points)


_BOUNDS = {}


def near_model(folder, p, what):
    """A point or cube far off the model is refused: the page once sent the robot's point 100 units off a 2-unit model
    (the rig measured from the skeleton's raw pose, Dec 7), and the six faces were painted of nothing for 30 minutes.
    Near: inside the model's box grown by half its size on every side."""
    try:
        model = json.load(open(os.path.join(folder, "request.json"))).get("model")
        key = (model, os.path.getmtime(model))
    except (OSError, ValueError, TypeError):
        return
    if key not in _BOUNDS:
        try:
            import trimesh
            _BOUNDS[key] = trimesh.load(model, force="scene").bounds
        except Exception:  # noqa: BLE001  (no model to measure: nothing to check against)
            _BOUNDS[key] = None
    if _BOUNDS[key] is None:
        return
    lo, hi = _BOUNDS[key]
    room = max(hi - lo) * 0.5
    if any(v < a - room or v > b + room for v, a, b in zip(p, lo, hi)):
        raise ValueError(f"the {what} is far off the model ({', '.join(f'{v:.2f}' for v in p)}): not saved")


def edit_box(name, edit, index=0, centre=None, box=None, mask=None):
    """3.1/3.2: the user moved a point and/or changed its cube (place, size, turn), or the mask's settings (use, grow,
    room)."""
    from centre_point import move
    folder = edit_folder(name, edit)
    if box is not None:
        # corners too: a cube shaped by hand (E: its side arrows, its corner dots) is its 8 corners; None: a plain cube
        # again (they were dropped here until Dec 7, so a shaped cube was never saved)
        box = {k: v for k, v in box.items() if k in ("centre", "size", "turn", "corners")}
        for k in ("centre", "size", "turn"):
            if k in box and (len(box[k]) != 3 or not all(isinstance(v, (int, float)) for v in box[k])):
                raise ValueError(f"the cube's {k} is three numbers")
        if box.get("corners") is not None and (len(box["corners"]) != 8 or not all(
                len(c) == 3 and all(isinstance(v, (int, float)) for v in c) for c in box["corners"])):
            raise ValueError("a shaped cube is 8 corners of three numbers")
        if "size" in box and min(box["size"]) <= 0:
            raise ValueError("the cube needs a size")
    if mask is not None:
        mask = {k: v for k, v in mask.items() if k in ("use", "grow", "room")}
        from cube_area import USES
        if "use" in mask and mask["use"] not in USES:
            raise ValueError(f"the mask's use is one of {', '.join(USES)}")
    if centre is not None:
        near_model(folder, centre, "point")
    if box is not None and "centre" in box:
        near_model(folder, box["centre"], "cube")
    with LOCK:
        return move(folder, int(index or 0), centre, box, mask)


def edit_point(name, edit, add=None, remove=None):
    """3 Centre point: the user added a point (add: where, in the model's coordinates) or removed one (remove: which)."""
    import centre_point
    folder = edit_folder(name, edit)
    with LOCK:
        if add is not None:
            if len(add) != 3 or not all(isinstance(v, (int, float)) for v in add):
                raise ValueError("a point is three numbers")
            near_model(folder, add, "point")
            return centre_point.add(folder, add)
        if remove is not None:
            return centre_point.remove(folder, int(remove))
    raise ValueError("add or remove a point")


def edit_confirm(name, edit, step, on=True):
    """3 Centre point, 4 Area cube, 5 Six faces, 6 Mask: a step confirmed (on) or taken back to be changed. The cubes
    confirmed: the six faces are painted (a job for the worker); the faces confirmed: the mask is made (the mask judge,
    the mask, the red mask file). Each waits for the user to confirm it (Samy, Dec 7)."""
    import centre_point
    folder = edit_folder(name, edit)
    job = os.path.join(folder, "run.json")
    painting = (_json(os.path.join(folder, "points.json")) or {}).get("how") == "brush"
    reading = (_json(job) or {}).get("until") == "points"  # the worker on the request and the expected photo
    if on and os.path.isfile(job) and not (painting and reading and step == "points"):
        raise ValueError("wait: the worker is still on this edit" + (" (the expected photo): the cubes can be "
                         "confirmed once it is done" if painting and reading else ""))
    if os.path.isfile(job) and (_json(job) or {}).get("until") is None:  # 7 Make running: nothing taken back under it
        raise ValueError("wait: the edit is being made")
    if os.path.isfile(os.path.join(folder, "result.json")):
        raise ValueError("this edit is done: ask for a new one")
    if on and step == "faces":
        from face_pairs import fresh
        if not fresh(folder):
            raise ValueError("the six faces are not made for these cubes yet")
    if on and step == "mask" and not mask_fresh(folder):
        raise ValueError("the mask is not made for these cubes yet")
    with LOCK:
        if on and step == "points" and painting:
            brush_cubes(folder)
        result = centre_point.confirm(folder, step, bool(on))
    if on and step in ("cubes", "faces"):
        save(job, {"until": "faces" if step == "cubes" else "mask", "asked": time.strftime("%Y-%m-%d %H:%M:%S")})
    return result


def mask_fresh(folder):
    """mask.json and the mask's points are there, made for the cubes and settings as they are now."""
    from centre_point import mask_key
    mask, points = _json(os.path.join(folder, "mask.json")), _json(os.path.join(folder, "points.json"))
    return bool(mask and points and os.path.isfile(os.path.join(folder, "mask_points.npy"))
                and mask.get("key") == mask_key(points))


def edit_faces(name, edit, seed=None):
    """5 Six faces painted again (another seed: the after pictures differ), or made when they are missing."""
    folder = edit_folder(name, edit)
    job = os.path.join(folder, "run.json")
    if os.path.isfile(job):
        raise ValueError("wait: the worker is still on this edit")
    points = _json(os.path.join(folder, "points.json")) or {}
    if not (points.get("confirmed") or {}).get("cubes"):
        raise ValueError("confirm the area cubes first (4)")
    if seed is not None and (not isinstance(seed, int) or not 1 <= seed <= 99):
        raise ValueError("a seed is a number from 1 to 99")
    save(job, {"until": "faces", "seed": seed, "asked": time.strftime("%Y-%m-%d %H:%M:%S")})
    return True


def edit_show(name, edit):
    """A result waiting for the user, beside the model (one made before the simple panel waited, e.g. a night test's)."""
    result = _json(os.path.join(edit_folder(name, edit), "result.json")) or {}
    if not result.get("model") or not os.path.isfile(result["model"]):
        raise ValueError("this edit has no finished model")
    show_part(name, "03_try", result["model"], "The result: keep it?", "VoxHammer's result, beside the model: keep it or try again")
    return True


def edit_decide(name, edit, keep):
    """The simple panel (Samy, Dec 12): the user keeps a result or not; the judges only advised. Kept: it is the model
    the next edit starts from (Character so far); not kept: the next starts from where this one did."""
    folder = edit_folder(name, edit)
    path = os.path.join(folder, "result.json")
    result = _json(path)
    if not result or not result.get("model") or not os.path.isfile(result["model"]):
        raise ValueError("this edit has no finished model to keep")
    result["kept"] = bool(keep)
    result["decided"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save(path, result)
    drop_part(name, "03_try")
    if keep:
        show_part(name, "02_character", result["model"], "Character so far", "the model with every edit so far")
    return result["kept"]


def edit_go(name, edit):
    """On from the point: the mask, the picture of the change, VoxHammer, the judge (the worker)."""
    folder = edit_folder(name, edit)
    if os.path.isfile(os.path.join(folder, "result.json")):
        raise ValueError("this edit is done: ask for a new one")
    if os.path.isfile(os.path.join(folder, "run.json")):
        raise ValueError("wait: the worker is still on this edit")
    confirmed = (_json(os.path.join(folder, "points.json")) or {}).get("confirmed") or {}
    if not confirmed.get("mask") or not mask_fresh(folder):  # 3 to 6 confirmed, the mask for these cubes (Dec 7)
        raise ValueError("first confirm the points (3), the cubes (4), the six faces (5) and the mask (6)")
    save(os.path.join(folder, "run.json"), {"until": None, "asked": time.strftime("%Y-%m-%d %H:%M:%S")})


UI_UX = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "ui_ux")  # the one-window studio, at /studio/
ACCOUNTS = False  # --accounts: only who logs in (the browser's own login box, accounts.py's names and passwords)
LOGGED_IN = {}    # an Authorization header that was right -> its account name (kept only in the running page)


class Page(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet: the page asks every two seconds
        pass

    def logged_in(self):
        """With --accounts: is the browser logged in? Else asks for it (401 and the browser's login box). A right login is
        remembered while the page runs, so the slow password check (PBKDF2) is made once, not for every request."""
        if not ACCOUNTS:
            return True
        header = self.headers.get("Authorization", "")
        if header in LOGGED_IN:
            import accounts
            if LOGGED_IN[header] in accounts.read():  # an account removed with accounts.py: logged out at once
                return True
            LOGGED_IN.pop(header, None)
        if header.startswith("Basic "):
            try:
                name, _, password = base64.b64decode(header[6:]).decode("utf-8").partition(":")
                import accounts
                if accounts.right(name, password):
                    LOGGED_IN[header] = name
                    return True
            except (ValueError, UnicodeDecodeError):
                pass
        self.send(b"log in first", "text/plain", 401, [("WWW-Authenticate", 'Basic realm="Inpainting", charset="UTF-8"')])
        return False

    def send(self, body, kind, code=200, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def answer(self, data, code=200):
        self.send(json.dumps(data).encode(), "application/json", code, [("Cache-Control", "no-store")])

    def file(self, path, keep=True):
        if not os.path.isfile(path):
            return self.answer({"error": "not there"}, 404)
        kind = "model/gltf-binary" if path.endswith(".glb") else mimetypes.guess_type(path)[0] or "application/octet-stream"
        self.send(open(path, "rb").read(), kind, extra=[("Cache-Control", "max-age=31536000, immutable" if keep else "no-store")])

    def do_GET(self):
        if not self.logged_in():
            return
        address = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(address.query)
        try:
            if address.path == "/studio":  # the new one-window interface (ui_ux/): relative links need the slash
                self.send_response(301)
                self.send_header("Location", "studio/")
                self.end_headers()
                return
            if address.path.startswith("/studio/"):
                name = address.path[len("/studio/"):] or "index.html"
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name.startswith("."):
                    return self.answer({"error": "not there"}, 404)
                path = os.path.join(UI_UX, name)
                if not os.path.isfile(path):
                    return self.answer({"error": "not there"}, 404)
                kind = mimetypes.guess_type(path)[0] or "application/octet-stream"
                return self.send(open(path, "rb").read(), kind, extra=[("Cache-Control", "no-cache")])
            if address.path == "/" and not VIEW_ONLY:  # the Studio (ui_ux/): its addresses from here, not from studio/
                html = open(os.path.join(UI_UX, "index.html"), "rb").read().replace(b'<base href="../">', b'<base href="./">', 1)
                return self.send(html, "text/html; charset=utf-8", extra=[("Cache-Control", "no-store")])
            if address.path == "/old":
                self.send_response(301)
                self.send_header("Location", "old/")
                self.end_headers()
                return
            if address.path in ("/", "/old/"):  # the old page (web/inpainting.html), kept until the Studio has everything;
                # a guest's page (--view-only) is still the old one (the Studio has no view-only yet)
                html = open(PAGE, "rb").read()
                if address.path == "/old/":  # its addresses are relative to the root
                    html = html.replace(b"<head>", b'<head>\n<base href="../">', 1)
                if VIEW_ONLY:  # the same page, its controls that change something hidden, and a banner saying so
                    html = html.replace(b"</head>", VIEW_ONLY_HEAD.encode() + b"</head>", 1)
                return self.send(html, "text/html; charset=utf-8", extra=[("Cache-Control", "no-store")])
            if address.path in ("/structure", "/structure.json"):  # the Dev button: the pipeline map, rebuilt from the folders
                here = os.path.join(PROJECT, "pipeline_structure")
                if address.path == "/structure.json":
                    return self.send(open(os.path.join(here, "structure.json"), "rb").read(), "application/json", extra=[("Cache-Control", "no-store")])
                if not VIEW_ONLY:  # view only: the map as it was last built, nothing rebuilt
                    subprocess.run([sys.executable, os.path.join(here, "build_structure.py")], capture_output=True, timeout=120)
                sys.path.insert(0, here)
                import build_structure
                page = build_structure.page_with(json.load(open(os.path.join(here, "structure.json"))))
                body = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
                        'initial-scale=1,viewport-fit=cover"></head><body>' + page + "</body></html>")
                return self.send(body.encode(), "text/html; charset=utf-8", extra=[("Cache-Control", "no-store")])
            if address.path == "/api/pipeline":  # developer mode: the pipeline as nodes (pipeline_graph.py)
                import pipeline_graph
                return self.answer(pipeline_graph.graph())
            if address.path == "/api/projects":
                return self.answer(projects())
            if address.path == "/api/project":
                return self.answer(state(query.get("name", [""])[0]))
            if address.path == "/api/chat":
                return self.answer(chat_state(query.get("name", [""])[0]))
            if address.path.startswith("/source/"):
                plan = json.load(open(plan_path(address.path.split("/")[2])))
                sources = plan.get("sources") or [plan["source"]]
                return self.file(os.path.join(PROJECT, sources[int(query.get("i", ["0"])[0]) % len(sources)]))
            if address.path.startswith("/files/"):
                name, rel = address.path[len("/files/"):].split("/", 1)
                folder = os.path.realpath(os.path.join(ROOT, name))
                path = os.path.realpath(os.path.join(folder, urllib.parse.unquote(rel)))
                if not path.startswith(folder + os.sep) or (os.path.basename(path) not in SERVABLE
                                                            and not FACE_FILE.match(os.path.basename(path))):
                    return self.answer({"error": "not allowed"}, 403)
                if query.get("light") == ["1"] and path.endswith(".glb") and os.path.isfile(path):
                    sent = light_copy(path)  # the model itself while its light copy is being made: not kept in the cache
                    return self.file(sent, keep=sent != path or os.path.isfile(path[:-4] + ".light.none"))
                return self.file(path)
            return self.answer({"error": "no such page"}, 404)
        except ValueError as e:
            return self.answer({"error": str(e)}, 404)

    def do_POST(self):
        """/api/part {project, id, field, value}: a part's prompt (or name, what) changed on the page.
        /api/say {project, text, action?, part?}: a message in the chat, or a button pressed."""
        if not self.logged_in():
            return
        try:
            if VIEW_ONLY:  # nothing is changed, made or deleted from this page
                return self.answer({"error": "view only: this page shows the projects, nothing can be changed here"}, 403)
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if urllib.parse.urlparse(self.path).path == "/api/restore":
                return self.answer({"project": restore(data.get("trashed"))})
            if urllib.parse.urlparse(self.path).path == "/api/delete":
                return self.answer({"done": delete(data.get("project", ""), data.get("what"), data.get("target"))})
            if urllib.parse.urlparse(self.path).path == "/api/place":
                place_by_hand(data.get("project", ""), data.get("id"), data.get("manual"))
                return self.answer({"saved": True})
            if urllib.parse.urlparse(self.path).path == "/api/new":
                if data.get("model"):  # the scenario's second choice: an own 3D model
                    return self.answer({"name": new_model_project(data.get("name"), data.get("model"), data.get("rig"))})
                return self.answer({"name": new_project(data.get("name"), data.get("files"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit":
                return self.answer({"edit": new_edit(data.get("project", ""), data.get("part"), data.get("change"), data.get("picture"),
                                                     data.get("kind"), data.get("where"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_draft":
                return self.answer({"edit": edit_draft(data.get("project", ""), data.get("from"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_start":
                return self.answer({"edit": edit_start(data.get("project", ""), data.get("edit"), data.get("prompt"),
                                                       data.get("picture"), data.get("kind"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_paint":
                if data.get("ai"):
                    return self.answer({"points": edit_paint_ai(data.get("project", ""), data.get("edit"))})
                return self.answer({"points": edit_paint(data.get("project", ""), data.get("edit"), data.get("strokes"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_box":
                return self.answer({"points": edit_box(data.get("project", ""), data.get("edit"), data.get("index", 0),
                                                       data.get("centre"), data.get("box"), data.get("mask"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_point":
                return self.answer({"points": edit_point(data.get("project", ""), data.get("edit"), data.get("add"),
                                                         data.get("remove"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_confirm":
                return self.answer({"points": edit_confirm(data.get("project", ""), data.get("edit"), data.get("step"),
                                                           data.get("on", True))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_faces":
                return self.answer({"going": edit_faces(data.get("project", ""), data.get("edit"), data.get("seed"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_show":
                return self.answer({"shown": edit_show(data.get("project", ""), data.get("edit"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_decide":
                return self.answer({"kept": edit_decide(data.get("project", ""), data.get("edit"), data.get("keep"))})
            if urllib.parse.urlparse(self.path).path == "/api/edit_go":
                if data.get("mask") is not None:
                    edit_box(data.get("project", ""), data.get("edit"), 0, None, None, data.get("mask"))
                edit_go(data.get("project", ""), data.get("edit"))
                return self.answer({"going": True})
            if urllib.parse.urlparse(self.path).path == "/api/say":
                say(data.get("project", ""), data.get("text", ""), data.get("action"), data.get("part"), data.get("files"))
                return self.answer({"saved": True})
            if urllib.parse.urlparse(self.path).path != "/api/part":
                return self.answer({"error": "no such page"}, 404)
            if data.get("field") not in EDITABLE:
                return self.answer({"error": f"{data.get('field')!r} can't be changed here"}, 400)
            path = plan_path(data.get("project", ""))
            plan = json.load(open(path))
            part = next((p for p in plan["parts"] if p["id"] == data.get("id")), None)
            if part is None:
                return self.answer({"error": f"no part {data.get('id')!r}"}, 404)
            with LOCK:
                plan = json.load(open(path))
                part = next(p for p in plan["parts"] if p["id"] == data.get("id"))
                part[data["field"]] = str(data.get("value", ""))
                save(path, plan)
            return self.answer({"saved": True})
        except (ValueError, json.JSONDecodeError, OSError) as e:
            return self.answer({"error": str(e)}, 400)


VIEW_ONLY = False  # --view-only: a guest's page (the server refuses every change; the page hides its controls)
VIEW_ONLY_HEAD = """<style>
  #new, #del, #composer, #editpanel, #reset, .buttons, details.prompt { display: none !important; }
  #viewonly { position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%); z-index: 50; padding: 8px 16px;
    border-radius: 999px; background: var(--raised, #2b2f36); color: var(--text, #e8e6e1); border: 1px solid var(--line, #444); font: 14px/1.3 system-ui,
    sans-serif; box-shadow: 0 2px 10px rgba(0,0,0,.25); pointer-events: none; }
</style>
<script>addEventListener("DOMContentLoaded", () => { const b = document.createElement("div"); b.id = "viewonly";
  b.textContent = "View only: you can look at every project, its chat and its 3D models"; document.body.append(b); });</script>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--host", default="127.0.0.1", help="where it listens: 0.0.0.0 for every network (only with "
                                                        "--accounts), e.g. http://nc.hcigroup.de:8780/")
    p.add_argument("--accounts", action="store_true", help="only who logs in with an account of accounts.py")
    p.add_argument("--view-only", action="store_true", help="only show the projects: no uploads, edits, chat or deleting "
                                                             "(for a guest, e.g. on port 8781 next to the full page)")
    p.add_argument("--say", nargs=2, metavar=("PROJECT", "TEXT"), help="write in the chat as the Inpainting page, and stop")
    p.add_argument("--part", help="with --say: the part it is about")
    p.add_argument("--read", metavar="PROJECT", help="print the chat (what you wrote, and what is asked for), and stop")
    a = p.parse_args()
    if a.say:
        return inpainting_says(a.say[0], a.say[1].replace("\\n", "\n"), a.part)
    if a.read:
        st = chat_state(a.read)
        for m in st["messages"][-15:]:
            print(f"[{m['n']}] {m['who']}: {m['text'][:300]}")
        for r in st["waiting"]:
            print("ASKED:", json.dumps(r, ensure_ascii=False)[:300])
        return
    global VIEW_ONLY, ACCOUNTS
    VIEW_ONLY, ACCOUNTS = a.view_only, a.accounts
    if a.host not in ("127.0.0.1", "localhost") and not a.accounts:
        sys.exit("--host other than 127.0.0.1 only with --accounts: without a login anyone on the network could change "
                 "the projects and start the GPU")
    if a.accounts:
        import accounts
        if not accounts.read():
            sys.exit("--accounts, but there is no account: make one with accounts.py add <name>")
    server = ThreadingHTTPServer((a.host, a.port), Page)
    print(f"The Inpainting page{' (view only)' if VIEW_ONLY else ''}{' (login)' if ACCOUNTS else ''}: "
          f"http://{a.host}:{a.port}   ({len(projects())} projects in {ROOT}; Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
