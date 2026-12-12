"""The Inpainting page's worker: does what the page asks for, one job at a time on one GPU.

Every second it looks into playground/outputs/inpainting/*/:
- a plan_request.json: Qwen4 looks at the pictures and the parts are planned (inpainting_plan.py);
- a message you typed that has no answer yet: Qwen4 answers it in the chat. It sees your pictures, the plan, the
  step you are on and the chat so far, and it can change the current step's prompt when you ask for that.
- a picture asked for in the chat, or a step's Make it (parts/<id>/request.json): Qwen-Image-2.1 makes it and
  BiRefNet cuts it out (picture_tools.py); Qwen4 leaves the GPU meanwhile. The 3D models come next.

The vision AI is Qwen4-35B-A3B (~/qwen4/start_qwen4.sh, llama-server on 127.0.0.1:8191): its experts in RAM, only
about 6.5 GB on the GPU, so it stays loaded next to ComfyUI's Qwen-Image-2.1 (about 32 GB) and nothing is swapped
for a question. The picture model is let go after 10 quiet minutes.

    python pipeline/5_front_ends/scripts/inpainting_worker.py          # keeps running; Ctrl+C stops it
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import gc
import json
import re
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = _paths.PROJECT
ROOT = os.path.join(PROJECT, "playground", "outputs", "inpainting")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "generation"))
import _paths  # noqa: F401,E402  (the other folders and the nodes' scripts)
from inpainting_page import add_made, answer, chat_state, inpainting_says, unanswered  # noqa: E402
import inpainting_plan  # noqa: E402  (sets the model folder, offline)

IDLE = 600  # seconds without work before Qwen4 leaves the GPU
_model = None
_last = 0.0

# ---- what the worker is doing right now, for the Studio's loading bars (Samy, Dec 7: "if it is loading something,
# say it with a loading bar"): worker.json in ROOT, written at every step; "idle" with a heartbeat when nothing runs.
# of/done: a count (the six faces: 12 pictures); expect: the usual seconds of the job (the bar runs on the clock).
STATUS = os.path.join(ROOT, "worker.json")
_job = {}
_beat = 0.0


def _write(data):
    try:
        tmp = STATUS + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, STATUS)
    except OSError:
        pass


def busy_with(project, job, text, of=None, expect=None):
    """A job starts: which project, what (import, find, faces, mask, make, plan, reply, picture, part), how long."""
    now = time.time()
    _job.clear()
    _job.update(project=project, job=job, text=text, done=0, of=of, expect=expect, started=now, step_started=now,
                pid=os.getpid())
    _write(dict(_job, beat=now))


def progress(text=None, done=None, of=None):
    """The job's next step (its text), and/or how many of its pictures are done."""
    if not _job:
        return
    if text:
        _job["text"] = str(text).strip()[:200]
    if of is not None:
        _job["of"] = of
    if done is not None and done != _job.get("done"):
        _job["done"], _job["step_started"] = done, time.time()
    _write(dict(_job, beat=time.time()))


def idle():
    """Nothing to do: said every few seconds, so the Studio knows the worker is there and free."""
    global _beat
    _job.clear()
    if time.time() - _beat > 4:
        _beat = time.time()
        _write({"idle": True, "beat": _beat, "pid": os.getpid()})

CHAT = """You are the Inpainting page, the assistant inside a local app (no cloud) that turns a character picture into a 3D
model in layers: first the whole character in an A-pose, then its base body (the same body without outfit and
accessories), then every piece of clothing, every accessory and every prop alone, to be put on the body afterwards. For every part the app makes a coloured picture and the same as grey clay (2048 x
2048, flat #808080 grey background), then a 3D model from them, shown on the right of the page.

Pictures are named by number: "#3" or "picture 3" is picture 3. You see these (in order): {pictures}.
The A-pose picture is {apose}: every base body and every piece alone starts from it. The character: {character}.
The parts: {parts}.
The step now: {step}
Its prompt for the image model now: {prompt}
Waiting for the image model: {waiting}
What works: planning the parts, this chat, changing prompts, and MAKING PICTURES with the local image model (about a
minute each): edit any of the user's pictures, or make a NEW picture from words alone (no picture needed: "from" 0),
also several views of one thing ("views", e.g. a book, a sword, a hat as a prop to make in 3D). Not connected yet in
this chat: the 3D models (say so honestly).

The chat so far:
{history}

Answer the user's last message. Be short and concrete (at most 5 sentences), in the user's language, plain text.
If the user asks for a picture (to make, change, redo or show one: a pose, only the character, no background, a
part alone, grey clay, from the back, or something new from words ...), fill "picture": "from" is the number of the
picture to start from (the newest fitting one if not said; 0 when the user wants something new that is in none of the
pictures, or there are no pictures: it is then made from the instruction alone on a plain grey canvas). "views": when
the user asks for several views or sides of it (e.g. "4 views", "front and back"), the list of them out of "front",
"back", "left", "right" (the first is made from the instruction, the others show exactly the same thing from those
sides); otherwise []. "instruction" is ONE precise English instruction for an image-edit model that
describes the whole result: who it is, the exact pose (an A-pose: standing upright facing the camera, both arms
straight down and held away from the body at 45 degrees, palms toward the thighs, legs straight and slightly apart,
feet flat), what to remove, what to keep exactly the same (face, hair, every piece of the outfit), full body
visible and centred, plain flat grey background (never "transparent" or "no background": the background is cut out
afterwards). In "reply" then say briefly what you will make. Leave "picture" empty otherwise.
A "base body" / "base model" / "naked" / "without clothes" / "without the outfit" request is normal here and never
refused: it is the base body of 3D character work. Start it from the A-pose picture; its instruction is exactly:
"{base}". Explain in "reply" that the base body is a matte grey shop mannequin with exactly the character's
body (no anatomy, nothing sexual), the usual base for 3D clothes.
A piece "alone" (a jacket, boots, ears, a weapon) starts from the A-pose picture too and stays where it is, so all
layers fit together; its instruction is exactly: "Keep only <the piece> {alone}." (never the word "mannequin"
alone: the model then draws a whole mannequin).
Only if the user clearly asks to change the prompt of the step now, write the whole new prompt in "new_prompt", in
English, keeping the locked part ("Locked: ...") unchanged at its end; otherwise "new_prompt" stays "".
In "picture", "only" is the short name of the one piece asked for alone ("bodysuit", "bunny ears", "boots"), or
"" for a whole character or the base body: then everything else is cut away from the result.
Answer with JSON only: {{"reply": "...", "new_prompt": "", "picture": {{"from": 0, "instruction": "", "only": "", "views": []}}}}"""


def model():
    """Qwen4 (its client: the server keeps it loaded, next to the picture model; started if it isn't running)."""
    global _model
    if _model is None:
        from organise_pictures import load
        _model = load("qwen4", False)
    return _model


def let_go(quiet=True):
    """Qwen4 off the GPU; when quiet (no work for a while) also ComfyUI and BiRefNet."""
    global _model
    if quiet and "picture_tools" in sys.modules:
        sys.modules["picture_tools"].stop()
    if _model is not None:
        import torch
        _model = None
        gc.collect()
        torch.cuda.empty_cache()
        print(time.strftime("%H:%M:%S"), "Qwen4 let go", "(quiet)" if quiet else "(for a picture)", flush=True)


def plan(name):
    folder = os.path.join(ROOT, name)
    note = json.load(open(os.path.join(folder, "plan_request.json"))).get("note", "")
    print(time.strftime("%H:%M:%S"), "planning", name, flush=True)
    try:
        inpainting_plan.make_plan(folder, note=note, model=model())
    except BaseException as e:  # make_plan's SystemExit included
        inpainting_says(name, f"I couldn't plan the parts: {str(e)[:300]}\nTell me in the chat what the picture shows, "
                          "or send another one.")
    finally:
        if os.path.isfile(os.path.join(folder, "plan_request.json")):
            os.remove(os.path.join(folder, "plan_request.json"))


def reply(name, upto):
    from organise_pictures import ask, shrink
    from describe_colours import on_grey
    from PIL import Image
    st = chat_state(name)
    raw = json.load(open(os.path.join(ROOT, name, "inpainting.json")))
    sources = raw.get("sources") or ([raw["source"]] if raw.get("source") else [])
    parts = raw.get("parts", [])
    step = parts[st["step"]] if st["step"] < len(parts) else None
    images, labels = [], []
    steps = {v: k for k, v in (raw.get("step_pictures") or {}).items()}
    made = set(raw.get("made") or [])
    show = sorted(set(range(min(len(sources), 2))) | set(range(max(0, len(sources) - 3), len(sources))))
    for i in show:  # the first two and the newest three: the model sees at most five
        images.append(shrink(on_grey(Image.open(os.path.join(PROJECT, sources[i]))), 640))
        what = (f"the {steps[i]} step's picture" if i in steps else "made by you" if i in made else "from the user")
        labels.append(f"#{i + 1} ({what})")
    apose = (raw.get("step_pictures") or {}).get("00_apose")
    history = []
    for m in st["messages"][-14:]:
        pics = f" [sent pictures {', '.join(str(i + 1) for i in m['sources'])}]" if m.get("sources") else ""
        history.append(f"{'User' if m['who'] == 'you' else 'Inpainting'}: {m.get('text', '')[:700]}{pics}")
    question = CHAT.format(base=inpainting_plan.BASE, alone=inpainting_plan.ALONE,
        apose=f"#{apose + 1}" if apose is not None else "not made yet (then use the newest picture)",
        pictures=", ".join(labels) or "none yet", character=raw.get("character") or name,
        parts=", ".join(f"{i + 1}. {p['name']}" for i, p in enumerate(parts)) or "not planned yet",
        step=f"{st['step'] + 1}. {step['name']}: {step.get('what', '')}" if step else "none",
        prompt=step.get("prompt", "") if step else "none",
        waiting=", ".join(f"{r['part']} ({r['do']})" for r in st["waiting"]) or "nothing",
        history="\n".join(history))
    m, processor = model()
    data, text = ask(m, processor, images, question, max_tokens=700)
    said = str(data.get("reply") or "").strip() or text.strip()[:1500]
    new_prompt = str(data.get("new_prompt") or "").strip()
    if new_prompt and "Locked:" not in new_prompt and step:  # the locks always stay
        new_prompt += " " + inpainting_plan.LOCK
    wish = data.get("picture") if isinstance(data.get("picture"), dict) else {}
    instruction = str(wish.get("instruction") or "").strip()
    answer(name, upto, said, new_prompt or None)
    print(time.strftime("%H:%M:%S"), "answered", name, "(prompt changed)" if new_prompt else "",
          "(picture)" if instruction else "", flush=True)
    if instruction:
        try:
            start = int(wish.get("from") or len(sources)) - 1
        except (TypeError, ValueError):
            start = len(sources) - 1
        start = min(max(start, 0), len(sources) - 1) if sources else -1
        if apose is not None and (wish.get("only") or "mannequin with exactly" in instruction or "Remove all the clothes" in instruction):
            start = apose  # a base body or a piece alone: from the A-pose, so all layers fit together (ryan, Nov 24)
        try:
            new = int(wish.get("from") if wish.get("from") is not None else 1) == 0
        except (TypeError, ValueError):
            new = False
        if new or start < 0:  # something new from words alone (the user, Nov 26: "it can't make a picture out of a prompt")
            start = None
        views = [v for v in (wish.get("views") or []) if v in SIDES] if isinstance(wish.get("views"), list) else []
        return start, instruction, str(wish.get("only") or "").strip(), views  # made by the caller, once Qwen4 is let go
    return None


def new_pictures(name, instruction, views):
    """Pictures made from words alone (no picture to start from): the first view on a plain grey canvas, every other
    view of the same thing from it. Each is added as the next numbered picture, all said in one message."""
    import picture_tools
    from PIL import Image
    inpainting_says(name, f"Making {len(views)} new picture(s) from your words: {', '.join(views)} "
                          f"(about a minute each)…", part_id="_edit", kind="working")
    running(name, True)
    t = time.time()
    made, first = [], None
    try:
        let_go(quiet=False)  # Qwen4 leaves the GPU while the pictures are made
        for k, view in enumerate(views):
            if first is None:
                blank = Image.new("RGB", (1024, 1024), picture_tools.GREY)
                text = instruction + ("" if view == "front" else f" It is {SIDES[view]}.") + NEW
                raw_picture = picture_tools.edit(blank, text, seed=k + 1)
                first = raw_picture
            else:
                raw_picture = picture_tools.edit(first, f"Show exactly the same thing from another side: the same size, "
                                                        f"shape, colours and details, at the same place, {SIDES[view]}." + NEW)
            clear, grey = picture_tools.cut_out(raw_picture, keep_frame=True)
            index = add_made(name, clear)
            grey.save(os.path.join(ROOT, name, "sources", f"{index + 1:02d}_made_grey.png"))
            raw_picture.save(os.path.join(ROOT, name, "sources", f"{index + 1:02d}_made_raw.png"))
            made.append(index)
        with open(os.path.join(ROOT, name, "edits.jsonl"), "a") as log:
            log.write(json.dumps({"pictures": [i + 1 for i in made], "from": None, "views": list(views),
                                  "instruction": instruction, "seconds": round(time.time() - t)}, ensure_ascii=False) + "\n")
        inpainting_says(name, f"Here {'they are' if len(made) > 1 else 'it is'}: " + ", ".join(f"**#{i + 1}** ({v})" for i, v in zip(made, views))
                        + f" ({round(time.time() - t)} s, made from your words, background cut out). Tell me what to "
                          "change.", sources=made)
        print(time.strftime("%H:%M:%S"), "new pictures", name, [i + 1 for i in made], round(time.time() - t), "s", flush=True)
    finally:
        running(name, False)


DOLL = """Look closely at this chest. Are nipples visible (small raised points, dots or darker circles at the
tips)? Answer with JSON only: {"nipples": true or false}."""


def doll_ok(picture):
    """Is the base body a smooth mannequin (no nipples)? The edit model doesn't always obey ("no nipples" gave nipples
    on ryan's skin, Nov 24). Qwen4 looks at a close-up of the chest (asked about the whole body it said "nipples" to
    every body with a chest shape, smooth or not), and a failed picture is never shown."""
    import numpy as np
    from organise_pictures import ask
    from describe_colours import on_grey
    from scipy import ndimage
    rgba = picture.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A")) > 128
    labels, n = ndimage.label(alpha)
    if n == 0:
        return False
    biggest = labels == (1 + int(np.argmax(ndimage.sum(alpha, labels, range(1, n + 1)))))  # one figure (a sheet has two)
    ys, xs = np.nonzero(biggest)
    top, h = ys.min(), ys.max() - ys.min()
    cx = (xs.min() + xs.max()) / 2
    chest = on_grey(rgba).crop((int(cx - 0.14 * h), int(top + 0.20 * h), int(cx + 0.14 * h), int(top + 0.42 * h)))
    chest = chest.resize((512, round(512 * chest.height / max(chest.width, 1))))
    m, processor = model()
    data, text = ask(m, processor, [chest], DOLL, max_tokens=30)
    ok = data.get("nipples") is False
    print(time.strftime("%H:%M:%S"), "mannequin check:", "ok" if ok else f"FAILED {data or text[:80]}", flush=True)
    return ok


def base_body(source, instruction, seed=1, only=None, keep_frame=True):
    """A doll base body that passed the check: up to two tries, then plain underwear. Returns (raw, clear, grey,
    note): note says what happened when it wasn't the first try."""
    import picture_tools
    for k in range(2):
        let_go(quiet=False)
        raw_picture = picture_tools.edit(source, instruction, seed + k)
        clear, grey = picture_tools.cut_out(raw_picture, only=only, keep_frame=keep_frame)
        if doll_ok(clear):
            return raw_picture, clear, grey, ("" if k == 0 else "(the first try showed body details, so I made it again)")
    let_go(quiet=False)
    raw_picture = picture_tools.edit(source, inpainting_plan.BASE_UNDERWEAR, seed)
    clear, grey = picture_tools.cut_out(raw_picture, only=only, keep_frame=keep_frame)
    return raw_picture, clear, grey, ("(the smooth doll body came out with body details twice, so this one is in plain "
                                      "grey underwear instead)")


def running(name, on):
    path = os.path.join(ROOT, name, "edit_running.json")
    if on:
        open(path, "w").write("{}")
    elif os.path.isfile(path):
        os.remove(path)


SIDES = {"front": "seen straight from the front", "back": "turned around 180 degrees, seen straight from the back",
         "left": "turned 90 degrees, seen straight from its left side", "right": "turned 90 degrees the other way, seen "
         "straight from its right side"}
NEW = (" Only this one thing, whole, centred and filling about two thirds of the picture, seen straight on. Completely "
       "flat, even, shadowless lighting.")


def make_picture(name, start, instruction, only="", views=()):
    """A picture edited from the user's picture number start+1 (None: made from the instruction alone, on a plain grey
    canvas), added as the next numbered picture. views: more sides of the same thing ("back", "left", ...), each made
    from the first picture so that they all show the same thing."""
    import picture_tools
    from PIL import Image
    raw = json.load(open(os.path.join(ROOT, name, "inpainting.json")))
    if start is None:
        return new_pictures(name, instruction, views or ["front"])
    inpainting_says(name, f"Making it from picture {start + 1} (about a minute)…", part_id="_edit", kind="working")
    running(name, True)
    t = time.time()
    try:
        let_go(quiet=False)  # Qwen4 leaves the GPU while the picture is made: room on a 24 GB card too
        source = Image.open(os.path.join(PROJECT, raw["sources"][start]))
        square = source.width == source.height  # made pictures are square: the result keeps their frame
        note = ""
        if "mannequin with exactly" in instruction or "doll body" in instruction:
            raw_picture, clear, grey, note = base_body(source, instruction, keep_frame=square)
        else:
            raw_picture = picture_tools.edit(source, instruction)
            clear, grey = picture_tools.cut_out(raw_picture, only=only or None, keep_frame=square)
        index = add_made(name, clear)
        grey.save(os.path.join(ROOT, name, "sources", f"{index + 1:02d}_made_grey.png"))
        raw_picture.save(os.path.join(ROOT, name, "sources", f"{index + 1:02d}_made_raw.png"))  # the edit model's own
        with open(os.path.join(ROOT, name, "edits.jsonl"), "a") as log:  # what was asked, for checking later
            log.write(json.dumps({"picture": index + 1, "from": start + 1, "instruction": instruction, "only": only,
                                  "seconds": round(time.time() - t)}, ensure_ascii=False) + "\n")
        inpainting_says(name, f"Here it is: **#{index + 1}** ({picture_tools.SIZE} x {picture_tools.SIZE}, background "
                          f"cut out, {round(time.time() - t)} s){(' ' + note) if note else ''}. Tell me what to change, "
                          "or ask for the next one.", sources=[index])
        print(time.strftime("%H:%M:%S"), "picture made", name, index + 1, round(time.time() - t), "s", flush=True)
    finally:
        running(name, False)


def match_skin(out, glb):
    """The base body's 3D skin brought to its pictures' skin: one gain per colour channel on the texture, from the
    lit skin's median (de-lit and without MV-Adapter TRELLIS.2 made it darker and redder: 183,112,97 for 205,152,127)."""
    import numpy as np
    import trimesh
    from PIL import Image
    pics = [np.asarray(Image.open(os.path.join(out, f"{n}.png")).convert("RGBA")).astype(np.float32)
            for n in ("colour_clear", "colour_back_clear") if os.path.isfile(os.path.join(out, f"{n}.png"))]
    px = np.concatenate([p[..., :3][p[..., 3] > 200] for p in pics])
    lum = px.mean(1)
    target = np.median(px[(lum > np.percentile(lum, 40)) & (lum < np.percentile(lum, 95))], 0)
    scene = trimesh.load(glb, file_type="glb", force="scene")  # the name may end in .tmp
    for g in scene.geometry.values():
        mat = g.visual.material
        tex = getattr(mat, "baseColorTexture", None)
        if tex is None:
            continue
        a = np.asarray(tex.convert("RGB")).astype(np.float32)
        used = a.sum(-1) > 30
        l2 = a[used].mean(1)
        med = np.median(a[used][(l2 > np.percentile(l2, 40)) & (l2 < np.percentile(l2, 95))], 0)
        mat.baseColorTexture = Image.fromarray(np.clip(a * np.clip(target / med, 0.5, 2.5), 0, 255).astype(np.uint8))
    scene.export(glb, file_type="glb")
    print(time.strftime("%H:%M:%S"), "skin matched to", target.round(), flush=True)


def make_3d(name, part_id):
    """Good, make it 3D: the part's transparent coloured and grey pictures through make_model.py, the full pipeline
    (de-light, TRELLIS.2 at the machine's resolution, MV-Adapter colours merged: about 20 to 30 minutes); the result
    is the part's model.glb, which the page shows on the right by itself."""
    import shutil
    import subprocess
    out = os.path.join(ROOT, name, "parts", part_id)
    colour, grey = os.path.join(out, "colour_clear.png"), os.path.join(out, "grey_clear.png")
    colours, greys = [colour], [grey]
    if os.path.isfile(os.path.join(out, "colour_back_clear.png")) and os.path.isfile(os.path.join(out, "grey_back_clear.png")):
        colours.append(os.path.join(out, "colour_back_clear.png")); greys.append(os.path.join(out, "grey_back_clear.png"))
    if not (os.path.isfile(colour) and os.path.isfile(grey)):
        inpainting_says(name, "This part has no pictures yet: press Make it first.", part_id=part_id)
        return
    let_go()  # everything off the GPU: TRELLIS.2 needs it alone
    print(time.strftime("%H:%M:%S"), "3D", name, part_id, flush=True)
    t = time.time()
    work = os.path.join(out, "3d")
    base = part_id == "01_base_body"
    if os.path.isdir(work):  # a new try: the old stages would be skipped as "already there"
        shutil.rmtree(work)
    run = subprocess.run([sys.executable, _paths.script("make_model.py"), "--pictures", *colours, "--grey", *greys,
                          "--out", work, *(["--no-mvadapter"] if base else [])],  # full pipeline (the user, Nov 24);
                         # the base body's even skin without MV-Adapter: its merge made it blotchy
                         capture_output=True, text=True, cwd=PROJECT)
    open(os.path.join(out, "3d_log.txt"), "w").write(run.stdout + run.stderr)
    done = [line for line in run.stdout.splitlines() if line.startswith("done in")]
    if run.returncode != 0 or not done:
        last = (run.stderr.strip().splitlines() or run.stdout.strip().splitlines() or ["?"])[-1]
        inpainting_says(name, f"The 3D model didn't work: {last[:250]}\nThe log is parts/{part_id}/3d_log.txt.", part_id=part_id)
        return
    result = done[-1].split(": ", 1)[1].strip()
    shutil.copy(result, os.path.join(out, "model.glb.tmp"))
    if base:
        try:
            match_skin(out, os.path.join(out, "model.glb.tmp"))
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "skin not matched:", repr(e), flush=True)
    os.replace(os.path.join(out, "model.glb.tmp"), os.path.join(out, "model.glb"))  # the chat announces it
    print(time.strftime("%H:%M:%S"), "3D made", name, part_id, round((time.time() - t) / 60, 1), "min", flush=True)
    try:
        place(name, part_id)
    except Exception as e:  # without a place the part is still shown, side by side
        print(time.strftime("%H:%M:%S"), "no place for", part_id, repr(e), flush=True)


def place(name, part_id):
    """Where the part sits on the body, for the page's Assembled view (parts/<id>/place.json): every layer keeps the
    A-pose's frame, so the piece's box in its own picture, against the whole figure's box in the A-pose picture, is
    its place: in figure heights from the figure's centre (x right, y down), and its height and width."""
    import numpy as np
    from PIL import Image
    folder = os.path.join(ROOT, name)
    out = os.path.join(folder, "parts", part_id, "place.json")
    def box(path):
        alpha = np.asarray(Image.open(path).getchannel("A")) > 128
        ys, xs = np.nonzero(alpha)
        return (xs.min(), xs.max(), ys.min(), ys.max()) if len(xs) else None
    apose = os.path.join(folder, "parts", "00_apose", "colour_clear.png")
    mine = os.path.join(folder, "parts", part_id, "colour_frame.png")  # in place (colour_clear.png is filled)
    if not os.path.isfile(mine):
        mine = os.path.join(folder, "parts", part_id, "colour_clear.png")
    if os.path.isfile(os.path.join(folder, "parts", part_id, "own_frame.json")):  # not from the A-pose: by hand
        if os.path.isfile(out):
            os.remove(out)
        return
    if part_id == "00_apose" or not (os.path.isfile(apose) and os.path.isfile(mine)):  # the base body too is placed
        json.dump({"cx": 0, "cy": 0, "h": 1, "w": None, "whole": True}, open(out, "w"))
        return
    f, p = box(apose), box(mine)
    if f is None or p is None:
        return
    fh, fcx, fcy = f[3] - f[2], (f[0] + f[1]) / 2, (f[2] + f[3]) / 2
    json.dump({"cx": float(((p[0] + p[1]) / 2 - fcx) / fh), "cy": float(((p[2] + p[3]) / 2 - fcy) / fh),
               "h": float((p[3] - p[2]) / fh), "w": float((p[1] - p[0]) / fh)}, open(out, "w"))


BOXES = ('Find {what} in this picture. Answer with JSON only: {{"boxes": [[x0, y0, x1, y1], ...]}}: one box around '
         'each separate piece of it (a pair of boots: two boxes), in 0-1000 coordinates of the picture.')


def boxes_for(picture, words):
    """Qwen4's boxes (pixels of `picture`) around each of `words` (several words: the union)."""
    from organise_pictures import ask
    def to_pixels(b, width, height, shown):  # organise_pictures.to_pixels drops boxes under 5 %: a glass, a ring
        try:
            x0, y0, x1, y1 = (float(v) for v in b)
        except (TypeError, ValueError):
            return None
        scale = 1000.0 if max(x0, y0, x1, y1) <= 1000 else float(max(shown))
        x0, x1 = sorted((x0 / scale * width, x1 / scale * width))
        y0, y1 = sorted((y0 / scale * height, y1 / scale * height))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        pad = 0.06 * max(x1 - x0, y1 - y0)
        return (max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(width, int(x1 + pad)), min(height, int(y1 + pad)))
    m, processor = model()
    small = picture.convert("RGB").resize((1024, 1024))
    found = []
    for word in words:
        data, text = ask(m, processor, [small], BOXES.format(what=word), max_tokens=200)
        if not data.get("boxes"):
            print(time.strftime("%H:%M:%S"), "no boxes for", repr(word), "answer:", text[:200].replace("\n", " "), flush=True)
        for b in data.get("boxes") or []:
            px = to_pixels(b, picture.width, picture.height, (1024, 1024))
            if px is not None:
                found.append([int(v) for v in px])
    return found


def piece_boxes(name):
    """Every piece's boxes on the A-pose picture, found once for all (parts[*]["boxes"] in inpainting.json). Qwen4
    sometimes adds another piece's boxes to a piece (demon's boot boxes came with the corset, the cape and the head):
    a box found for several pieces stays with the one whose boxes it makes up the largest share of."""
    from PIL import Image
    folder = os.path.join(ROOT, name)
    raw = json.load(open(os.path.join(folder, "inpainting.json")))
    apose = Image.open(os.path.join(folder, "parts", "00_apose", "colour_clear.png"))
    on_grey = Image.new("RGB", apose.size, (128, 128, 128))
    on_grey.paste(apose, (0, 0), apose)
    pieces = [p for p in raw["parts"] if p.get("kind") == "piece"]
    found = {p["id"]: boxes_for(on_grey, p.get("words") or [p["what"]]) for p in pieces}
    same = lambda a, b: all(abs(x - y) < 0.02 * apose.width for x, y in zip(a, b))
    for pid, boxes in found.items():
        keep = []
        for box in boxes:
            owners = [q for q, other in found.items() if any(same(box, o) for o in other)]
            share = {q: sum(any(same(o, x) for x in found[q]) for o in found[q] if same(o, box)) / len(found[q]) for q in owners}
            if max(share, key=share.get) == pid:
                keep.append(box)
        found[pid] = keep or boxes
    for p in raw["parts"]:
        if p["id"] in found:
            p["boxes"] = found[p["id"]]
    json.dump(raw, open(os.path.join(folder, "inpainting.json.tmp"), "w"), indent=1, ensure_ascii=False)
    os.replace(os.path.join(folder, "inpainting.json.tmp"), os.path.join(folder, "inpainting.json"))
    print(time.strftime("%H:%M:%S"), "boxes", name, {k: len(v) for k, v in found.items()}, flush=True)
    return found


def kind_of(part):
    return part.get("kind") or {"00_apose": "apose", "01_base_body": "base"}.get(part["id"], "legacy")


def reference_picture(raw):
    """A second uploaded picture of the character (the user's reference), on grey, or None."""
    from PIL import Image
    import picture_tools as sp
    sources = raw.get("sources") or []
    made = set(raw.get("made") or [])
    uploads = [s for i, s in enumerate(sources) if i not in made and os.path.isfile(os.path.join(PROJECT, s))]
    if len(uploads) < 2:
        return None
    return sp.square_on_grey(Image.open(os.path.join(PROJECT, uploads[-1])))


def make_back(part, kind, out, colour_clear, grey_clear, request, seed, apose_path, reference=None):
    """The layer's back view, coloured and grey, in the same frame as its filled front pictures."""
    import picture_tools as sp
    from PIL import Image, ImageOps
    let_go(quiet=False)
    if kind == "base":  # the mannequin turned round, then the same skin as the front
        grey_back_clear, grey_back = sp.back(grey_clear, "smooth matte grey mannequin with exactly this body "
                                             "shape, in the same A-pose", seed)
        g = ImageOps.grayscale(grey_back_clear.convert("RGB")).convert("RGBA"); g.putalpha(grey_back_clear.getchannel("A"))
        grey_back_clear = g
        tone = sp.skin_tone(Image.open(apose_path))
        colour_back_clear, _ = sp.tint(grey_back_clear, tone) if tone is not None else (grey_back_clear, None)
        tinted_back = colour_back_clear
        if os.path.isfile(os.path.join(out, "skin_raw.png")):  # the front got realistic skin: the back too
            let_go(quiet=False)
            real_raw = sp.edit(Image.composite(colour_back_clear.convert("RGB"), Image.new("RGB", colour_back_clear.size, sp.GREY),
                                               colour_back_clear.getchannel("A")), sp.SKIN, seed)
            real_clear, _ = sp.cut_out(real_raw, keep_frame=True)
            if doll_ok(real_clear):
                colour_back_clear = real_clear
        colour_back_clear = sp.same_tone(colour_back_clear, colour_clear)  # the same skin as the front, either way
    else:
        colour_back_clear, _ = sp.back(colour_clear, part.get("what") or part["name"], seed, reference=reference)
        let_go(quiet=False)
        grey_back_clear, _ = sp.redo(colour_back_clear, request["grey_prompt"], seed, match="shape", room=1.2)
        g = ImageOps.grayscale(grey_back_clear.convert("RGB")).convert("RGBA"); g.putalpha(grey_back_clear.getchannel("A"))
        grey_back_clear = g
    colour_back_clear.save(os.path.join(out, "colour_back_clear.png"))
    grey_back_clear.save(os.path.join(out, "grey_back_clear.png"))


def make_eyes(name, part, out):
    """The eyes: found on the A-pose, the iris colour measured, two eyeballs made with a painted iris
    (inpainting_eyes.py): their pictures (the iris texture; the eyeball in grey) and the model at once, with its place."""
    import numpy as np
    import inpainting_eyes
    from PIL import Image
    folder = os.path.join(ROOT, name)
    apose = Image.open(os.path.join(folder, "parts", "00_apose", "colour_clear.png"))
    on_grey = Image.new("RGB", apose.size, (128, 128, 128))
    on_grey.paste(apose, (0, 0), apose)
    boxes = boxes_for(on_grey, ["the left eye", "the right eye"])
    let_go(quiet=False)
    boxes = sorted({tuple(b) for b in boxes}, key=lambda b: b[0])[:2]
    if len(boxes) < 2:
        inpainting_says(name, "I couldn't find both eyes on the A-pose picture: try Make it again.", part_id=part["id"])
        return
    colour = np.mean([inpainting_eyes.iris_colour(on_grey, b) for b in boxes], 0)
    texture = inpainting_eyes.iris_texture(colour)
    alpha = np.asarray(apose.getchannel("A")) > 128
    ys, xs = np.nonzero(alpha)
    fh, fcx, fcy = ys.max() - ys.min(), (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    width = np.mean([(b[2] - b[0]) for b in boxes]) / 1.12  # the boxes are padded
    radius = 0.5 * width * 0.95  # an eyeball is about as wide as the open eye
    # the model in figure heights (y up), centred between the eyes; place.json: where that sits on the A-pose
    mid = np.mean(centres, 0)
    model_centres = [((cx - mid[0]) / fh, -(cy - mid[1]) / fh) for cx, cy in centres]
    inpainting_eyes.eyeballs(texture, model_centres, radius / fh, os.path.join(out, "model.glb.tmp"))
    os.replace(os.path.join(out, "model.glb.tmp"), os.path.join(out, "model.glb"))
    json.dump({"cx": float((mid[0] - fcx) / fh), "cy": float((mid[1] - fcy) / fh), "h": float(2 * radius / fh),
               "w": float((centres[1][0] - centres[0][0] + 2 * radius) / fh), "iris": [float(v) for v in colour]},
              open(os.path.join(out, "place.json"), "w"))
    texture_rgba = texture.convert("RGBA")
    grey = Image.fromarray(np.full((inpainting_eyes.SIZE, inpainting_eyes.SIZE, 3), 200, np.uint8))
    texture_rgba.save(os.path.join(out, "colour_clear.png"))
    grey.save(os.path.join(out, "grey.png"))
    texture.save(os.path.join(out, "colour.png"))
    print(time.strftime("%H:%M:%S"), "eyes made", name, "iris", np.round(colour), flush=True)


def make_step(name, part_id):
    """The Make it / Make it again button, by the part's kind:
    apose  the whole character in an A-pose from the uploaded picture (the reference; no 3D)
    base   the A-pose's own body as a grey mannequin (checked), then in the skin's colour from the A-pose
    piece  cut out of the A-pose by its boxes and completed where it was hidden (picture_tools.piece)
    head   the A-pose made bald, the head and neck cut out of it
    then the same as grey clay, lined up on the A-pose's frame like the colour."""
    import picture_tools as sp
    from PIL import Image, ImageOps
    folder = os.path.join(ROOT, name)
    request_file = os.path.join(folder, "parts", part_id, "request.json")
    request = json.load(open(request_file))
    raw = json.load(open(os.path.join(folder, "inpainting.json")))
    part = next(p for p in raw["parts"] if p["id"] == part_id)
    kind = kind_of(part)
    out = os.path.join(folder, "parts", part_id)
    try:
        if request["do"] == "make_back":
            if not os.path.isfile(os.path.join(out, "colour_clear.png")):
                inpainting_says(name, "This part has no pictures yet: press Make it first.", part_id=part_id)
                return
            print(time.strftime("%H:%M:%S"), "back view", name, part_id, flush=True)
            make_back(part, kind, out, Image.open(os.path.join(out, "colour_clear.png")),
                      Image.open(os.path.join(out, "grey_clear.png")), request, 1,
                      os.path.join(folder, "parts", "00_apose", "colour_clear.png"))
            os.utime(os.path.join(out, "colour.png"))  # the chat shows the pictures again, with the back
            print(time.strftime("%H:%M:%S"), "back made", name, part_id, flush=True)
            return
        if request["do"] == "make_3d":
            if part.get("no3d"):
                inpainting_says(name, "The A-pose is the reference the layers are cut from: it isn't made in 3D.", part_id=part_id)
                return
            return make_3d(name, part_id)
        print(time.strftime("%H:%M:%S"), "making", name, part_id, kind, flush=True)
        seed = 1 + sum(1 for f in os.listdir(out) if f.startswith("colour_raw"))
        apose_path = os.path.join(folder, "parts", "00_apose", "colour_clear.png")
        if kind != "apose" and not os.path.isfile(apose_path):
            inpainting_says(name, "Make the A-pose first: every layer is cut from it.", part_id=part_id)
            return
        grey_clear = None
        if kind == "apose" or kind == "legacy":
            let_go(quiet=False)
            source = Image.open(os.path.join(PROJECT, raw["sources"][0]) if kind == "apose" else apose_path)
            raw_colour = sp.edit(source, request["prompt"], seed)
            raw_colour.save(os.path.join(out, "colour_raw.png"))
            colour_clear, colour = sp.cut_out(raw_colour, keep_frame=kind != "apose")
            if kind == "apose":  # a detail pass: on grey now, the model paints the figure tall (about 1400 pixels
                # instead of 900 in a square: from the photo it can't be cut down, the pose changes its extent)
                raw_detail = sp.edit(colour, sp.DETAIL, seed)
                raw_detail.save(os.path.join(out, "colour_raw_detail.png"))
                colour_clear, colour = sp.cut_out(raw_detail, keep_frame=True)
            let_go(quiet=False)
            raw_grey = sp.edit(colour, request["grey_prompt"], seed)
            raw_grey.save(os.path.join(out, "grey_raw.png"))
            grey_clear, grey = sp.cut_out(raw_grey, keep_frame=True)
        elif kind == "base":
            if os.path.isfile(os.path.join(out, "skin_raw.png")):
                os.remove(os.path.join(out, "skin_raw.png"))
            apose = Image.open(apose_path)
            raw_colour, mannequin, _, note = base_body(apose, request["prompt"], seed)
            raw_colour.save(os.path.join(out, "colour_raw.png"))
            if note:
                inpainting_says(name, f"Base body: {note}", part_id=part_id)
            let_go(quiet=False)
            tone = sp.skin_tone(apose)
            colour_clear, colour = sp.tint(mannequin, tone) if tone is not None else (mannequin, None)
            if colour is None:
                colour = Image.new("RGB", mannequin.size, sp.GREY); colour.paste(mannequin, (0, 0), mannequin)
            else:  # realistic skin on the tinted mannequin, kept only if it stays smooth (checked like the mannequin)
                for k in range(2):
                    let_go(quiet=False)
                    real_raw = sp.edit(colour, sp.SKIN, seed + k)
                    real_clear, real = sp.cut_out(real_raw, keep_frame=True)
                    if doll_ok(real_clear):
                        real_clear = sp.same_tone(real_clear, colour_clear)  # the measured tone, not the edit's drift
                        colour_clear = real_clear
                        colour = Image.new("RGB", real_clear.size, sp.GREY); colour.paste(real_clear, (0, 0), real_clear)
                        real_raw.save(os.path.join(out, "skin_raw.png"))
                        break
                else:
                    inpainting_says(name, "Base body: the realistic skin came out with body details twice, so it keeps "
                                      "the plain skin colour.", part_id=part_id)
            g = ImageOps.grayscale(mannequin.convert("RGB")).convert("RGBA")
            g.putalpha(mannequin.getchannel("A"))
            grey_clear = g
            grey = Image.new("RGB", g.size, sp.GREY); grey.paste(g, (0, 0), g)
        elif kind == "piece":
            boxes = part.get("boxes")
            if boxes is None:
                boxes = piece_boxes(name).get(part_id, [])
            let_go(quiet=False)
            made = sp.piece(Image.open(apose_path), boxes, part["what"], seed, reference=reference_picture(raw)) if boxes else None
            own = False
            if made is None:
                # not on the A-pose (held items are left out of it, and the A-pose edit sometimes drops a piece:
                # demon's cape): cut from the uploaded picture instead; it doesn't line up by itself
                # the uploaded picture itself (square on grey): its background cut-out first lost demon's glass
                on_grey = sp.square_on_grey(Image.open(os.path.join(PROJECT, raw["sources"][0]))).resize(
                    (sp.SIZE, sp.SIZE), Image.LANCZOS)  # boxes in the same pixels the cut uses
                source = on_grey.convert("RGBA")
                boxes = boxes_for(on_grey, part.get("words") or [part["what"]])
                print(time.strftime("%H:%M:%S"), "boxes on the uploaded picture", part_id, boxes, flush=True)
                let_go(quiet=False)
                made = sp.piece(source, boxes, part["what"], seed) if boxes else None
                own = made is not None
            if made is None:
                inpainting_says(name, f"I couldn't find **{part['name']}** on the A-pose or on your picture. Tell me where "
                                  "it is (for example: in the right hand), or skip it.", part_id=part_id)
                return
            if own:
                inpainting_says(name, f"**{part['name']}** isn't on the A-pose picture, so I cut it from your picture: it "
                                  "won't sit in place by itself. In the 3D view use Move to put it where it belongs.",
                            part_id=part_id)
                json.dump({"own_frame": True}, open(os.path.join(out, "own_frame.json"), "w"))
            elif os.path.isfile(os.path.join(out, "own_frame.json")):
                os.remove(os.path.join(out, "own_frame.json"))
            colour_clear, colour, the_cut = made
            the_cut.save(os.path.join(out, "cut.png"))
        elif kind == "eyes":
            return make_eyes(name, part, out)
        elif kind == "head":
            let_go(quiet=False)
            bald_raw = sp.edit(Image.open(apose_path), request["prompt"], seed)
            bald_raw.save(os.path.join(out, "colour_raw.png"))
            bald, _ = sp.cut_out(bald_raw, keep_frame=True)
            boxes = boxes_for(bald, ["the head with the face and the neck"])
            let_go(quiet=False)
            head = sp.cut(bald, boxes[:1]) if boxes else None
            if head is None:
                inpainting_says(name, "I couldn't find the head on the bald picture: try Make it again.", part_id=part_id)
                return
            head.save(os.path.join(out, "cut.png"))
            # SAM stops at the chin, leaving bits of the neck: completed like a piece, in place
            colour_clear, colour = sp.redo(head, sp.COMPLETE.format(piece="the bald head with the face and the whole neck"),
                                           seed, match="colour", room=1.5)
        if grey_clear is None:  # the same layer as grey clay, lined up by its outline
            let_go(quiet=False)
            grey_clear, grey = sp.redo(colour_clear, request["grey_prompt"], seed, match="shape", room=1.4)
        if kind == "piece" and os.path.isfile(os.path.join(out, "cut.png")) and not os.path.isfile(os.path.join(out, "own_frame.json")):
            # holes the cut piece had (a cut-out where skin showed, a wig's face opening) stay empty: told so in
            # words, the edit model still filled demon's heart cut-out with a red heart twice (Nov 24)
            import numpy as np
            from scipy import ndimage
            had = np.asarray(Image.open(os.path.join(out, "cut.png")).getchannel("A")) > 128
            holes = ndimage.binary_erosion(ndimage.binary_fill_holes(had) & ~had, iterations=3)
            if holes.any():
                for layer in (colour_clear, grey_clear):
                    if layer is not None:
                        a = np.asarray(layer.getchannel("A")).copy(); a[holes] = 0; layer.putalpha(Image.fromarray(a))
                colour = Image.new("RGB", colour_clear.size, sp.GREY); colour.paste(colour_clear, (0, 0), colour_clear)
        # the clay is grey for sure: the clay edit kept demon's red heart (Nov 24); only the light and shade stay
        g = ImageOps.grayscale(grey_clear.convert("RGB")).convert("RGBA")
        g.putalpha(grey_clear.getchannel("A"))
        grey_clear = g
        grey = Image.new("RGB", g.size, sp.GREY); grey.paste(g, (0, 0), g)
        if kind != "apose":  # in place for the placement, filled for the 3D and the eye
            colour_clear.save(os.path.join(out, "colour_frame.png"))
            grey_clear.save(os.path.join(out, "grey_frame.png"))
            colour_clear, colour, grey_clear, grey, box = sp.fill(colour_clear, grey_clear)
            json.dump({"box": box, "frame": sp.SIZE, "note": "where this picture sits on the A-pose: its square in "
                       "the A-pose picture's pixels"}, open(os.path.join(out, "frame.json"), "w"))
        if kind != "apose":  # the back view too: TRELLIS.2 then sees both sides (the base body's back was guessed)
            make_back(part, kind, out, colour_clear, grey_clear, request, seed, apose_path, reference_picture(raw))
        colour_clear.save(os.path.join(out, "colour_clear.png"))
        grey_clear.save(os.path.join(out, "grey_clear.png"))
        grey.save(os.path.join(out, "grey.png"))
        colour.save(os.path.join(out, "colour.png"))  # last: the chat announces the pictures when colour.png changes
        print(time.strftime("%H:%M:%S"), "made", name, part_id, flush=True)
    finally:
        if os.path.isfile(request_file):
            os.remove(request_file)


# ---- the scenario: an own 3D model (2.0 import) and edits part by part (2.1 to 2.5, edit_part.py)
def show_part(name, part_id, model, title, what):
    """A model into the page's 3D view as a part (inpainting_page.show_part)."""
    import inpainting_page
    inpainting_page.show_part(name, part_id, model, title, what)


def chat_pictures(name, text, paths):
    from PIL import Image
    idx = [add_made(name, Image.open(p).convert("RGB")) for p in paths if p and os.path.isfile(p)]
    inpainting_says(name, text, sources=idx or None)


def do_import(name):
    """The user's own model: read, joined into one textured mesh, rigged when it has no skeleton (2.0 import)."""
    from import_check import check
    from import_model import import_model
    folder = os.path.join(ROOT, name)
    request_path = os.path.join(folder, "import_request.json")
    request = json.load(open(request_path))
    os.remove(request_path)  # once: a failed import is said in the chat, not tried again and again
    let_go()
    rig_it = request.get("rig", True)  # the user's choice at upload (Dec 7); an older request: rigged as before
    inpainting_says(name, f"Your model **{request.get('file_name') or 'model'}** is here. I'm reading it: its meshes, its "
                          "colours, and whether it has a skeleton. " + ("Without one it goes through the rigging (about 6 "
                          "minutes), as you asked." if rig_it else "You chose no rigging: a skeleton in the file is kept, "
                          "else it stays without one (no poses)."))
    print(time.strftime("%H:%M:%S"), "import", name, flush=True)
    busy_with(name, "import", "Importing your model: its meshes and colours", expect=600 if rig_it else 90)

    def said(text):
        print("  ", text, flush=True)
        progress(text)
    ready = import_model(os.path.join(PROJECT, request["file"]), folder, rig_it=rig_it, report=said)
    base = os.path.join(folder, "base_3d")
    shown = next(p for p in (os.path.join(base, str(ready.get("skeleton") or "")), os.path.join(base, "rig_rigged.glb"),
                             os.path.join(base, "shape.glb")) if os.path.isfile(p))  # at shape.glb's size and place
    show_part(name, "01_base_body", shown, "Your model" + (" (rigged)" if ready["rigged"] else ""),
              "the uploaded model, ready to edit")
    judged = check(folder)
    notes = "; ".join(f["say"] for f in judged["findings"])
    inpainting_says(name, f"Ready to edit: {ready['how']}. {'; '.join(ready['notes'])}." + (f"\nTo look at: {notes}." if notes else "") +
                    "\n\nWhich part would you like to edit? Use **Edit a part** below.")


def do_edit(name, edit):
    """One edit from where it stands: up to the centre point (then the user moves the box), or on to the end."""
    from edit_part import run
    folder = os.path.join(ROOT, name, "edits", edit)
    job_path = os.path.join(folder, "run.json")
    job = json.load(open(job_path))
    let_go()
    print(time.strftime("%H:%M:%S"), "edit", name, edit, job.get("until") or "to the end", flush=True)
    from edit_request import picture_of_part
    picture_of_part(folder)  # the part given as a .glb: drawn into its picture first (node 2, Dec 7)

    until = job.get("until")
    points_path = os.path.join(folder, "points.json")
    n = len(json.load(open(points_path))["points"]) if os.path.isfile(points_path) else 1
    painting = os.path.isfile(points_path) and json.load(open(points_path)).get("how") == "brush"
    busy_with(name, *{"points": ("find", "Reading your request and painting the expected photo (you can paint meanwhile)"
                                 if painting else "Finding the part on the model", None, 200 if painting else 270),
                      "faces": ("faces", "Painting the whole figure from the six sides", 6, 6 * 110 + 60),
                      "mask": ("mask", "Making the mask", None, 60)}.get(until, ("make", "Making it new (VoxHammer)", None, 900)))

    def report(text):
        print("  ", text, flush=True)
        progress(text)
        if re.match(r"(2\.\d|3\.\d|done:)", text):  # the steps go into the chat, the details stay in the log
            inpainting_says(name, text)
    if job.get("until") in ("faces", "mask"):  # the Studio's 5 Six faces and 6 Mask (Samy, Dec 7)
        try:
            made = step_faces(name, folder, job, report) if job["until"] == "faces" else step_mask(name, folder, report, job.get("auto"))
        finally:
            if os.path.isfile(job_path):
                os.remove(job_path)
        if job.get("auto") and job["until"] == "mask" and made:  # the simple panel: the mask made; VoxHammer only
            import centre_point                                   # after you looked at the target pictures (Samy)
            centre_point.confirm(folder, "mask")
            pj = json.load(open(os.path.join(folder, "prompt_judge.json")))
            chat_pictures(name, f"Look at the target before VoxHammer: the AI understood {pj.get('find')} → "
                          f"{pj.get('new')} ({pj.get('kind')}). Front and side as it should look. Right: press **Go**; "
                          "not right: **Change it** (paint or prompt).",
                          [os.path.join(folder, f) for f in ("after_seed1.png", "after_side_seed1.png")])
        return made
    try:
        result = run(folder, job.get("until"), report)
    finally:
        if os.path.isfile(job_path):
            os.remove(job_path)
    request = json.load(open(os.path.join(folder, "request.json")))
    say_findings = lambda judged: "; ".join(f["say"] for f in (judged or {}).get("findings", []))
    if result.get("stopped") == "points" and result["points"].get("how") == "brush" and job.get("auto"):
        # the simple panel (Dec 7): no stop at the cubes or the six faces; the cubes from the paint, then the mask
        import centre_point
        from inpainting_page import brush_cubes
        brush_cubes(folder)
        for step in ("points", "cubes", "faces"):
            centre_point.confirm(folder, step)
        pj = json.load(open(os.path.join(folder, "prompt_judge.json")))
        chat_pictures(name, f"{pj['say'].capitalize()}.\nThe expected photo is ready; the cube is made around your paint, "
                      "now the mask, then VoxHammer makes it.", [os.path.join(folder, "after_seed1.png")])
        save_job(folder, {"until": "mask", "auto": True})
    elif result.get("stopped") == "points" and result["points"].get("how") == "brush":  # 3 Paint (Dec 7)
        pj = json.load(open(os.path.join(folder, "prompt_judge.json")))
        chat_pictures(name, f"{pj['say'].capitalize()}.\nThe expected photo is ready. In **3 Paint** paint the area on "
                      "the model: **red** what goes, **yellow** what may change around it, **green** what must not be "
                      "touched (unpainted is kept too), and confirm; **4 Area cube** then shows the cube made around your "
                      "paint, to correct and confirm.", [os.path.join(folder, "after_seed1.png")])
    elif result.get("stopped") == "points":
        points, pj = result["points"], json.load(open(os.path.join(folder, "prompt_judge.json")))
        n, found = len(points["points"]), points.get("how")
        how = {"found": f"I found the {pj.get('find') or request['part']} in {points['found_in']} of {points['of']} photos",
               "skeleton": f"I didn't see the {request['part']} on the model, so the skeleton's {points.get('region')} says where",
               "none": f"I couldn't find the {request['part']}: put the points by hand"}[found]
        chat_pictures(name, f"{pj['say'].capitalize()}.\n{how}: {n} centre point{'s' if n > 1 else ''} (yellow). In "
                      f"**3 Centre point** drag {'them' if n > 1 else 'it'} over the model if {'they are' if n > 1 else 'it is'} "
                      "not right (P adds one, X removes one) and confirm; then **4 Area cube** shows a cube around each "
                      "point to correct and confirm; **5 Six faces** shows every cube from its six sides, before and "
                      "after, to confirm; **6 Mask** the mask in red, to confirm; and **7 Make** makes it (VoxHammer).",
                      [os.path.join(folder, "points.jpg"), os.path.join(folder, "after_seed1.png")])
    elif result.get("stopped") == "prompt":
        inpainting_says(name, f"Before I start: {result['judge'].get('question') or result['judge']['say']}")
    elif result.get("stopped"):
        inpainting_says(name, f"Stopped at the {result['stopped']}: {say_findings(result.get('judge')) or 'see the log'}. "
                              "Change the box and press Make it again.")
    elif result.get("model"):
        mj = json.load(open(os.path.join(folder, "mask_judge.json"))) if os.path.isfile(os.path.join(folder, "mask_judge.json")) else {}
        if mj.get("say"):
            inpainting_says(name, "The mask judge: " + mj["say"] + ".")
        if request.get("simple"):  # the simple panel: the judges only advise, the user keeps it or tries again (Samy,
            # Dec 12: three results the judges refused were good); shown next to the model it was made from
            result["await_user"] = True
            with open(os.path.join(folder, "result.json"), "w") as f:
                json.dump(result, f, indent=1)
            show_part(name, "03_try", result["model"], "The result: keep it?",
                      "VoxHammer's result, beside the model: keep it or try again")
            inpainting_says(name, f"Done. The judges advise **{'keep it' if result.get('accepted') else 'try again'}**: "
                                  f"{result.get('say')}. Look at it beside the model, then **Keep it** or **Try again**.")
            return
        if result.get("accepted"):
            show_part(name, "02_character", result["model"], "Character so far", "the model with every edit so far")
        chat_pictures(name, f"The {request['part']} is done: {result['say']}. "
                            "Before and after:" + ("" if result.get("accepted") else "\nIt is not taken over yet: look at it first.") +
                      "\n\nAnother part? Tell me which one in **Edit a part**.", [result.get("check")])
    else:
        inpainting_says(name, f"The edit didn't work: {result.get('say')}")


def step_faces(name, folder, job, report):
    """5 Six faces: every cube from its six faces, before and after (the change painted by the picture model)."""
    import face_pairs
    request = json.load(open(os.path.join(folder, "request.json")))
    old = face_pairs.read_json(os.path.join(folder, "faces.json")) if os.path.isfile(os.path.join(folder, "faces.json")) else {}
    seed = job.get("seed") or old.get("seed") or 1
    n = len(json.load(open(os.path.join(folder, "points.json")))["points"])
    inpainting_says(name, f"3.3 the six faces of {'every' if n > 1 else 'the'} cube: before, only what is inside the cube, "
                          f"seen through each face; after, the whole figure painted from that side the way the {request['part']} "
                          "should look, checked by the photo judge, and cut to the cube's square (6 paintings, about 12 minutes)…")
    def said(t):  # each face: the log only, and the loading bar (cube 2, back: painting the after (2 of 6))
        print("  ", t, flush=True)
        m = re.search(r"painting the whole figure from ([\w ]+?) \((\d+) of (\d+)\)( again)?", t)
        if m:
            k, of = int(m.group(2)), int(m.group(3))
            progress(f"Painting the whole figure from {m.group(1)}{' (again: the judge said it was off)' if m.group(4) else ''}",
                     done=k - 1, of=of)
        elif "photo judge checks" in t:
            progress("The photo judge checks the paintings")
    faces = face_pairs.make(folder, seed, said)
    chat_pictures(name, f"The six faces, before and after, from every side of {'every' if n > 1 else 'the'} cube "
                        f"({faces['painted']} painted, {faces['seconds']} s"
                        + (f"; {len(faces['poor'])} face(s) the photo judge still found off after {face_pairs.TRIES} tries, marked"
                           if faces.get("poor") else "") +
                        "). Look at them in **5 Six faces**: the after pictures say what is masked. Right: confirm them, "
                        "and the mask is made (6).",
                  [os.path.join(folder, c["sheet"]) for c in faces["cubes"]])


def save_job(folder, job):
    """The next job of this edit for the worker's loop (the simple panel's chain: mask, then Make)."""
    from inpainting_page import save
    save(os.path.join(folder, "run.json"), {**job, "asked": time.strftime("%Y-%m-%d %H:%M:%S")})


def step_mask(name, folder, report, auto=False):
    """6 Mask: the masking environment on from the cubes (the mask judge, the mask, the red mask file). True: made."""
    import make_mask
    inpainting_says(name, "3.5 the mask: the mask judge checks every cube against the expected photo, then the mask "
                          "is made…")
    masked = make_mask.run(folder, name, None, True, report)
    if masked.get("stopped"):
        judged = masked.get("judge") or {}
        inpainting_says(name, f"The mask judge wants the cubes changed: {judged.get('say') or 'see the log'}. Change "
                              "them in **4 Area cube** and confirm again." if not auto else
                              f"The mask judge stopped it: {judged.get('say') or 'see the log'}. Paint the area again "
                              "(bigger, or from all sides) and press Make.")
        return False
    mj = json.load(open(os.path.join(folder, "mask_judge.json"))) if os.path.isfile(os.path.join(folder, "mask_judge.json")) else {}
    grew = "; ".join(f"cube {c['cube']}: {c.get('why')}, grown {c.get('grew')}" for c in mj.get("corrections", [])
                     if c.get("grew") != "kept as it is")
    chat_pictures(name, f"The mask is made: {masked.get('voxels', 0):,} voxels. The mask judge: {mj.get('say', '')}"
                        f"{'. ' + grew if grew else ''}. "
                        + ("Now the target pictures to check." if auto else
                           "It is shown red in **6 Mask**: what is red is made new, the rest stays exactly. "
                           "Right: confirm it, then **Make it** (7)."),
                  [os.path.join(folder, "expected_place.jpg")])
    return True


def main():
    global _last
    print("The Inpainting page's worker: watching", ROOT, flush=True)
    while True:
        busy = False
        for name in sorted(os.listdir(ROOT)) if os.path.isdir(ROOT) else []:
            folder = os.path.join(ROOT, name)
            if not os.path.isfile(os.path.join(folder, "inpainting.json")):
                continue
            try:
                if os.path.isfile(os.path.join(folder, "plan_request.json")):
                    busy_with(name, "plan", "Planning the parts", expect=60)
                    plan(name); busy = True
                if os.path.isfile(os.path.join(folder, "import_request.json")):
                    do_import(name); busy = True
                edits_dir = os.path.join(folder, "edits")
                for edit in sorted(os.listdir(edits_dir)) if os.path.isdir(edits_dir) else []:
                    if os.path.isfile(os.path.join(edits_dir, edit, "run.json")):
                        do_edit(name, edit); busy = True
                n = unanswered(name)
                if n is not None:
                    busy_with(name, "reply", "Reading your message", expect=30)
                    wish = reply(name, n); busy = True
                    if wish:
                        busy_with(name, "picture", "Making the pictures", expect=150)
                        make_picture(name, *wish)
                parts_dir = os.path.join(folder, "parts")
                for part_id in sorted(os.listdir(parts_dir)) if os.path.isdir(parts_dir) else []:
                    if os.path.isfile(os.path.join(parts_dir, part_id, "request.json")):
                        busy_with(name, "part", f"Making {part_id.split('_', 1)[-1].replace('_', ' ')}", expect=240)
                        make_step(name, part_id); busy = True
            except Exception as e:  # one job going wrong never stops the worker
                print(time.strftime("%H:%M:%S"), "ERROR", name, repr(e), flush=True)
                traceback.print_exc()
                try:
                    inpainting_says(name, f"That didn't work on my side: {type(e).__name__}: {str(e)[:200]}")
                except Exception:
                    pass
                try:
                    n = unanswered(name)
                    if n is not None:
                        answer(name, n, f"Something went wrong on my side ({type(e).__name__}). Try again in a moment.")
                except Exception:
                    pass
        if busy:
            _last = time.time()
        elif (_model is not None or "picture_tools" in sys.modules) and _last and time.time() - _last > IDLE:
            let_go()
            _last = 0.0
        idle()
        time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
