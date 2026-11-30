"""Night tests: the scenario's edits, one after another on GPU 0, for hours, with nobody watching.

The user, Nov 26: the VM may sleep or the session be cut, but the server stays on; the GPU should work through many
tests (e.g. a hand becoming a hand holding a knife) so that there is test data the next day.

    nohup setsid python pipeline/2_inpainting/scripts/night_tests.py --hours 7 > playground/night_tests/night.log 2>&1 &

Every test is an item of the queue (playground/night_tests/queue.json), read again before every test: tests can be
added, changed or skipped while it runs. An item:
    {"id": "t01_boots", "base": "test_25nov_1556_mushroom", "part": "feet", "change": "short red boots",
     "picture": "path/to/part.png" (optional), "mask": {"room": 0} (optional: the mask's settings instead of the AI's), "project": "night_mushroom" (optional: tests with the same project
     build on each other, the loop of edits), "ai": true, "skip": false}
Each test runs edit_part.py's whole edit in its own process (a crash or a hang costs that test only; at most
--per-test minutes), in playground/outputs/inpainting/<project>/ (so the Inpainting page shows it the next day),
the project named with the night's date and time (night_<MMDD_HHMM>_<id>), every step and judge said in its chat;
to Sciebo (night_tests_<date>/vNN_<id>_<HHhMM>...) go only the model, its judges and summary.md.
results.json (done tests) makes a restart go on where it stopped. It ends at the deadline (no test starts that
cannot finish in time) or when the queue is done.
"""
import os as _os, sys as _sys  # this node's scripts/ (with the link to _paths.py) first, also inside Blender
_sys.path.insert(0, _os.path.dirname(_os.path.realpath(__file__)))
import _paths  # noqa: E402,F401  (every node's scripts; _paths.PROJECT, _paths.script("name.py"))
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

PROJECT = _paths.PROJECT
HOME = os.path.join(PROJECT, "playground", "night_tests")
PAGES = os.path.join(PROJECT, "playground", "outputs", "inpainting")
STAMP = time.strftime("%m%d_%H%M")  # the night's start: month, day, hour, minute
BASE_FILES = ("shape.glb", "rig.npz", "rig_rigged.glb", "rig.jpg", "ready.json", "rig_weights.npz", "uploaded.glb", "uploaded_placed.glb")  # an uploaded model's own skeleton (its neck for a cape, Dec 1)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, default=str)
    os.replace(path + ".new", path)


def log(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def project_for(item):
    """The test's project folder in the Inpainting page's folder: base_3d/ linked to the base's (the base stays as it
    is), a plan the page can show."""
    name = f"night_{STAMP}_" + (item.get("project") or item["id"])  # the date and time it ran, on the page's list
    folder = os.path.join(PAGES, name)
    base = os.path.join(folder, "base_3d")
    if not os.path.isdir(base):
        source = os.path.join(PAGES, item["base"], "base_3d") if not os.path.isabs(item["base"]) else item["base"]
        os.makedirs(base)
        for f in BASE_FILES:
            if os.path.isfile(os.path.join(source, f)):
                os.symlink(os.path.join(source, f), os.path.join(base, f))
        if not os.path.isfile(os.path.join(base, "ready.json")):
            write_json(os.path.join(base, "ready.json"), {"source": "generated", "rigged": True, "how": f"the base of {item['base']}",
                                                         "model": "shape.glb"})
        shown = next(f for f in ("rig_rigged.glb", "shape.glb") if os.path.isfile(os.path.join(base, f)))
        os.makedirs(os.path.join(folder, "parts", "01_base_body"))
        os.symlink(os.path.join(base, shown), os.path.join(folder, "parts", "01_base_body", "model.glb"))
        write_json(os.path.join(folder, "inpainting.json"), {"name": name, "start": "model", "test": True, "sources": [], "parts": [
            {"id": "01_base_body", "name": "Base body", "kind": "base", "what": "the base the night tests edit", "prompt": "", "quiet": True}]})
    return folder


def run_one(item, minutes, out):
    """One test in its own process; returns what came out."""
    folder = project_for(item)
    sys.path.insert(0, os.path.join(PROJECT, "pipeline", "2_inpainting", "2.1_edit_request", "scripts"))
    from edit_request import new_request
    edit = new_request(folder, item["part"], item["change"], item.get("picture"))
    start = time.time()
    try:
        import inpainting_page as page
        page.inpainting_says(os.path.basename(folder), f"**Night test {item['id']}**, {time.strftime('%d %b %Y, %H:%M')}: "
                             f"the {item['part']} -> {item['change']}" + ("" if item.get("ai", True) else " (judges without the vision AI)") +
                             f". Base: {item.get('base')}. Every step and judge follows here.")
    except Exception as e:  # noqa: BLE001
        log(f"   chat: {e}")
    cmd = [sys.executable, _paths.script("edit_part.py"), folder, "--edit", os.path.basename(edit), "--chat"] + \
          ([] if item.get("ai", True) else ["--no-ai"]) + (["--mask", json.dumps(item["mask"])] if item.get("mask") else [])
    with open(os.path.join(edit, "night_log.txt"), "w") as f:
        try:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=minutes * 60,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1"}).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
            subprocess.run(["pkill", "-f", "inpaint[.]py"], capture_output=True)  # what it left on the GPU
    result = read_json(os.path.join(edit, "result.json"), {})
    if result.get("accepted"):  # the page shows the character so far
        part = os.path.join(folder, "parts", "02_character")
        os.makedirs(part, exist_ok=True)
        shutil.copy(result["model"], os.path.join(part, "model.glb"))
        plan = read_json(os.path.join(folder, "inpainting.json"))
        if not any(p["id"] == "02_character" for p in plan["parts"]):
            plan["parts"].append({"id": "02_character", "name": "Character so far", "kind": "piece",
                                  "what": "the base with every accepted edit", "prompt": "", "quiet": True})
            write_json(os.path.join(folder, "inpainting.json"), plan)
    tail = ""
    try:
        with open(os.path.join(edit, "night_log.txt"), errors="replace") as f:
            tail = f.read()[-1500:]
    except OSError:
        pass
    stopped = None
    if not result:
        for line in reversed(tail.splitlines()):
            if '"stopped"' in line:
                stopped = line.split(":")[-1].strip().strip('",')
                break
    return {"id": item["id"], "edit": edit, "code": code, "minutes": round((time.time() - start) / 60, 1),
            "result": result, "prompt_judge": read_json(os.path.join(edit, "prompt_judge.json")),
            "mask_judge": {k: v for k, v in (read_json(os.path.join(edit, "mask_judge.json")) or {}).items()
                           if k in ("verdict", "say", "objects", "expected", "corrections")},
            "stopped": stopped, "tail": tail if not result else "", "finished": time.strftime("%Y-%m-%d %H:%M")}


def summary(results):
    lines = ["# Night tests", "", f"{len(results)} test(s), written {time.strftime('%Y-%m-%d %H:%M')}.", "",
             "| # | test | part -> change | objects | mask judge | 3D change | like the expected photo | accepted | min |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(results, 1):
        res, pj, mj = r.get("result") or {}, r.get("prompt_judge") or {}, r.get("mask_judge") or {}
        rj = res.get("result_judge") or {}
        lines.append(f"| {k} | {r['id']} | {r.get('part', '')} -> {r.get('change', '')[:50]} | {pj.get('objects', '?')} | "
                     f"{mj.get('verdict', r.get('stopped') or '?')} | {res.get('changed', '—')} in, {res.get('outside', '—')} out | "
                     f"{rj.get('like', '—')} (kept {rj.get('kept', '—')}) | {res.get('accepted', r.get('code'))} | {r['minutes']} |")
    return "\n".join(lines) + "\n"


def upload(r, number, cloud_folder):
    """The test's pictures, model and judges to Sciebo."""
    from cloud import Cloud
    cloud = Cloud()
    cloud.make_folder(cloud_folder)
    edit, stamp = r["edit"], time.strftime("%Hh%M")
    stem = f"v{number:02d}_{r['id']}_{stamp}"
    res = r.get("result") or {}
    files = [(res.get("model"), f"{stem}.glb")]  # the rest is looked at on the page (the user: no more pictures)
    done = []
    for local, name in files:
        if local and os.path.isfile(local):
            cloud.upload(local, name, cloud_folder)
            done.append(name)
    judges = os.path.join(edit, "judges.json")
    write_json(judges, {k: r.get(k) for k in ("id", "part", "change", "prompt_judge", "mask_judge", "result", "minutes", "code", "stopped")})
    cloud.upload(judges, f"{stem}_judges.json", cloud_folder)
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hours", type=float, default=7)
    p.add_argument("--queue", default=os.path.join(HOME, "queue.json"))
    p.add_argument("--per-test", type=float, default=80, help="minutes at most per test")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--until", help="the end as HH:MM today (instead of --hours)")
    p.add_argument("--wait-pid", type=int, help="start when this process (a runner before this one) has ended")
    a = p.parse_args()
    os.makedirs(HOME, exist_ok=True)
    if a.wait_pid:
        log(f"waiting for the runner {a.wait_pid} to end")
        while os.path.exists(f"/proc/{a.wait_pid}"):
            time.sleep(20)
    deadline = time.time() + a.hours * 3600
    if a.until:
        h, m = map(int, a.until.split(":"))
        now = time.localtime()
        deadline = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, h, m, 0, 0, 0, -1))
    day = time.strftime("%Y-%m-%d")
    done_path = os.path.join(HOME, "results.json")
    cloud_folder = f"night_tests_{day}"
    log(f"night tests until {time.strftime('%H:%M', time.localtime(deadline))}, queue {a.queue}, Sciebo {cloud_folder}")
    write_json(os.path.join(HOME, "running.json"), {"pid": os.getpid(), "until": time.strftime("%Y-%m-%d %H:%M", time.localtime(deadline))})
    typical = 30.0  # minutes a test takes; learned from the tests done
    while True:
        results = read_json(done_path, [])
        done = {r["id"] for r in results}
        queue = read_json(a.queue, [])  # read again: it may have changed
        todo = [i for i in queue if i.get("id") and i["id"] not in done and not i.get("skip")]
        if not todo:
            log("the queue is done")
            break
        left = (deadline - time.time()) / 60
        if left < typical:
            log(f"{left:.0f} minutes left, a test takes about {typical:.0f}: stop")
            break
        item = todo[0]
        log(f"test {item['id']}: {item['part']} -> {item['change']} ({len(todo)} to go, {left:.0f} min left)")
        try:
            r = run_one(item, min(a.per_test, left), HOME)
        except Exception as e:  # noqa: BLE001 (one test going wrong never stops the night)
            r = {"id": item["id"], "edit": "", "code": f"{type(e).__name__}: {e}", "minutes": 0, "result": {},
                 "finished": time.strftime("%Y-%m-%d %H:%M")}
        r.update(part=item["part"], change=item["change"], base=item.get("base"))
        res = r.get("result") or {}
        log(f"   {item['id']}: {res.get('say') or r.get('stopped') or r.get('code')} ({r['minutes']} min)")
        results.append(r)
        write_json(done_path, results)
        with open(os.path.join(HOME, "summary.md"), "w") as f:
            f.write(summary(results))
        times = [x["minutes"] for x in results if x.get("result")]
        if times:
            typical = max(15.0, sorted(times)[len(times) // 2])
        if not a.no_upload and r.get("edit"):
            try:
                sent = upload(r, len(results), cloud_folder)
                from cloud import Cloud
                Cloud().upload(os.path.join(HOME, "summary.md"), "summary.md", cloud_folder)
                log(f"   to Sciebo: {len(sent)} file(s)")
            except Exception as e:  # noqa: BLE001
                log(f"   Sciebo: {type(e).__name__}: {e}")
    os.remove(os.path.join(HOME, "running.json"))
    log("night tests over")


if __name__ == "__main__":
    main()
