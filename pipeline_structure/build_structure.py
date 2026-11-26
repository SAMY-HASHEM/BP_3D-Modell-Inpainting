"""The pipeline's structure, read from the folders (they are the one truth; this file is never edited by hand).

    python pipeline_structure/build_structure.py              writes structure.json (the live data, for the map)
    python pipeline_structure/build_structure.py --snapshot   and, when the structure changed, structure.md and a
                                                             snapshot in history/ (the git hook, before every commit)

Runs whenever the map is opened (the Inpainting page's Dev button: /structure), and before every git commit with
--snapshot (.git/hooks/pre-commit adds structure.md and the new snapshot to the commit): the history holds the states
that were committed, not the half-done ones seen while working.

    structure.json   the live data with dates and sizes (rebuilt every time; not in git)
    structure.md     the structure as a table + a Mermaid diagram (in git, rewritten only when the structure changed)
    history/         one snapshot per change of the structure: how it grew (in git)
    structure.html   the map page; a clean template, the data goes in when it is served (page_with)

What is read, per node (pipeline/<process>/<node>/):
    scripts/*.py|sh     name, the first line of its docstring, lines, last change (git)
    judges              the scripts that check a result (judge, check, score, correct in the name) and tests/
    model/              each local AI model with its size
    documentation.txt   its first paragraph ("what it does") and whether it is there at all
The order the user goes through (the User's two choices, where they meet, decisions, the loop of edits) is the one
hand-written file pipeline/scenario.json; inside a process the order is the node number. Nodes whose numbers share a
step and differ by a letter (2.3a, 2.3b, ...) are one step: the map stacks them in one column.
"""
import datetime
import hashlib
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.realpath(__file__))
PROJECT = os.path.dirname(HERE)
PIPELINE = os.path.join(PROJECT, "pipeline")
SKIP = {"__pycache__", ".ipynb_checkpoints"}
PROCESSES = {"1_model_generation": "Model generation", "2_inpainting": "Inpainting", "3_masking": "Masking"}
SUPPORT = {"0_common": "Common tools", "5_front_ends": "Front ends", "99_archive": "Archive"}
JUDGE = re.compile(r"judge|check|score|correct", re.I)
NUMBER = re.compile(r"(\d+(?:\.\d+[a-z]?)?)_(.*)")
SCENARIO = os.path.join(PIPELINE, "scenario.json")


def git_date(path):
    """The last commit that touched this path (or the file's own time when git does not know it)."""
    try:
        out = subprocess.run(["git", "-C", PROJECT, "log", "-1", "--format=%cs", "--", path],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        out = ""
    if out:
        return out
    return datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat() if os.path.exists(path) else None


def size_of(path):
    try:
        out = subprocess.run(["du", "-sbL", path], capture_output=True, text=True, timeout=120).stdout.split()
        return int(out[0]) if out else 0
    except Exception:
        return 0


def about(path):
    """The first sentence a script says about itself (its docstring, or its first comment lines)."""
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return "", 0
    lines = text.count("\n") + 1
    m = re.search(r'^\s*(?:#[^\n]*\n|\s)*(?:"""|\'\'\')(.*?)(?:"""|\'\'\'|\n\s*\n)', text, re.S) if path.endswith(".py") else None
    if m:
        first = " ".join(m.group(1).split())
    else:  # a shell script: its first comment lines after #!
        first = " ".join(l.lstrip("# ").strip() for l in text.splitlines()[1:4] if l.startswith("#"))
    first = re.split(r"(?<=[a-z0-9)]{2}\.)\s", first, 1)[0]
    return first[:220], lines


def scripts_in(folder):
    found = []
    if not os.path.isdir(folder):
        return found
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name in SKIP or name == "_paths.py" or os.path.islink(path) or not name.endswith((".py", ".sh")):
            continue
        text, lines = about(path)
        found.append({"name": name, "about": text, "lines": lines, "changed": git_date(path),
                      "judge": bool(JUDGE.search(name))})
    return found


def models_in(folder):
    found = []
    if not os.path.isdir(folder):
        return found
    for name in sorted(os.listdir(folder)):
        if name in SKIP:
            continue
        path = os.path.join(folder, name)
        found.append({"name": name, "bytes": size_of(path), "link": os.path.islink(path)})
    return found


def documentation(folder):
    path = os.path.join(folder, "documentation.txt")
    if not os.path.isfile(path):
        return None
    text = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"What it does\s*\n-+\n(.*?)(?:\n\s*\n)", text, re.S)
    return " ".join((m.group(1) if m else text[:400]).split())


def fields(folder):
    """Goes in / Comes out / Judge, from documentation.txt's lines that start with them."""
    path = os.path.join(folder, "documentation.txt")
    out = {}
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"(Goes in|Comes out|Judge)\s{2,}(.*)", line)
            if m and m.group(2).strip() not in ("", "—"):
                out[m.group(1).lower().replace(" ", "_")] = m.group(2).strip()
    return out


def node(folder, process):
    base = os.path.basename(folder)
    m = NUMBER.match(base)
    number, name = (m.group(1), m.group(2)) if m else ("", base)
    scripts = scripts_in(os.path.join(folder, "scripts"))
    tests = [t["name"] for t in scripts_in(os.path.join(folder, "tests"))]
    return {
        "id": number or base, "folder": os.path.relpath(folder, PROJECT), "number": number,
        "step": re.sub(r"[a-z]$", "", number) if number else "",
        "title": name.replace("_", " "), "process": process,
        "scripts": [s for s in scripts if not s["judge"]],
        "judges": [s for s in scripts if s["judge"]], "tests": tests,
        "models": models_in(os.path.join(folder, "model")),
        "documentation": documentation(folder), **fields(folder),
        "changed": git_date(folder),
        "state": "empty" if not scripts else ("documented" if os.path.isfile(os.path.join(folder, "documentation.txt")) else "working"),
    }


def number_key(folder):
    m = re.match(r"(\d+)(?:\.(\d+)([a-z]?))?", os.path.basename(folder))
    return (int(m.group(1)), int(m.group(2) or 0), m.group(3) or "") if m else (999, 0, "")


def steps_of(nodes, skip=()):
    """A process's nodes as its steps, in order: [{"step": "2.3", "nodes": [ids]}] (one node, or several with letters)."""
    out = []
    for n in nodes:
        if n["id"] in skip:
            continue
        if out and out[-1]["step"] == n["step"]:
            out[-1]["nodes"].append(n["id"])
        else:
            out.append({"step": n["step"], "nodes": [n["id"]]})
    return out


def step_id(step):
    """A step on the map: its node, or the group of its nodes ("step:2.3")."""
    return step["nodes"][0] if len(step["nodes"]) == 1 else "step:" + step["step"]


def scenario(processes):
    """pipeline/scenario.json resolved against the folders: the flow with every process's steps, and the wires
    (from, to, label; "loop" for the way back). Problems (a node the scenario names that has no folder) are listed."""
    if not os.path.isfile(SCENARIO):
        return None
    with open(SCENARIO, encoding="utf-8") as f:
        sc = json.load(f)
    nodes = {n["id"]: n for p in processes for n in p["nodes"]}
    procs = {p["key"]: p for p in processes}
    edges, problems = [], []

    def link(ins, to, **extra):
        for frm, label in ins:
            edges.append({"from": frm, "to": to, **({"label": label} if label else {}), **extra})

    def resolve(items):  # every process part's steps first: a decision may loop back into another frame
        for item in items:
            if "process" in item:
                p = procs.get(item["process"])
                if p is None:
                    problems.append(f"scenario.json names process {item['process']}: no such folder")
                    continue
                steps = steps_of(p["nodes"], item.get("skip", ()))
                if item.get("only"):
                    steps = [s for s in steps if s["step"] in item["only"]]
                titles = item.get("steps", {})
                for s in steps:
                    s["id"], s["title"] = step_id(s), titles.get(s["step"], "")
                    known[s["step"]] = s["id"]
                item["resolved"] = steps
                if item.get("loop"):  # the older single loop is one decision
                    item.setdefault("decisions", [dict(item["loop"], back_on="yes")])
            for path in item.get("paths", []):
                resolve(path["flow"])

    def walk(items, ins):
        for item in items:
            if "node" in item:
                if item["node"] not in nodes:
                    problems.append(f"scenario.json names node {item['node']}: no such folder")
                item["id"] = item["node"] + ("@again" if item.get("reuse") else "")
                link(ins, item["id"])
                ins = [(item["id"], None)]
            elif "process" in item:
                if "resolved" not in item:
                    continue
                for s in item["resolved"]:
                    link(ins, s["id"])
                    ins = [(s["id"], None)]
                    for d in [d for d in item.get("decisions", []) if d["after"] == s["step"]]:
                        # a judge or a choice: one answer goes on (to the next decision, or the next step), the other back
                        link(ins, d["id"])
                        back_on = d.get("back_on", "no")
                        back = known.get(d["back_to"])
                        if back:
                            edges.append({"from": d["id"], "to": back, "label": d.get(back_on), "loop": True})
                        else:
                            problems.append(f"decision {d['id']} goes back to {d['back_to']}: no such step")
                        ins = [(d["id"], d.get("no" if back_on == "yes" else "yes"))]
            elif "choice" in item:
                link(ins, item["choice"])
                outs = []
                for path in item["paths"]:
                    outs += walk(path["flow"], [(item["choice"], path.get("label"))])
                ins = outs
            elif "meet" in item or "end" in item:
                key = item.get("meet") or item.get("end")
                link(ins, key)
                ins = [(key, None)]
        return ins

    known = {}
    resolve(sc["flow"])
    walk(sc["flow"], [])
    return {"about": sc.get("about", ""), "flow": sc["flow"], "edges": edges, "problems": problems}


def build():
    processes = []
    for key, title in list(PROCESSES.items()) + list(SUPPORT.items()):
        root = os.path.join(PIPELINE, key)
        if not os.path.isdir(root):
            continue
        kids = sorted((os.path.join(root, d) for d in os.listdir(root)
                       if os.path.isdir(os.path.join(root, d)) and re.match(r"\d", d)), key=number_key)
        own = node(root, key)  # a process's own scripts (its driver, e.g. make_model.py)
        nodes = [node(k, key) for k in kids]
        if key in SUPPORT and not nodes:  # a support folder is one node itself
            own["title"] = title
            nodes = [own]
        processes.append({"key": key, "title": title, "kind": "process" if key in PROCESSES else "support",
                          "driver": own["scripts"] if key in PROCESSES else [], "nodes": nodes})
    sc = scenario(processes)
    edges = sc["edges"] if sc else []
    head = subprocess.run(["git", "-C", PROJECT, "log", "-1", "--format=%h %cs %s"], capture_output=True, text=True).stdout.strip()
    return {"built": datetime.datetime.now().isoformat(timespec="seconds"), "commit": head[:120],
            "processes": processes, "scenario": sc, "edges": edges}


def markdown(s):
    """The structure for the docs: the scenario as a Mermaid flowchart, then every process's steps as a table."""
    nodes = {n["id"]: n for p in s["processes"] for n in p["nodes"]}
    out = ["# Pipeline structure", "", f"Built {s['built']} from the folders and pipeline/scenario.json "
           f"(commit {s['commit']}).", "", "```mermaid", "flowchart TD"]
    mid = lambda x: re.sub(r"[^A-Za-z0-9]", "_", x)
    sc = s.get("scenario") or {"flow": [], "edges": []}

    def shapes(items):
        for item in items:
            if "choice" in item:
                q = item.get("ask", item["title"]).replace('"', "'")
                out.append(f'  {mid(item["choice"])}{{"{item["title"]}: {q}"}}')
                for path in item["paths"]:
                    shapes(path["flow"])
            elif "node" in item:
                n = nodes.get(item["node"], {"title": "?"})
                out.append(f'  {mid(item["id"])}["{item["node"]} {n["title"]}{" (same node)" if item.get("reuse") else ""}"]')
            elif "process" in item and item.get("resolved"):
                p = next(x for x in s["processes"] if x["key"] == item["process"])
                out.append(f'  subgraph {mid(p["key"] + item.get("part", ""))}["{p["key"].split("_")[0]} {p["title"]}{": " + item["part"] if item.get("part") else ""}"]')
                for st in item["resolved"]:
                    names = "<br/>".join(f'{i} {nodes[i]["title"]}' for i in st["nodes"])
                    out.append(f'    {mid(st["id"])}["{names}"]')
                for d in item.get("decisions", []):
                    out.append(f'    {mid(d["id"])}{{"{d["title"]}"}}')
                out.append("  end")
            elif "meet" in item or "end" in item:
                out.append(f'  {mid(item.get("meet") or item.get("end"))}(["{item["title"]}"])')
    shapes(sc["flow"])
    for e in sc["edges"]:
        arrow = f' -. "{e["label"]}" .-> ' if e.get("loop") else (f' -- "{e["label"]}" --> ' if e.get("label") else " --> ")
        out.append(f'  {mid(e["from"])}{arrow}{mid(e["to"])}')
    out += ["```", ""]
    if sc.get("problems"):
        out += ["**Problems:** " + "; ".join(sc["problems"]), ""]
    for p in s["processes"]:
        out += [f"## {p['title']}", "", "| Node | Scripts | Judges | Models | Documentation | Changed |", "|---|---|---|---|---|---|"]
        for n in p["nodes"]:
            gb = sum(m["bytes"] for m in n["models"]) / 1e9
            out.append(f"| {n['id']} {n['title']} | {', '.join(x['name'] for x in n['scripts']) or '—'} | "
                       f"{', '.join(x['name'] for x in n['judges']) or '—'} | {f'{gb:.1f} GB' if n['models'] else '—'} | "
                       f"{'yes' if n['documentation'] else '—'} | {n['changed'] or ''} |")
        out.append("")
    return "\n".join(out)


def shape_of(s):
    """What the structure is, without when things changed (dates move with every commit)."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("changed", "bytes")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    return json.dumps(strip(s["processes"]), sort_keys=True) + json.dumps(s["edges"], sort_keys=True) + \
        json.dumps((s.get("scenario") or {}).get("flow"), sort_keys=True)


def page_with(s):
    """structure.html with this data inside (the file itself stays a clean template)."""
    html = open(os.path.join(HERE, "structure.html"), encoding="utf-8").read()
    data = json.dumps(s, separators=(",", ":")).replace("</", "<\\/")
    return re.sub(r'(<script id="structure-data" type="application/json">).*?(</script>)',
                  lambda m: m.group(1) + data + m.group(2), html, count=1, flags=re.S)


def main():
    import sys
    s = build()
    path = os.path.join(HERE, "structure.json")  # always fresh (dates, sizes); not in git
    with open(path + ".new", "w") as f:
        json.dump(s, f, indent=1)
    os.replace(path + ".new", path)
    if "--snapshot" not in sys.argv[1:]:
        print(f"structure: {sum(len(p['nodes']) for p in s['processes'])} nodes (structure.json)")
        return
    hist = os.path.join(HERE, "history")
    os.makedirs(hist, exist_ok=True)
    known = sorted(f for f in os.listdir(hist) if f.endswith(".json"))
    digest = hashlib.sha1(shape_of(s).encode()).hexdigest()[:10]
    n = sum(len(p["nodes"]) for p in s["processes"])
    if known and known[-1].endswith(f"_{digest}.json"):
        print(f"structure: {n} nodes, unchanged since {known[-1][:15]}")
        return
    # the structure changed: a snapshot and the readable table (both in git)
    with open(os.path.join(hist, datetime.datetime.now().strftime("%Y-%m-%d_%H%M") + f"_{digest}.json"), "w") as f:
        json.dump(s, f, indent=1)
    with open(os.path.join(HERE, "structure.md"), "w") as f:
        f.write(markdown(s))
    print(f"structure: {len(s['processes'])} groups, {n} nodes, {len(s['edges'])} links: changed, snapshot {digest}")
    for problem in (s.get("scenario") or {}).get("problems", []):
        print("  problem:", problem)


if __name__ == "__main__":
    main()
