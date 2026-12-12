"""The pipeline's structure, read from the folders (they are the one truth; this file is never edited by hand).

    python pipeline_structure/build_structure.py          writes structure.json, structure.md and, when something
                                                         changed, a snapshot in history/

Runs by itself before every git commit (.git/hooks/pre-commit adds structure.md and the new snapshot to the commit)
and whenever the map is opened (the Inpainting page's Dev button: /structure).

    structure.json   the live data with dates and sizes (rebuilt every time; not in git)
    structure.md     the structure as a table + a Mermaid diagram (in git, rewritten only when the structure changed)
    history/         one snapshot per change of the structure: how it grew (in git)
    structure.html   the map page; a clean template, the data goes in when it is served (page_with)

What is read, per node (pipeline/<process>/<node>/):
    scripts/*.py|sh     name, the first line of its docstring, lines, last change (git)
    judges              the scripts that check a result (judge, check, score, correct in the name) and tests/
    model/              each local AI model with its size
    documentation.txt   its first paragraph ("what it does") and whether it is there at all
The order inside a process is the node number; model generation's last node (the rig) feeds inpainting's first.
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
PROCESSES = {"1_model_generation": "Model generation", "2_inpainting": "Inpainting"}
SUPPORT = {"0_common": "Common tools", "5_front_ends": "Front ends", "99_archive": "Archive"}
JUDGE = re.compile(r"judge|check|score|correct", re.I)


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
    m = re.match(r"(\d+(?:\.\d+)?)_(.*)", base)
    number, name = (m.group(1), m.group(2)) if m else ("", base)
    scripts = scripts_in(os.path.join(folder, "scripts"))
    tests = [t["name"] for t in scripts_in(os.path.join(folder, "tests"))]
    return {
        "id": number or base, "folder": os.path.relpath(folder, PROJECT), "number": number,
        "title": name.replace("_", " "), "process": process,
        "scripts": [s for s in scripts if not s["judge"]],
        "judges": [s for s in scripts if s["judge"]], "tests": tests,
        "models": models_in(os.path.join(folder, "model")),
        "documentation": documentation(folder), **fields(folder),
        "changed": git_date(folder),
        "state": "empty" if not scripts else ("documented" if os.path.isfile(os.path.join(folder, "documentation.txt")) else "working"),
    }


def number_key(folder):
    m = re.match(r"(\d+)(?:\.(\d+))?", os.path.basename(folder))
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (999, 0)


def build():
    processes, edges = [], []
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
        if key in PROCESSES:
            for a, b in zip(nodes, nodes[1:]):
                edges.append({"from": a["id"], "to": b["id"]})
    gen = next((p for p in processes if p["key"] == "1_model_generation"), None)
    inp = next((p for p in processes if p["key"] == "2_inpainting"), None)
    if gen and inp and gen["nodes"] and inp["nodes"]:
        edges.append({"from": gen["nodes"][-1]["id"], "to": inp["nodes"][0]["id"], "between": True})
    head = subprocess.run(["git", "-C", PROJECT, "log", "-1", "--format=%h %cs %s"], capture_output=True, text=True).stdout.strip()
    return {"built": datetime.datetime.now().isoformat(timespec="seconds"), "commit": head[:120],
            "processes": processes, "edges": edges}


def markdown(s):
    out = ["# Pipeline structure", "", f"Built {s['built']} from the folders (commit {s['commit']}).", "", "```mermaid", "flowchart LR"]
    for p in s["processes"]:
        if p["kind"] != "process":
            continue
        out.append(f'  subgraph {p["key"]}["{p["title"]}"]')
        for n in p["nodes"]:
            out.append(f'    n{n["id"].replace(".", "_")}["{n["id"]} {n["title"]}"]')
        out.append("  end")
    for e in s["edges"]:
        out.append(f'  n{e["from"].replace(".", "_")} --> n{e["to"].replace(".", "_")}')
    out += ["```", ""]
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
    return json.dumps(strip(s["processes"]), sort_keys=True) + json.dumps(s["edges"], sort_keys=True)


def page_with(s):
    """structure.html with this data inside (the file itself stays a clean template)."""
    html = open(os.path.join(HERE, "structure.html"), encoding="utf-8").read()
    data = json.dumps(s, separators=(",", ":")).replace("</", "<\\/")
    return re.sub(r'(<script id="structure-data" type="application/json">).*?(</script>)',
                  lambda m: m.group(1) + data + m.group(2), html, count=1, flags=re.S)


def main():
    s = build()
    path = os.path.join(HERE, "structure.json")  # always fresh (dates, sizes); not in git
    with open(path + ".new", "w") as f:
        json.dump(s, f, indent=1)
    os.replace(path + ".new", path)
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


if __name__ == "__main__":
    main()
