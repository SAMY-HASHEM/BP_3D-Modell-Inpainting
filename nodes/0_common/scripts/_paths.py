"""Lets every script import every other: the folders under scripts/ (being emptied into nodes/) and every node's
scripts/ folder at any depth (nodes/<process>/<node>/scripts). Each scripts folder links to this file.

    import _paths                        # then any script of the project imports by its name
    _paths.PROJECT                       # the project folder
    _paths.node("1.0_pictures")          # a node's folder, by the end of its name
    _paths.script("inpaint.py")          # a script's path, wherever it lives now
"""
import os
import sys


def _project():
    d = os.path.dirname(os.path.realpath(__file__))
    while d != os.path.dirname(d) and not os.path.exists(os.path.join(d, "activate.sh")):
        d = os.path.dirname(d)
    return d


PROJECT = _project()
SCRIPTS = os.path.join(PROJECT, "scripts")
NODES = os.path.join(PROJECT, "nodes")
_skip = {"__pycache__", ".ipynb_checkpoints", "model"}

for folder in ("generation", "inpainting", "pipeline", "rigging", "server", "tools"):  # the old folders, while they last
    path = os.path.join(SCRIPTS, folder)
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)
if os.path.isdir(NODES):  # every node's scripts/ (the archive last, so a live script wins a name)
    found = []
    for root, dirs, _ in os.walk(NODES):
        dirs[:] = sorted(d for d in dirs if d not in _skip)
        if os.path.basename(root) == "scripts":
            dirs[:] = []
            found.append(root)
    for path in sorted(found, key=lambda p: ("99_archive" in p, p), reverse=True):
        if path not in sys.path:
            sys.path.insert(0, path)


def node(name):
    """A node's folder by (the end of) its name: node("1.0_pictures"), node("pictures")."""
    for root, dirs, _ in os.walk(NODES):
        dirs[:] = [d for d in dirs if d not in _skip and d != "scripts"]
        if os.path.basename(root) == name or os.path.basename(root).endswith("_" + name):
            return root
    raise KeyError(f"no node {name!r} in {NODES}")


def script(name):
    """A script's path by its file name, in the nodes or (while they last) the old scripts folders."""
    for base in (NODES, SCRIPTS):
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in {"__pycache__", ".ipynb_checkpoints", "model"})
            if name in files:
                return os.path.join(root, name)
    raise FileNotFoundError(name)
