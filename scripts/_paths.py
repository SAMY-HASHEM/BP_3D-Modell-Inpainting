"""Lets the scripts in the folders under scripts/ and the pipeline's nodes (nodes/<node>/scripts) import each other
(every folder links to this file)."""
import os
import sys

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the link's folder's parent: scripts/
for folder in ("generation", "inpainting", "pipeline", "rigging", "server", "tools"):
    path = os.path.join(SCRIPTS, folder)
    if path not in sys.path:
        sys.path.insert(0, path)

NODES = os.path.join(os.path.dirname(SCRIPTS), "nodes")  # the pipeline's nodes: each one's scripts/ (moved there, Nov 25)
if os.path.isdir(NODES):
    for node in sorted(os.listdir(NODES)):
        path = os.path.join(NODES, node, "scripts")
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)
