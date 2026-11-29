#!/usr/bin/env python3
"""Embed a decision-graph JSON file into the viewer: build.py GRAPH.json OUT.html
The result is one self-contained page (opens from disk, or publishes as an artifact)."""
import json, sys, pathlib
here = pathlib.Path(__file__).resolve().parent
graph = json.load(open(sys.argv[1]))
assert graph.get("format") == "decision-graph", "not a decision-graph file"
page = (here / "viewer" / "index.html").read_text()
tag = '<script type="application/json" id="embedded-graph">'
assert tag + "</script>" in page
data = json.dumps(graph, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
page = page.replace(tag + "</script>", tag + data + "</script>")
page = page.replace("<title>Decision graph</title>", "<title>%s</title>" % graph["meta"]["title"].replace("<", "&lt;"))
pathlib.Path(sys.argv[2]).write_text(page)
print(sys.argv[2], len(page), "bytes,", len(graph["nodes"]), "nodes")
