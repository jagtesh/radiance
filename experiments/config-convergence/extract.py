#!/usr/bin/env python3
"""Throwaway: extract option tables of both trees, map to Config fields, defaults."""
import re, sys, json
R = "/opt/radiance"
U = "/opt/radiance/.claude/worktrees/upstream"

def cstr_concat(s):
    # join C string literals in s
    parts = re.findall(r'"((?:[^"\\]|\\.)*)"', s)
    t = "".join(parts).replace("\\n", " ").replace('\\"', '"')
    return re.sub(r"\s+", " ", t).strip()

def flags(path):
    src = open(path).read()
    a = src.index("static const Flag g_flags[] = {")
    b = src.index("\n};", a)
    body = src[a:b]
    out = []
    # entries begin with {  "--name"
    starts = [m.start() for m in re.finditer(r'\{\s*"(--?[A-Za-z0-9][^"]*)"\s*,', body)]
    starts.append(len(body))
    for i in range(len(starts) - 1):
        ent = body[starts[i]:starts[i+1]]
        m = re.match(r'\{\s*"([^"]+)"\s*,\s*(nullptr|"[^"]*")\s*,(.*)', ent, re.S)
        name, arg, rest = m.group(1), m.group(2), m.group(3)
        arg = None if arg == "nullptr" else arg.strip('"')
        help_ = cstr_concat(rest.split("},")[0] if "}," in rest else rest)
        if "g_draft_window_help" in rest or ".c_str()" in rest:
            help_ = help_ or "(computed help)"
        out.append(dict(name=name, arg=arg, help=help_))
    return out, src

def parser_fields(src):
    # map flag -> c->fields set in its parse branch
    a = src.index("int config_parse(")
    body = src[a:]
    res = {}
    ms = list(re.finditer(r'(?:else\s+)?if\s*\(\s*((?:S\("[^"]+"\)\s*(?:\|\|\s*)?)+)\)', body))
    for i, m in enumerate(ms):
        names = re.findall(r'S\("([^"]+)"\)', m.group(1))
        end = ms[i+1].start() if i + 1 < len(ms) else m.end() + 3000
        seg = body[m.end():min(end, m.end() + 4000)]
        fields = []
        for f in re.findall(r'c->([a-zA-Z_][\w\.]*)', seg):
            if f not in fields: fields.append(f)
        for n in names:
            res.setdefault(n, [])
            for f in fields:
                if f not in res[n]: res[n].append(f)
    return res

def config_defaults(path):
    src = open(path).read()
    a = src.index("struct Config {")
    # find matching brace
    depth = 0; i = src.index("{", a)
    for j in range(i, len(src)):
        if src[j] == "{": depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0: break
    body = src[i+1:j]
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    body = re.sub(r"//[^\n]*", "", body)
    d = {}
    for m in re.finditer(r'^\s*[\w:<>,\s\*]+?\s+(\w+)\s*(?:=\s*([^;]+)|\{([^;]*)\})?\s*;', body, re.M):
        d[m.group(1)] = (m.group(2) or m.group(3) or "").strip()
    return d

def defaults_conf(path):
    d = {}
    for line in open(path):
        m = re.match(r'^(#unset\s+)?([a-z0-9][\w-]*)\s*(=\s*(.*?))?\s+#', line)
        if not m:
            m = re.match(r'^(#unset\s+)?([a-z0-9][\w-]*)\s*(=\s*(.*?))?\s*$', line)
        if m and not line.startswith("[") and (m.group(1) or m.group(3)):
            d.setdefault("--" + m.group(2), "#unset" if m.group(1) else (m.group(4) or ""))
    return d

def help_default(h):
    m = re.search(r'\((?:[^()]*?)default[: ]+([^,;)]+)', h, re.I) or re.search(r'[Dd]efault[: ]+([^\s,;.)]+)', h)
    return m.group(1).strip() if m else ""

rf, rsrc = flags(R + "/core/config.cpp")
uf, usrc = flags(U + "/core/config.cpp")
rp, up = parser_fields(rsrc), parser_fields(usrc)
rcd, ucd = config_defaults(R + "/core/rad_core.h"), config_defaults(U + "/core/rad_core.h")
rdc = defaults_conf(R + "/radiance.defaults.conf")

def enrich(fl, p, cd, dc=None):
    for f in fl:
        f["fields"] = p.get(f["name"], [])
        f["cfg_default"] = {x: cd.get(x.split(".")[0], "?") for x in f["fields"][:4]}
        f["help_default"] = help_default(f["help"])
        if dc is not None: f["conf_default"] = dc.get(f["name"], "")
    return fl
enrich(rf, rp, rcd, rdc); enrich(uf, up, ucd)
json.dump(dict(radium=rf, upstream=uf, radium_parser_only=sorted(set(rp) - {f["name"] for f in rf}),
               upstream_parser_only=sorted(set(up) - {f["name"] for f in uf})),
          open("/tmp/optinv/opts.json", "w"), indent=1)
print(len(rf), len(uf))
rn = {f["name"] for f in rf}; un = {f["name"] for f in uf}
print("common", len(rn & un), "radium-only", len(rn - un), "upstream-only", len(un - rn))
print("parser-only radium", sorted(set(rp) - rn))
print("parser-only upstream", sorted(set(up) - un))
