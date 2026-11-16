#!/usr/bin/env python3
"""Write radiance.defaults.conf: every engine option with its built-in default, from the binary, then
radiance manager's [manager] options (`radiance-manager --print-defaults`).

    scripts/gen-defaults-conf.py [--binary build/bin/radiance] [--out radiance.defaults.conf]

For each option the value printed by `--print-config` for a default Config is turned into a value
the settings file accepts, and that value is checked by parsing it back: the option's printed value
must not change. An option whose default cannot be written (a value the engine resolves at startup,
an unset path, a repeatable list) becomes a `#unset NAME` line. The whole file is then parsed at
once and every option must read as its default. tests/config_test.cpp repeats that check, so the
file cannot drift from core/config.cpp; re-run this after adding an option, then review the
comments (the first line of each option's --help).
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMAND_LINE_ONLY = {"--config", "--no-config", "--served-model-name", "-v", "-vv", "--help"}
NO_DEFAULT = {"--model": "required: the model to serve"}
GROUPS = {
    "--model": "what to run and where its files are",
    "--tp": "cards and tensor parallelism",
    "--max-num-batched-tokens": "batching and scheduling",
    "--max-model-len": "context, VRAM and host memory",
    "--layout-cache": "weight files and caches",
    "--lora": "LoRA adapters",
    "--placement": "placement and determinism",
    "--checkpoint-interval": "prefix cache and linear-state snapshots",
    "--num-speculative-tokens": "speculative decoding",
    "--host": "server, API keys and names",
    "--mm-max-patches": "image generation and GPU sharing",
    "--generation-config": "chat template and generation config",
    "--temp": "sampling defaults for requests that set none",
    "--reasoning-effort": "reasoning",
    "--admission-policy": "admission",
    "--typical-p": "more sampling defaults",
    "--default-max-tokens": "request limits",
    "--http-threads": "HTTP",
    "--image-min-pixels": "vision input",
    "--kld-record": "KLD and calibration runs",
    "--debug-graph": "debugging and expert statistics",
    "--mem-calib": "memory executor (docs/MEMORY_PRESSURE.md, docs/MANAGER.md §14)",
    "--live": "output",
}


def run(binary, args):
    p = subprocess.run([str(binary), "--no-config", "--model", "x", *args, "--print-config"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None
    rows = {}
    for line in p.stdout.splitlines():
        m = re.match(r"(\S+)\s+(.*?)\s+\[(.*)\]$", line)
        if m:
            rows[m.group(1)] = m.group(2)
    return rows


def one_line(text, width=110):
    """The help's first sentence on one line, cut at a word under `width`."""
    text = re.sub(r"\s+", " ", text).strip()
    m = re.search(r"\. (?=[A-Z`(])", text)
    if m:
        text = text[:m.start()]
    text = text.rstrip(".")
    if len(text) > width:
        text = text[:width].rsplit(" ", 1)[0].rstrip(",;:(-") + " ..."
    return text


def helps(binary):
    """Flag -> (meta or None, one-line help), in table order, from g_flags in core/config.cpp
    (the --help text wraps long names onto one space, which cannot be parsed back reliably)."""
    src = (ROOT / "core/config.cpp").read_text()
    table = src[src.index("static const Flag g_flags[] = {"):]
    table = table[:table.index("\n};")]
    named = {"g_draft_window_help": "fixed | adaptive: how many drafts each sequence carries"}
    out = {}
    for m in re.finditer(r'\{ "(-{1,2}[\w-]+)",\s*(nullptr|"([^"]*)"),(.*?)\},?\s*$', table, re.S | re.M):
        meta = m.group(3) if m.group(2) != "nullptr" and m.group(3) else None
        body = m.group(4)
        lits = re.findall(r'"((?:[^"\\]|\\.)*)"', body)
        text = "".join(lits).replace("\\n", " ").replace('\\"', '"')
        for k, v in named.items():
            if k in body:
                text = v
        out.setdefault(m.group(1), (meta, one_line(text) or "see --help"))
    return out


def candidates(shown):
    # Empty first: a string option whose default is empty prints a word for it ("none", "off",
    # "every document"), and that word written back would be taken as a value.
    c = ["", shown]
    first = shown.split(" ")[0]
    c.append(first)
    c.append(re.sub(r" (s|ms|MiB|GiB|KiB|tokens?)$", "", shown))
    if shown.split(" ")[0] in ("off", "none", "default", "unset"):
        c.append("0")
    m = re.match(r"^-?[\d.]+", shown)
    if m:
        c.append(m.group(0))
    seen, out = set(), []
    for x in c:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", type=Path, default=ROOT / "build/bin/radiance")
    ap.add_argument("--out", type=Path, default=ROOT / "radiance.defaults.conf")
    ap.add_argument("--manager-binary", type=Path, default=ROOT / "build/bin/radiance-manager",
                    help="radiance-manager, whose --print-defaults is appended as the [manager] part")
    args = ap.parse_args()
    base = run(args.binary, [])
    if base is None:
        sys.exit("the binary did not print its configuration")
    table = helps(args.binary)
    lines = [
        "# radiance.defaults.conf -- every option of build/bin/radiance and its built-in default.",
        "#",
        "# REFERENCE ONLY: the engine never reads this file. Settings this machine runs with are in",
        "# radiance.conf; this file says what an option is when nothing sets it. Generated by",
        "# scripts/gen-defaults-conf.py from the option table (core/config.cpp), comments from --help;",
        "# tests/config_test.cpp fails when an option is missing here or its value differs from the",
        "# engine's default.",
        "#",
        "# `#unset NAME` marks an option whose default is not a value one could write: resolved at",
        "# startup (from the model, the card or another option), an empty list, or command line only.",
        "# A switch is written `off`: it is on only when given.",
        "",
        "[global]",
    ]
    unwritable = []
    for flag, (meta, text) in table.items():
        if flag == "--help":
            continue
        if flag in GROUPS:
            lines += ["", "# ---- " + GROUPS[flag]]
        key = flag[2:] if flag.startswith("--") else flag
        comment = text.replace("#", "")
        if flag in COMMAND_LINE_ONLY:
            lines.append(f"#unset {key:<36} # command line only. {comment}")
            continue
        if flag in NO_DEFAULT:
            lines.append(f"#unset {key:<36} # {NO_DEFAULT[flag]}. {comment}")
            continue
        shown = base.get(flag)
        if shown is None and meta is None:      # --print-config is not in its own report
            lines.append(f"{key + ' = off':<43} # {comment}")
            continue
        if shown is None:
            unwritable.append(flag)
            lines.append(f"#unset {key:<36} # (not in --print-config) {comment}")
            continue
        if meta is None:
            lines.append(f"{key + ' = off':<43} # {comment}")
            continue
        value = None
        for cand in candidates(shown):
            rows = run(args.binary, [flag, cand])
            if rows is not None and rows.get(flag) == shown:
                value = cand
                break
        if value is None:
            unwritable.append(flag)
            lines.append(f"#unset {key:<36} # default: {shown}. {comment}")
        else:
            lines.append(f"{(key + ' = ' + value).rstrip():<43} # {comment}")
    text = "\n".join(lines) + "\n"
    # The whole file at once must read as the defaults (relative paths would resolve beside the
    # file, so it is checked from an empty directory).
    with tempfile.TemporaryDirectory() as d:
        probe = Path(d) / "defaults.conf"
        probe.write_text(text)
        p = subprocess.run([str(args.binary), "--config", str(probe), "--model", "x", "--print-config"],
                           capture_output=True, text=True)
        if p.returncode != 0:
            rejected = args.out.with_suffix(".rejected")
            rejected.write_text(text)
            sys.exit(f"the generated file does not parse (kept as {rejected}):\n" + p.stderr[:2000])
        got = {}
        for line in p.stdout.splitlines():
            m = re.match(r"(\S+)\s+(.*?)\s+\[(.*)\]$", line)
            if m:
                got[m.group(1)] = m.group(2)
        bad = [f for f in base if f not in ("--config", "--no-config") and got.get(f) != base[f]]
        if bad:
            sys.exit("parsed back with different values: " + ", ".join(bad))
    # radiance manager's sections (docs/MANAGER.md), which engines ignore; its own test
    # (manager/src/config.rs) checks them as config_test checks the part above.
    m = subprocess.run([str(args.manager_binary), "--print-defaults"], capture_output=True, text=True)
    if m.returncode != 0:
        sys.exit(f"{args.manager_binary} --print-defaults failed (build it: ninja -C build radiance_manager)")
    text += "\n" + m.stdout
    args.out.write_text(text)
    print(f"wrote {args.out}: {len(table) - 1} options, {len(unwritable)} unset ({', '.join(unwritable)})")


if __name__ == "__main__":
    main()
