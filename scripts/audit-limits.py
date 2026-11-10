#!/usr/bin/env python3
"""Inventory configuration scalars and static limit candidates without running services.

Dependency-free. All rows are source observations, never claims about effective
live values. The YAML fallback intentionally inventories declarations rather than
pretending to resolve YAML merges, templates or environment substitution.
"""
from __future__ import annotations

import argparse
import ast
import collections
import base64
import gzip
import io
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ROOTS = {'abi', 'arch', 'core', 'libavx', 'libhalo', 'libquant', 'libr3d',
         'libr4d', 'libref', 'plugin', 'inference_service', 'mcp_adapter',
         'integrations', 'scripts', 'tools', 'deploy', 'cmake', 'docker', 'data',
         'experiments', 'tests'}
ROOT_FILES = {'CMakeLists.txt', 'CMakePresets.json', 'Dockerfile', 'build.sh',
              'start.sh', '.woodpecker.yml', '.dockerignore', '.gitignore'}
# Fixture/corpus payloads are data, not application configuration.
PAYLOAD_PREFIXES = ('tests/data/', 'tests/fixtures/', 'tools/dflash/amd-gsm8k/')
EXTENSIONS = {'.c', '.cc', '.cpp', '.h', '.hpp', '.cu', '.hip', '.py', '.sh',
              '.cmake', '.json', '.yaml', '.yml', '.conf', '.service', '.socket',
              '.timer', '.in', '.recipe', '.rkb', '.toml', '.ini', '.lock', '.go',
              '.js', '.ts', '.java', '.awk', '.jinja', '.inc', '.example', '.patch'}
SECRET = re.compile(r'(?:api[_-]?keys?|authorization|bearer|password|passwd|secret|'
                    r'credential|access[_-]?(?:token|key)|session[_-]?token|refresh[_-]?token|hf[_-]?token|'
                    r'github[_-]?token|private[_-]?key|client[_-]?token)', re.I)
PRIVATE = re.compile(r'(?:^|[./])(?:[A-Za-z_-]*prompt[A-Za-z_-]*|messages?|content|text|positive|negative|'
                     r'instructions?|system|user|assistant|input_text|output_text|user_text)(?:$|[./\[])', re.I)
STRING = re.compile(r'''(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')''')
NUMBER = re.compile(r'(?<![\w])(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)(?:[uUlLfF]*)\b')
SIGNAL = re.compile(r'\b(?:max|min|limit|budget|timeout|cap|size|count|batch|chunk|window|'
                    r'length|depth|slots|queue|retry|retries|default|threshold|capacity|'
                    r'concurrency|tokens?|threads?|ttl|headroom|reserve|buffer|pages?|'
                    r'alignment|precision|dtype|enabled|disabled|port|seed|temperature|'
                    r'top_k|top_p|speculative|draft|reasoning|thinking)\w*\b', re.I)
ASSIGN = re.compile(r'(?:\b(?:const|constexpr|static)\b|#\s*define\s+|\b[A-Za-z_]\w*\s*(?:=|\{)\s*[^=]|\.[A-Za-z_]\w*\s*=)')
GUARD = re.compile(r'(?:\b(?:if|while|assert|static_assert|range|clamp|ceil_div|round_up|align_up)\s*\(|[<>]=?|\b(?:min|max)\s*\()')
FLAGS = re.compile(r'--[a-z][a-z0-9-]+')


def scope(path: str) -> str:
    if path.startswith('build/llama-swap-next/'):
        return 'staged router source (receipt-selected; live hash separate)'
    if path.startswith('build/llama-swap/'):
        return 'generated deployment (active selector or saved mode)'
    head = path.split('/')[0]
    if path.endswith('_test.go') or '_selftest.' in path:
        return 'tests'
    if head in {'tests', 'experiments'}:
        return 'tests' if head == 'tests' else 'experiments'
    if head in {'scripts', 'tools'}:
        return 'tooling / benchmarks / deployment helpers'
    if head in {'deploy', 'docker', 'integrations'}:
        return 'deployment / integration'
    if head == 'data':
        return 'model recipes / kernel registration data'
    if head in {'inference_service', 'mcp_adapter'}:
        return 'serving wrapper / adapter'
    return 'engine / architecture / kernel / build'


def clean_source(value: str) -> str:
    """Do not copy arbitrary string contents (possible prompts or credentials)."""
    enum_values = {'auto','on','off','none','fixed','adaptive','function','medium','xhigh','low','high',
                   'minimal','fp8','bf16','fp16','f16','float16','float32','int8','disabled','enabled'}
    def replacement(match):
        literal = match.group()[1:-1]
        safe_identifier = bool(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]{0,79}', literal)
                               and (SIGNAL.search(literal) or re.fullmatch(r'[A-Z][A-Z0-9_]{1,79}', literal))
                               and not SECRET.search(literal))
        return json.dumps(literal) if (FLAGS.fullmatch(literal) or literal in enum_values
                                      or safe_identifier) else '"<string>"'
    return STRING.sub(replacement, value).strip()[:700]


def safe_value(key: str, value):
    if SECRET.search(key):
        return '[REDACTED secret configuration]'
    if isinstance(value, str) and PRIVATE.search(key):
        return '[REDACTED prompt/content string]'
    if isinstance(value, str):
        if SECRET.search(value) or re.search(r'\b(?:sk-|hf_)[A-Za-z0-9_-]{12,}', value):
            return '[REDACTED credential-bearing value]'
        if len(value) > 350:
            return '[long string omitted; inspect source locally]'
    return json.dumps(value, ensure_ascii=True) if not isinstance(value, str) else value


def relevance(path: str, setting: str, category: str) -> str:
    if category == 'configuration scalar':
        return ('Explicit configuration declaration; may be overridden or belong to an inactive profile. '
                'Follow active.yaml cmd to the selected profile; source value alone is not live verification.')
    if category == 'CLI option documentation':
        return 'Extracted option/help declaration; consult parser bounds and resolved profile for effective settings.'
    if category == 'Python argument default':
        return 'Static argparse default/expression; CLI/environment callers can override it.'
    if path.startswith(('tests/', 'experiments/')):
        return 'Nonproduction fixture/experiment; not an active serving limit.'
    return ('Machine candidate; numeric constants may be dimensions, math, sentinels, indexes or safety bounds, '
            'rather than an arbitrary user-facing restriction. Requires semantic review.')


def add(rows, path, line, setting, value, category, confidence='machine candidate', comments=None):
    rows.append({'source': path, 'line': line, 'setting': setting,
                 'value_or_expression': str(value), 'category': category,
                 'confidence': confidence, 'scope': scope(path),
                 'details': comments or relevance(path, setting, category)})


def json_rows(rows, path, text):
    try:
        data = json.loads(text)
    except ValueError:
        return False
    lines = text.splitlines()
    key_lines = collections.defaultdict(list)
    for n, line in enumerate(lines, 1):
        for found in re.finditer(r'"((?:\\.|[^"\\])+)"\s*:', line):
            try:
                key_lines[json.loads('"' + found.group(1) + '"')].append(n)
            except ValueError:
                pass
    positions = collections.Counter()

    def walk(node, key='', line=1):
        if isinstance(node, dict):
            for k, value in node.items():
                options = key_lines[k]
                idx = positions[k]
                positions[k] += 1
                n = options[min(idx, len(options) - 1)] if options else line
                walk(value, key + '/' + k, n)
        elif isinstance(node, list):
            for i, value in enumerate(node):
                n = line
                if isinstance(value, str):
                    needle = json.dumps(value, ensure_ascii=False)
                    # Repeated scalar values may share an approximate key line.
                    n = next((i + 1 for i, s in enumerate(lines[line - 1:], line - 1) if needle in s), line)
                child_key = key + f'[{i}]'
                if i > 0 and isinstance(node[i - 1], str) and (SECRET.search(node[i - 1]) or PRIVATE.search(node[i - 1].lstrip('-'))):
                    add(rows, path, n, child_key, '[REDACTED secret/prompt command argument]',
                        'configuration scalar', 'parsed declaration')
                else:
                    walk(value, child_key, n)
        else:
            add(rows, path, line, key or '/', safe_value(key, node),
                'configuration scalar', 'parsed declaration')
    walk(data)
    # Also present command-array options as named settings, not just indexes.
    def commands(node, key=''):
        if isinstance(node, dict):
            for k, value in node.items():
                commands(value, key + '/' + k)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                if isinstance(value, str) and FLAGS.fullmatch(value):
                    nxt = node[index + 1] if index + 1 < len(node) else '(flag present)'
                    if isinstance(nxt, str) and nxt.startswith('--'):
                        nxt = '(flag present)'
                    line = next((i for i, s in enumerate(lines, 1) if json.dumps(value) in s), 1)
                    add(rows, path, line, key + ':' + value,
                        safe_value(value, nxt), 'configured CLI option', 'parsed declaration',
                        'Explicit command-array argument; profile may be inactive. Root bundle and profile decide deployment.')
                if isinstance(value, (list, dict)):
                    commands(value, key + f'[{index}]')
    commands(data)
    return True


def yaml_rows(rows, path, text):
    """Lexical YAML declarations with indentation paths; no dependency or expansion."""
    stack = []
    seq = collections.Counter()
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        match = re.match(r'^(\s*)([\w.$/-]+):(?:\s*(.*))?$', line)
        if match:
            indent, name, value = len(match[1]), match[2], (match[3] or '').strip()
            while stack and stack[-1][0] >= indent:
                stack.pop()
            key = '/'.join([p[1] for p in stack] + [name])
            stack.append((indent, name))
            if value and value not in {'|', '>', '|-', '>-'}:
                add(rows, path, line_no, key, safe_value(key, value),
                    'configuration scalar', 'lexical declaration (YAML not expanded)',
                    'Literal YAML scalar only; merges, aliases, multiline continuations and env templates are not resolved.')
        else:
            match = re.match(r'^(\s*)-\s+(.+)$', line)
            if match and stack:
                indent = len(match[1])
                while stack and stack[-1][0] > indent:
                    stack.pop()
                key = '/'.join(p[1] for p in stack)
                seq[key] += 1
                add(rows, path, line_no, key + f'[{seq[key]-1}]',
                    safe_value(key, match[2]), 'configuration scalar',
                    'lexical declaration (YAML not expanded)')


def python_defaults(rows, path, text):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func.attr if isinstance(node.func, ast.Attribute) else ''
        if function != 'add_argument':
            continue
        flags = [arg.value for arg in node.args if isinstance(arg, ast.Constant)
                 and isinstance(arg.value, str) and arg.value.startswith('--')]
        for kw in node.keywords:
            if kw.arg in {'default', 'choices', 'required', 'type', 'nargs', 'action'}:
                expression = ast.get_source_segment(text, kw.value) or ast.dump(kw.value)
                add(rows, path, kw.value.lineno, ','.join(flags) + ':' + kw.arg,
                    clean_source(expression) if not isinstance(kw.value, ast.Constant)
                    else safe_value(','.join(flags), kw.value.value),
                    'Python argument default', 'parsed declaration')


def source_rows(rows, path, text):
    if path.endswith('.cmake') or path.endswith('CMakeLists.txt'):
        for match in re.finditer(r'\b(option|set|add_compile_definitions|target_compile_definitions)\s*\((.*?)\)', text, re.S):
            declaration = match[2].strip()
            setting = declaration.split()[0] if declaration else match[1]
            add(rows, path, text.count('\n', 0, match.start()) + 1, setting,
                clean_source(declaration.replace('\n', ' ')), 'build configuration declaration',
                'lexical declaration', 'CMake declaration only; cache/preset/toolchain values can override it; nested expressions not evaluated.')
    for match in re.finditer(r'\$\{([A-Za-z_]\w*):?[-=]([^}\n]*)\}', text):
        add(rows, path, text.count('\n', 0, match.start()) + 1, match[1],
            safe_value(match[1], match[2]), 'shell environment fallback', 'lexical declaration',
            'Shell fallback expression; externally supplied environment may replace it. Nested expansions not evaluated.')
    if path.endswith('.py'):
        python_defaults(rows, path, text)
    # Engine's central CLI table contains trusted help text, useful to humans.
    if path == 'core/config.cpp':
        entries = list(re.finditer(r'\{\s*"(--[a-z0-9-]+)"\s*,', text))
        for i, match in enumerate(entries):
            end = entries[i + 1].start() if i + 1 < len(entries) else match.end() + 1800
            block = text[match.end():end].split('},', 1)[0]
            literals = STRING.findall(block)
            words = []
            for value in literals:
                try:
                    words.append(json.loads(value))
                except ValueError:
                    pass
            add(rows, path, text.count('\n', 0, match.start()) + 1,
                match[1], ' '.join(words).replace('\n', ' ').strip(),
                'CLI option documentation', 'parsed declaration')
    for n, raw in enumerate(text.splitlines(), 1):
        if len(raw) > 10000:
            add(rows, path, n, '(oversized source line)', '[line over 10000 characters omitted]',
                'oversized line marker', comments='Likely generated data. Inspect locally; not semantically expanded.')
            continue
        line = raw.strip()
        if not line or line.startswith(('//', '/*', '* ', '# ')):
            continue
        if SECRET.search(line):
            add(rows, path, n, '[secret-related declaration]', '[REDACTED source line]',
                'secret configuration marker', 'machine candidate',
                'Secret-related line intentionally omitted. This inventory does not export credentials.')
            continue
        numeric = bool(NUMBER.search(line))
        signal = bool(SIGNAL.search(line))
        flags = FLAGS.findall(line)
        assignment = bool(ASSIGN.search(line))
        environment = bool(re.search(r'\b(?:getenv|environ|env_flag|env_int|env_bool)\b', line))
        guard = bool(GUARD.search(line))
        if not ((numeric and (assignment or guard or signal)) or (signal and (assignment or guard))
                or line.startswith('#define') or flags or environment
                or (assignment and re.search(r'\b(?:true|false|None|True|False|nullptr)\b|["\']', line))):
            continue
        if line.startswith('#include'):
            continue
        if environment:
            setting = ', '.join(re.findall(r'[\"\']([A-Z][A-Z0-9_]+)[\"\']', line)) or '(environment setting)'
            category = 'environment configuration candidate'
        elif flags:
            setting = ', '.join(dict.fromkeys(flags))
            category = 'CLI / configured argument candidate'
        elif line.startswith('#define'):
            setting = line.split()[1] if len(line.split()) > 1 else '#define'
            category = 'macro / compile-time constant candidate'
        else:
            names = re.findall(r'\b(?:[A-Za-z_]\w*(?:[.>:-]+[A-Za-z_]\w*)*)\s*(?:=|\{)', line)
            setting = ', '.join(names[:4]) or ', '.join(dict.fromkeys(SIGNAL.findall(line))) or '(numeric expression / guard)'
            category = 'numeric guard / bound candidate' if guard and not assignment else 'constant / default / configuration candidate'
        add(rows, path, n, setting, clean_source(line), category)


def make_html(rows, summary):
    payload = base64.b64encode(gzip.compress(json.dumps(rows, separators=(',', ':'), ensure_ascii=True).encode(), mtime=0)).decode()
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Radiance limits and configuration inventory</title>
<style>body{font:14px system-ui;margin:24px;background:#fafafa;color:#182332}h1{font-size:24px}input,select,button{padding:8px;margin:5px}table{border-collapse:collapse;width:100%;table-layout:fixed}th,td{padding:8px;border:1px solid #ccd5df;vertical-align:top;word-break:break-word;text-align:left}th{background:#e6edf5;position:sticky;top:0}td:nth-child(1){width:21%}code{white-space:pre-wrap}aside{padding:15px;background:#fff1c5}small{color:#48596a}a{color:#145c9e}</style>
<h1>Radiance limits and configuration inventory</h1><p>Source snapshot: COMMIT. Source observations, not verified live effective settings.</p>
<aside>All parsed config declarations are included for covered files; source-code candidates require semantic review. Numeric math, ABI dimensions, tests and benchmarks are not automatically user-facing limits. Credentials and prompt/content values are redacted. Vendor, models, logs and prior results are excluded. See README.md and coverage.json for exact coverage.</aside>
<p><input id="q" placeholder="Search all columns" size="55"><select id="scope"><option value="">All scopes</option></select><select id="kind"><option value="">All categories</option></select><select id="confidence"><option value="">All confidence levels</option></select></p>
<p id="status"></p><button id="prev">Previous 200</button><button id="next">Next 200</button>
<table><thead><tr><th style="width:21%">Where</th><th style="width:16%">Setting / what</th><th style="width:29%">Value / expression</th><th style="width:14%">Type / confidence</th><th style="width:20%">Relevant details</th></tr></thead><tbody id="body"></tbody></table>
<script type="module">const compressed=Uint8Array.from(atob("PAYLOAD"),c=>c.charCodeAt(0));const rows=JSON.parse(await new Response(new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip"))).text());const byId=id=>document.getElementById(id);const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));let page=0;
for(const [id,key] of [['scope','scope'],['kind','category'],['confidence','confidence']]){for(const value of [...new Set(rows.map(r=>r[key]))].sort()){const o=document.createElement('option');o.value=o.textContent=value;byId(id).append(o)}}
function render(){const query=byId('q').value.toLowerCase();const found=rows.filter(r=>(!query||Object.values(r).join(' ').toLowerCase().includes(query))&&(!byId('scope').value||r.scope===byId('scope').value)&&(!byId('kind').value||r.category===byId('kind').value)&&(!byId('confidence').value||r.confidence===byId('confidence').value));page=Math.min(page,Math.max(0,Math.ceil(found.length/200)-1));const shown=found.slice(page*200,(page+1)*200);byId('status').textContent=`${found.length.toLocaleString()} matching rows of ${rows.length.toLocaleString()}; page ${page+1} of ${Math.max(1,Math.ceil(found.length/200))}`;byId('body').innerHTML=shown.map(r=>`<tr><td><a href="/opt/radiance/${encodeURI(r.source)}:${r.line}">${escape(r.source)}:${r.line}</a><br><small>${escape(r.scope)}</small></td><td>${escape(r.setting)}</td><td><code>${escape(r.value_or_expression)}</code></td><td>${escape(r.category)}<br><small>${escape(r.confidence)}</small></td><td>${escape(r.details)}</td></tr>`).join('');}
for(const id of ['q','scope','kind','confidence'])byId(id).addEventListener('input',()=>{page=0;render()});byId('prev').onclick=()=>{page=Math.max(0,page-1);render()};byId('next').onclick=()=>{page++;render()};render();</script></html>'''.replace('COMMIT', html.escape(summary['source_commit'])).replace('PAYLOAD', payload)



def readme(summary):
    rows = summary['rows']
    files = summary['files_scanned']
    lines = summary['source_lines_scanned']
    return f"""# Radiance limits and configuration audit — 2026-11-10

The detailed table is [inventory.html](inventory.html), with search and scope/category/confidence filters. It contains **{rows:,} source observations across {files:,} files and {lines:,} source lines**. This is a broad inventory, **not a claim that {rows:,} arbitrary limits exist**: many entries are math constants, structural dimensions, safety guards, test fixtures or benchmark configurations.

For reviewed explanations, start with the [engine limits table](../../docs/ENGINE_LIMITS_AUDIT.md) and [pipeline limits table](../../docs/PIPELINE_LIMITS_AUDIT.md). Those tables distinguish operator policy, client request contracts, resource safety, model/kernel structure, and optimization bounds. Their recorded pre-change deployment values must be read alongside the parent task's final live verification.

| Artifact | What it contains |
|---|---|
| [Searchable HTML table](inventory.html) | All rows; columns: where/line, setting, value/expression, category, confidence, scope, details |
| [CSV table, gzip](inventory.csv.gz) | Identical rows for spreadsheets/scripts; decompress first |
| [JSON inventory, gzip](inventory.json.gz) | Identical rows as objects for programmatic queries |
| [Coverage manifest](coverage.json) | Every scanned file, SHA-256, line/row count, extraction method and scope |
| [Summary](summary.json) | Counts, source base commit, modified paths, selectors and caveats |
| [Generator](../../scripts/audit-limits.py) | Reproduce without reading live requests or running/restarting any service |

The HTML file is standalone and needs a browser with JavaScript `DecompressionStream` support to unpack its embedded table. It makes no network requests. CSV/JSON provide a browser-independent alternative. Values are source declarations, not evidence that an inactive profile is selected or that a running service loaded a staged edit.

## Coverage and confidence

Included: tracked and nonignored untracked source/config files under `abi`, `arch`, `core`, all owned `lib*` roots, `plugin`, `inference_service`, `mcp_adapter`, `integrations`, `scripts`, `tools`, `deploy`, `cmake`, `docker`, `data`, `experiments`, `tests`; selected root build files; ignored `build/llama-swap` active/saved selectors and mode profiles; and local router Go source selected by `build/llama-swap-next/receipt.json`. Tests, selftests and experiments have separate scope labels. The receipt-selected router source is not proof of the running executable hash.

Excluded: vendor/submodule internals, downloaded model weights and metadata/templates, binary kernel registries, calibration payloads, test fixture data, evaluation corpora, captured results/logs/outputs, recovered binary-symbol evidence, other ignored build/release files, and current remote OpenCode settings. A source-format allowlist and 8 MiB per-file guard apply; oversized source lines are marked, not silently expanded. Exact selectors and exclusions are in the generator and coverage summary. User prompts and credentials are not needed for this audit.

Confidence labels:

- **Parsed declaration:** JSON scalar/command argument, engine CLI declaration or Python argparse field. This establishes the literal/expression in source, not its live effect. Configured CLI options are also presented by name instead of only array index.
- **Lexical declaration:** YAML/key=value/recipe text; no YAML alias/merge, shell/environment/template or expression evaluation. Repeated JSON keys/array line locations are best effort.
- **Machine candidate:** numeric default, macro, guard, range, allocation, assignment or CLI reference. Semantic review is required to distinguish a limit from arithmetic, a sentinel or a fixture.

Source candidates mask arbitrary string literals; secret-related lines/values and prompt/content strings are redacted. This preserves numeric token budgets while avoiding credential/prompt export. Computed/multiline defaults, dynamically loaded plugins, model chat templates, systemd overrides and external client limits can impose additional bounds. **No finite static scan can honestly establish semantic exhaustiveness across those external sources.** The reviewed tables and machine inventory make the inspected coverage explicit rather than treating every number as a production restriction.

## Reproduce or query

```sh
python3 scripts/audit-limits.py
# Optional progress listing (paths only):
python3 scripts/audit-limits.py --verbose
# Decompress for a spreadsheet or text search:
gzip -dc results/limits-audit-20261110/inventory.csv.gz > /tmp/radiance-limits.csv
```

Each scanned-file hash identifies the actual working-tree snapshot. `source_commit` is the base commit; `working_tree_modified_paths` records tracked edits present during the scan, so it must not be mistaken for a clean committed snapshot.
"""


def run(out):
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    tracked = [p for p in tracked if p]
    untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z'], cwd=ROOT).decode().split('\0')
    untracked = [p for p in untracked if p]
    selected = set(p for p in tracked + untracked if p.split('/')[0] in ROOTS or p in ROOT_FILES)
    generated = set()
    config_root = ROOT / 'build/llama-swap'
    # Active + mode profiles only. Explicitly exclude rollback, smoke, state,
    # request capture, site-packages, downloaded binaries and benchmark receipts.
    for path in config_root.glob('*'):
        if path.suffix in {'.yaml', '.yml', '.json'} and not path.name.startswith('benchmark'):
            generated.add(path.relative_to(ROOT).as_posix())
    for path in (config_root / 'modes').rglob('*'):
        if path.is_file() and path.suffix in {'.json', '.yaml', '.yml'}:
            generated.add(path.relative_to(ROOT).as_posix())
    selected |= generated
    router_sources = set()
    receipt = config_root.parent / 'llama-swap-next/receipt.json'
    if receipt.is_file():
        router_dir = ROOT / json.loads(receipt.read_text()).get('source', '__missing__')
        if router_dir.is_dir() and router_dir.is_relative_to(ROOT / 'build/llama-swap-next'):
            router_sources = {p.relative_to(ROOT).as_posix() for p in router_dir.rglob('*.go')}
            selected |= router_sources
    files = []
    rows = []
    excluded = collections.Counter()
    for path in sorted(selected):
        source = ROOT / path
        if set(source.parts) & {'results', 'logs', 'outputs', 'receipts', 'captures'}:
            excluded['captured results / logs / outputs'] += 1
            continue
        if source.name.startswith(('response.', 'request.', 'messages.', 'prompt.')):
            excluded['request/response/prompt payload file'] += 1
            continue
        if path.startswith('experiments/') and any(part.startswith('recovered') for part in source.parts):
            excluded['recovered binary / symbol evidence (not application configuration)'] += 1
            continue
        if path.startswith(PAYLOAD_PREFIXES):
            excluded['test fixture / evaluation corpus payload'] += 1
            continue
        if not source.is_file() or source.is_symlink():
            excluded['missing or symlink'] += 1
            continue
        is_script = source.suffix == '' and source.read_bytes()[:2] == b'#!'
        if source.suffix not in EXTENSIONS and source.name not in ROOT_FILES and source.name != 'CMakeLists.txt' and not is_script:
            excluded['unsupported non-source format'] += 1
            continue
        try:
            raw = source.read_bytes()
            if len(raw) > 8 * 1024 * 1024:
                excluded['file over 8 MiB'] += 1
                continue
            if b'\0' in raw:
                excluded['binary content'] += 1
                continue
            text = raw.decode('utf-8')
        except (UnicodeDecodeError, OSError):
            excluded['unreadable or non-UTF8'] += 1
            continue
        if '--verbose' in sys.argv:
            print(path, file=sys.stderr, flush=True)
        start = len(rows)
        method = 'source heuristic'
        if source.suffix == '.json' and json_rows(rows, path, text):
            method = 'JSON parsed scalars and command arrays'
        elif source.suffix in {'.yaml', '.yml'}:
            yaml_rows(rows, path, text)
            method = 'YAML lexical scalar declarations (no expansion)'
        elif source.suffix in {'.conf', '.service', '.socket', '.timer', '.ini', '.recipe'}:
            for n, raw_line in enumerate(text.splitlines(), 1):
                stripped = raw_line.strip()
                if not stripped or stripped.startswith(('#', ';', '[')):
                    continue
                if '=' in stripped:
                    key, value = stripped.split('=', 1)
                    add(rows, path, n, key.strip(), safe_value(key, value.strip()),
                        'configuration scalar', 'lexical declaration')
                elif source.suffix == '.recipe':
                    add(rows, path, n, stripped.split()[0], clean_source(stripped),
                        'model recipe rule', 'lexical declaration',
                        'Model conversion recipe; weight formats and transforms, not an active chat output limit.')
            method = 'key=value scalar declarations / recipe rules'
        else:
            source_rows(rows, path, text)
        files.append({'source': path, 'scope': scope(path), 'lines': len(text.splitlines()),
                      'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(rows) - start,
                      'method': method, 'tracked': path in tracked})
    rows.sort(key=lambda r: (r['source'], r['line'], r['category'], r['setting']))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip()
    modified_paths = subprocess.check_output(['git', 'diff', '--name-only'], cwd=ROOT).decode().splitlines()
    summary = {'source_commit': commit, 'working_tree_modified_paths': modified_paths, 'rows': len(rows), 'files_scanned': len(files),
               'source_lines_scanned': sum(f['lines'] for f in files),
               'tracked_files_total': len(tracked), 'untracked_nonignored_files_total': len(untracked), 'selected_generated_files': len(generated),
               'receipt_selected_router_source_files': len(router_sources),
               'categories': dict(collections.Counter(r['category'] for r in rows)),
               'scopes': dict(collections.Counter(r['scope'] for r in rows)),
               'excluded_selected_files': dict(excluded),
               'excluded_tracked_by_top_directory': dict(collections.Counter(
                   p.split('/')[0] for p in tracked if p not in selected)),
               'coverage_caveats': [
                   'Coverage is file-exhaustive for the stated source/config selectors, not semantically exhaustive.',
                   'Regex source candidates include algorithmic constants; computed, multiline, dynamically loaded or model-metadata limits can be missed.',
                   'JSON scalars parsed; YAML declarations lexed without merge/alias/template resolution. JSON repeated-key line locations are best effort.',
                   'No live process, installed systemd overrides, client OpenCode settings or third-party package internals audited by this generator.',
                   'Downloaded model metadata/templates, binary registries and vendor dependencies excluded except receipt-selected local router Go source; additional limits may exist.',
                   'Ignored active selector and saved mode configs included; other ignored generated build/release configs excluded.',
                   'Private prompt/content strings and credential-related values/lines omitted or redacted; source code string literals masked except CLI flags/help and known enum/config identifiers.',
               ]}
    out.mkdir(parents=True, exist_ok=True)
    for name in ('inventory.json', 'inventory.csv'):
        (out / name).unlink(missing_ok=True)
    (out / 'inventory.json.gz').write_bytes(gzip.compress(json.dumps(rows, separators=(',', ':')).encode(), mtime=0))
    csv_buffer = io.StringIO(newline='')
    with csv_buffer as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]) if rows else ['source'])
        writer.writeheader()
        writer.writerows(rows)
        (out / 'inventory.csv.gz').write_bytes(gzip.compress(fp.getvalue().encode(), mtime=0))
    (out / 'coverage.json').write_text(json.dumps({'summary': summary, 'files': files}, indent=2) + '\n')
    (out / 'inventory.html').write_text(make_html(rows, summary))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'README.md').write_text(readme(summary))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/limits-audit-20261110')
    args = parser.parse_args()
    run(args.output)
