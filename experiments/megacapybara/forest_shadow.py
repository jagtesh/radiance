#!/usr/bin/env python3
"""Serial, synthetic-prefix forest shadow; this does not measure parallel throughput."""
import argparse
from collections import deque
import fcntl
import hashlib
import heapq
import ipaddress
import json
import math
from pathlib import Path
import random
import time
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from forest_reference import Forest, Node, distribution, draw, verify

LOCK = Path('/tmp/radiance-gpu-experiments.lock')


def loopback_url(base):
    u = urlparse(base)
    if u.scheme != 'http' or not u.hostname or u.username or u.password or u.path not in ('', '/') or u.query or u.fragment:
        raise ValueError('base must be a loopback HTTP origin')
    if u.hostname != 'localhost':
        try:
            if not ipaddress.ip_address(u.hostname).is_loopback:
                raise ValueError('base must be loopback')
        except ValueError as exc:
            raise ValueError('base must be localhost or a loopback IP') from exc
    return base.rstrip('/')


def softmax(logits):
    if not logits or any(not math.isfinite(v) for v in logits):
        raise ValueError('empty or nonfinite logits')
    maximum = max(logits)
    weights = [math.exp(x - maximum) for x in logits]
    total = math.fsum(weights)
    return [w / total for w in weights]


def target_distribution(response, temperature, top_p=0.95):
    probs = response.get('completion_probabilities')
    tokens = response.get('tokens')
    if not isinstance(tokens, list) or len(tokens) != 1 or not isinstance(tokens[0], int):
        raise ValueError('oracle did not return exactly one token ID')
    if not isinstance(probs, list) or len(probs) != 1:
        raise ValueError('oracle did not return one probability row')
    alts = probs[0].get('top_logprobs')
    if not isinstance(alts, list) or len(alts) != 20:
        raise ValueError('oracle must return exactly 20 alternatives')
    pairs = []
    for alt in alts:
        token, value = alt.get('id'), alt.get('logprob')
        if isinstance(token, bool) or not isinstance(token, int) or token < 0 or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('invalid oracle alternative')
        pairs.append((token, float(value)))
    if len({t for t, _ in pairs}) != 20:
        raise ValueError('duplicate oracle token')
    pairs.sort(key=lambda item: (-item[1], item[0]))
    if tokens[0] != pairs[0][0]:
        raise ValueError('greedy token disagrees with raw top-1')
    if temperature == 0:
        return {tokens[0]: 1.0}
    if temperature != 1 or not 0 < top_p <= 1:
        raise ValueError('only temperature 0 or 1 and valid top_p supported')
    weights = softmax([v / temperature for _, v in pairs])
    retained = []
    cumulative = 0.0
    for (token, _), weight in zip(pairs, weights):
        retained.append((token, weight))
        cumulative += weight
        if cumulative >= top_p:
            break
    total = math.fsum(w for _, w in retained)
    return {t: w / total for t, w in retained}


def validate_capture(c):
    if c.get('format') != 'radiance-dflash-forest-1':
        raise ValueError('unknown capture format')
    prefix, rows, scores = c['prefix'], c['candidate_rows'], c['scores']
    if not isinstance(prefix, list) or not prefix or any(type(t) is not int or t < 0 for t in prefix) or c['anchor'] != prefix[-1]:
        raise ValueError('invalid captured prefix or anchor')
    if len(rows) != 7 or len(scores) != 7:
        raise ValueError('capture must have seven lattice rows')
    for depth, (candidates, matrix) in enumerate(zip(rows, scores)):
        if len(candidates) != 16 or len(set(candidates)) != 16 or any(type(t) is not int or t < 0 for t in candidates):
            raise ValueError('candidate rows must have 16 distinct IDs')
        if len(matrix) != (1 if depth == 0 else 16) or any(len(r) != 16 for r in matrix):
            raise ValueError('invalid score matrix geometry')
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for row in matrix for v in row):
            raise ValueError('invalid lattice score')
    sampler = c['sampler']
    if set(sampler) != {'temperature', 'top_k', 'top_p'} or sampler.get('temperature') not in (0, 1) or sampler.get('top_k') != 20 or not math.isclose(sampler.get('top_p', 0), 0.95, rel_tol=0, abs_tol=2e-8):
        raise ValueError('unsupported sampler settings')
    if type(c.get('seq')) is not int or type(c.get('step')) is not int:
        raise ValueError('missing capture identity')
    eos = c.get('eos_tokens', [])
    if not isinstance(eos, list) or any(type(t) is not int or t < 0 for t in eos):
        raise ValueError('invalid capture EOS list')
    return c


def proposal(capture, depth, predecessor):
    if depth == 0:
        if predecessor != capture['anchor']:
            raise ValueError('anchor mismatch')
        scores = capture['scores'][0][0]
    else:
        scores = capture['scores'][depth][capture['candidate_rows'][depth-1].index(predecessor)]
    candidates = capture['candidate_rows'][depth]
    if capture['sampler']['temperature'] == 0:
        best = max(range(16), key=lambda i: (scores[i], -i))
        return {candidates[best]: 1.0}, sorted(range(16), key=lambda i: (-scores[i], i))
    probabilities = softmax(scores)
    return {t: p for t, p in zip(candidates, probabilities) if p > 0}, sorted(range(16), key=lambda i: (-scores[i], i))


class Oracle:
    def __init__(self, base, out, cap, transport=None):
        self.base = loopback_url(base)
        self.out = Path(out)
        self.cap = cap
        self.transport = transport or self.post
        self.cache = {}
        self.calls = 0
        self.seconds = 0.0

    def post(self, body):
        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None
        request = Request(self.base + '/completion', data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'}, method='POST')
        # Do not use ambient proxies or follow redirects outside the permitted origin.
        from urllib.request import ProxyHandler
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=300) as response:
            return json.load(response)

    def __call__(self, prefix, temperature, top_p):
        key = tuple(prefix)
        if key not in self.cache:
            if self.calls >= self.cap:
                raise RuntimeError('oracle call cap reached')
            body = {'prompt': list(key), 'return_tokens': True, 'n_predict': 1, 'temperature': 0,
                    'n_probs': 20, 'cache_prompt': False, 'stream': False}
            index = self.calls
            self.calls += 1
            identity = hashlib.sha256(json.dumps(list(key), separators=(',', ':')).encode()).hexdigest()
            (self.out / f'oracle-{index:04d}-request.json').write_text(json.dumps({'prefix_sha256': identity, 'body': body}))
            start = time.monotonic()
            try:
                response = self.transport(body)
            except Exception as exc:
                (self.out / f'oracle-{index:04d}-error.json').write_text(json.dumps({'error': str(exc)}))
                raise
            finally:
                self.seconds += time.monotonic() - start
            (self.out / f'oracle-{index:04d}-response.json').write_text(json.dumps(response))
            # Validate even if the first consumer is greedy; later consumers may be sampled.
            target_distribution(response, 1, top_p)
            self.cache[key] = response
        return target_distribution(self.cache[key], temperature, top_p)


def build_shadow(capture, oracle, seed, rows, width, *, sample_primary=True, policy='priority', eos_tokens=()):
    """Uses reference Node/Forest/verify, plus width-one and delta-Q support."""
    if rows not in (8, 12, 16) or width not in (1, 2, 3) or policy not in ('breadth', 'spine', 'priority'):
        raise ValueError('unsupported shadow geometry')
    initial = tuple(capture['prefix'])
    eos = frozenset(eos_tokens) | frozenset(capture.get('eos_tokens', []))
    if initial[-1] in eos:
        raise ValueError('prefix already ends in EOS')
    master = random.Random(seed)
    nodes = []
    def admit(parent, prefix):
        p = distribution(oracle(prefix, capture['sampler']['temperature'], capture['sampler']['top_p']), 'P')
        node = Node(len(nodes), parent, len(prefix)-len(initial), prefix, p,
                    verifier_rng=random.Random(master.getrandbits(128)))
        nodes.append(node)
        return node
    root = admit(None, initial)
    def prepare(node):
        if node.depth == 7 or len(nodes) >= rows:
            return []
        rng = random.Random(master.getrandbits(128))
        q, ranked = proposal(capture, node.depth, node.prefix[-1])
        node.q = distribution(q, 'Q')
        node.primary = draw(node.q, rng) if sample_primary else capture['candidate_rows'][node.depth][ranked[0]]
        alternatives = [capture['candidate_rows'][node.depth][i] for i in ranked
                        if capture['candidate_rows'][node.depth][i] != node.primary]
        return [node.primary] + alternatives[:width-1]
    def spine(node):
        for token in prepare(node):
            if len(nodes) >= rows:
                break
            if token in eos:
                continue
            child = admit(node.index, node.prefix + (token,))
            node.children[token] = child.index
            spine(child)
    if policy == 'priority':
        heap = []
        def enqueue(node, choices, mass, exclude=None):
            for order, token in enumerate(choices):
                if token != exclude and token not in eos:
                    child_mass = mass * node.q.get(token, 0.0)
                    heapq.heappush(heap, (-child_mass, node.depth, node.index, order, token))
        node, mass = root, 1.0
        while node.depth < 7 and len(nodes) < rows:
            choices = prepare(node)
            if not choices:
                break
            primary = choices[0]
            enqueue(node, choices, mass, primary)
            if primary in eos:
                break
            child_mass = mass * node.q[primary]
            child = admit(node.index, node.prefix + (primary,))
            node.children[primary] = child.index
            node, mass = child, child_mass
        while heap and len(nodes) < rows:
            negative_mass, _, parent_index, _, token = heapq.heappop(heap)
            parent = nodes[parent_index]
            child = admit(parent.index, parent.prefix + (token,))
            parent.children[token] = child.index
            choices = prepare(child)
            enqueue(child, choices, -negative_mass)
    elif policy == 'spine':
        spine(root)
    else:
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for token in prepare(node):
                if len(nodes) >= rows:
                    break
                if token in eos:
                    continue
                child = admit(node.index, node.prefix + (token,))
                node.children[token] = child.index
                queue.append(child)
    return Forest(nodes, 7, rows, width, sample_primary=sample_primary, eos_tokens=eos)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', required=True); ap.add_argument('--captures', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path); ap.add_argument('--max-captures', type=int, default=3)
    ap.add_argument('--seeds', type=int, default=4); ap.add_argument('--max-oracle-calls', type=int, default=200)
    ap.add_argument('--policy', choices=('priority', 'spine', 'breadth'), default='priority')
    # This runner targets the Swift profile. Legacy captures predate runtime EOG
    # metadata; these IDs are declared in its source/generation_config.json and
    # tokenizer.json. Capture-provided IDs are additionally honored.
    ap.add_argument('--eos-token', type=int, action='append', default=[248044, 248046],
                    help='additional terminal ID, repeatable; Swift defaults: 248044,248046')
    ap.add_argument('--lock-held-by-parent', action='store_true')
    args = ap.parse_args()
    loopback_url(args.base)
    if min(args.max_captures, args.seeds, args.max_oracle_calls) <= 0:
        ap.error('counts must be positive')
    if any(t < 0 for t in args.eos_token):
        ap.error('EOS token IDs must be nonnegative')
    files = sorted(args.captures.glob('*.json'))[:args.max_captures]
    if not files:
        ap.error('no capture JSON files')
    captures = [(path, validate_capture(json.loads(path.read_text()))) for path in files]
    lock = None
    if not args.lock_held_by_parent:
        lock = LOCK.open('a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.out.mkdir(parents=True, exist_ok=False)
    oracle = Oracle(args.base, args.out, args.max_oracle_calls)
    output = {'results': [], 'complete': False,
              'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ('forest_shadow.py', 'forest_reference.py')},
              'captures': [{'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                           for path, _ in captures],
              'settings': {'seeds': args.seeds, 'max_oracle_calls': args.max_oracle_calls,
                           'policy': args.policy, 'base': args.base, 'eos_tokens_cli': args.eos_token}, 'limits': [
        'Serial full-prefix oracle replay; no parallel forest throughput or TPS claim.',
        'P reconstructed mathematically from finite-precision returned top-20 raw logprobs assumes no additional sampler transforms or constraints; FP32 top-p, ties and rounding boundaries can differ.',
        'Prefill versus decode numerics and fresh sampler state may differ from the captured round.',
        'Captured candidate lattice is reused only at its admitted nodes; later target probabilities are queried on actual branch prefixes.']}
    try:
        for path, capture in captures:
            for seed in range(args.seeds):
                for width, rows in ((1, 8), (2, 8), (2, 12), (2, 16), (3, 12), (3, 16)):
                    for mode in ('agreement', 'coupled'):
                        forest = build_shadow(capture, oracle, seed, rows, width,
                                              sample_primary=(mode == 'coupled'), policy=args.policy,
                                              eos_tokens=args.eos_token)
                        result = verify(forest, mode)
                        output['results'].append({'capture': path.name, 'step': capture['step'], 'seq': capture['seq'],
                                                  'seed': seed, 'width': width, 'row_budget': rows,
                                                  'mode': mode, 'policy': args.policy, **result})
        output['complete'] = True
    except Exception as exc:
        output['error'] = str(exc)
        raise
    finally:
        grouped = {}
        for item in output['results']:
            key = f"{item['mode']}:width{item['width']}:rows{item['row_budget']}"
            g = grouped.setdefault(key, {'rounds': 0, 'tokens': 0, 'admitted_rows': 0, 'visited_rows': 0})
            g['rounds'] += 1
            g['tokens'] += len(item['tokens'])
            g['admitted_rows'] += item['admitted_rows']
            g['visited_rows'] += item['verified_rows']
        output['summary'] = {key: {**g, 'tokens_per_round': g['tokens'] / g['rounds']}
                             for key, g in grouped.items()}
        output['oracle_calls'] = oracle.calls
        output['oracle_seconds'] = oracle.seconds
        (args.out / 'report.json').write_text(json.dumps(output, indent=2))
        if lock: lock.close()
    print(json.dumps({'report': str(args.out / 'report.json'), 'oracle_calls': oracle.calls,
                      'oracle_seconds': oracle.seconds}))


if __name__ == '__main__':
    main()
