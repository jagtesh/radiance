"""Finite-distribution reference for branch verification; no device or serving changes.

Each admitted node gets independent proposal and verifier streams before its primary is drawn.
Target probabilities are queried for that node's actual prefix, never borrowed from a sibling.
"""
from collections import deque
from dataclasses import dataclass, field
import math
import random
import heapq


def distribution(values, name):
    if not values:
        raise ValueError(f'{name} is empty')
    result = {}
    for token, value in values.items():
        if not isinstance(token, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid {name}')
        if value > 0:
            result[token] = float(value)
    total = math.fsum(result.values())
    if not result or not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f'{name} must be normalized and nonempty')
    return {token: value / total for token, value in result.items()}


def draw(probs, rng):
    u = rng.random()
    remaining = u
    for token, probability in sorted(probs.items()):
        remaining -= probability
        if remaining < 0:
            return token
    return next(reversed(sorted(probs)))  # floating point roundoff only


@dataclass
class Node:
    index: int
    parent: int | None
    depth: int
    prefix: tuple
    target: dict
    q: dict | None = None
    primary: int | None = None
    children: dict = field(default_factory=dict)
    verifier_rng: random.Random | None = field(default=None, repr=False)


@dataclass
class Forest:
    nodes: list
    max_depth: int
    rows: int
    width: int
    used: bool = False
    sample_primary: bool = True
    eos_tokens: frozenset = frozenset()


def build_forest(prefix, candidates, proposal_scores, target_oracle, *, seed,
                 depth=7, rows=8, width=2, sample_primary=True, policy='breadth', eos_tokens=()):
    """Build in BFS order. `proposal_scores(depth, predecessor)` returns normalized Q.

    candidates[depth] is an ordered or unordered iterable of unique IDs; Q must have
    exactly this positive support. Scores may depend on the node's previous token.
    Children are the sampled primary, then highest-Q other tokens (token ID breaks ties).
    Rows include the root; a node is admitted before its own Q and primary are sampled.
    """
    if not 1 <= depth <= 7 or rows not in (8, 12, 16) or width not in (1, 2, 3) or policy not in ('breadth', 'spine', 'priority'):
        raise ValueError('depth, rows, or width out of bounds')
    prefix = tuple(prefix)
    eos = frozenset(eos_tokens)
    if not prefix or len(candidates) < depth:
        raise ValueError('nonempty prefix and candidate rows required')
    if prefix[-1] in eos:
        raise ValueError('prefix already ends in EOS')
    master = random.Random(seed)
    nodes = []

    def admit(parent, path):
        node = Node(len(nodes), parent, len(path)-len(prefix), path,
                    distribution(target_oracle(path), 'P'),
                    verifier_rng=random.Random(master.getrandbits(128)))
        nodes.append(node)
        return node

    root = admit(None, prefix)

    def prepare(node):
        if node.depth == depth or len(nodes) >= rows:
            return []
        # Allocate the node's private proposal stream only after it was admitted.
        proposal_rng = random.Random(master.getrandbits(128))
        lattice = list(candidates[node.depth])
        if not lattice or len(set(lattice)) != len(lattice):
            raise ValueError('candidate row is empty or contains duplicate IDs')
        q = distribution(proposal_scores(node.depth, node.prefix[-1]), 'Q')
        if set(q) != set(lattice):
            raise ValueError('Q support differs from candidate row')
        node.q = q
        node.primary = draw(q, proposal_rng) if sample_primary else max(q, key=lambda t: (q[t], -t))
        ranked = sorted((t for t in q if t != node.primary), key=lambda t: (-q[t], t))
        return [node.primary] + ranked[:width-1]

    def expand_spine(node):
        for token in prepare(node):
            if len(nodes) >= rows:
                break
            if token in eos:
                continue
            child = admit(node.index, node.prefix + (token,))
            node.children[token] = child.index
            expand_spine(child)

    if policy == 'priority':
        heap = []
        def enqueue(node, choices, mass, exclude=None):
            for order, token in enumerate(choices):
                if token != exclude and token not in eos:
                    child_mass = mass * node.q.get(token, 0.0)
                    heapq.heappush(heap, (-child_mass, node.depth, node.index, order, token))

        node, mass = root, 1.0
        while node.depth < depth and len(nodes) < rows:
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
        expand_spine(root)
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
    return Forest(nodes, depth, rows, width, sample_primary=sample_primary, eos_tokens=eos)


def verify(forest, mode):
    """Walk the sampled target outcome. Each node may be verified once per forest."""
    if mode not in ('agreement', 'coupled'):
        raise ValueError('mode must be agreement or coupled')
    if mode == 'coupled' and not forest.sample_primary and any(node.q and len(node.q) > 1 for node in forest.nodes):
        raise ValueError('coupling requires a sampled primary for non-point-mass Q')
    if forest.used:
        raise ValueError('a forest may be verified only once')
    forest.used = True
    node = forest.nodes[0]
    emitted, events, visited = [], [], []
    while True:
        visited.append(node.index)
        p, rng = node.target, node.verifier_rng
        if node.q is None:
            token = draw(p, rng)
            kind = 'bonus'
        elif mode == 'agreement':
            token = draw(p, rng)
            if token == node.primary:
                kind = 'accepted_proposal'
            elif token in node.children:
                kind = 'branch_recovered'
            else:
                kind = 'target_miss'
        else:
            x = node.primary
            acceptance = min(1.0, p.get(x, 0.0) / node.q[x])
            if rng.random() < acceptance:
                token, kind = x, 'accepted_proposal'
            else:
                residual = {t: max(0.0, p.get(t, 0.0) - node.q.get(t, 0.0)) for t in p}
                mass = math.fsum(residual.values())
                if mass <= 0:
                    raise ArithmeticError('empty residual after rejection')
                token = draw({t: v / mass for t, v in residual.items() if v > 0}, rng)
                kind = 'branch_recovered' if token in node.children else 'target_miss'
        emitted.append(token)
        events.append({'node': node.index, 'prefix': node.prefix, 'token': token, 'kind': kind,
                       'eos': token in forest.eos_tokens})
        if token in forest.eos_tokens or token not in node.children:
            break
        node = forest.nodes[node.children[token]]
    return {'tokens': emitted, 'events': events, 'visited': visited,
            'verified_rows': len(visited), 'admitted_rows': len(forest.nodes)}
