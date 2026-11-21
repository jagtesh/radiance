"""Score 15-node DSpark trees against target continuations at recorded chain anchors.

Pass a capture directory containing per-request JSON with prompt_ids, tokens and
steps, plus a dump/ from RADIANCE_DUMP_BUF=dspark.tokens,dspark.base_logits:7,
output_hidden:7,dspark.conditioning:16 and RADIANCE_DUMP_BYTES=6000000.
"""

import argparse
import heapq
import json
import re
from pathlib import Path
import sys
import subprocess

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from rad_pack_m2xfp4 import RadFile


def from_bf16(values):
    return (values.astype(np.uint32) << 16).view(np.float32)


def round_bf16(values):
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


class Head:
    def __init__(self, path):
        archive = RadFile(str(path))
        weights = {}
        offsets = {}
        for i in range(archive.dir_count):
            entry = archive.entry(i)
            if entry["name"].startswith("markov_head."):
                offset, _ = archive.plane(entry, 0)
                name = entry["name"].removeprefix("markov_head.")
                offsets[name] = offset
                weights[name] = np.ndarray(
                    entry["shape"], dtype="<u2", buffer=archive.mm, offset=offset)
        names = ["markov_w1.weight", "rnn_proj.weight", "rnn_proj.bias", "fold.weight", "fold.bias"]
        self.offsets = [offsets[name] for name in names]
        self.embedding = weights["markov_w1.weight"]
        self.proj = from_bf16(weights["rnn_proj.weight"])
        self.bias = from_bf16(weights["rnn_proj.bias"])
        self.fold = from_bf16(weights["fold.weight"])
        self.fold_bias = from_bf16(weights["fold.bias"])

    def score(self, hidden, context, base, token, state):
        x = np.concatenate([state, from_bf16(self.embedding[token]), hidden, context])
        gate, update, latent = np.split(round_bf16(self.proj @ x + self.bias), 3)
        gate = round_bf16(1 / (1 + np.exp(-gate)))
        state = round_bf16(round_bf16(gate * state) +
                           round_bf16(round_bf16(1 - gate) * round_bf16(np.tanh(update))))
        delta = round_bf16(self.fold @ round_bf16(np.tanh(latent)) + self.fold_bias)
        scores = round_bf16(30 * np.tanh(round_bf16(base + delta) / 30))
        return state, scores


def leading_match(proposal, target):
    return next((i for i, (a, b) in enumerate(zip(proposal, target)) if a != b),
                min(len(proposal), len(target)))


class Round:
    def __init__(self, head, dump, step, position, anchor, target):
        def read(name, dtype):
            return np.fromfile(dump / f"{step}-query-{name}.bin", dtype=dtype)

        self.anchor = anchor
        self.target = target
        self.head = head
        self.hidden = from_bf16(read("output_hidden", "<u2")).reshape(7, -1)
        ring = from_bf16(read("dspark.conditioning", "<u2")).reshape(-1, self.hidden.shape[1])
        self.context = ring[(position - 1) % len(ring)]
        self.base = round_bf16(read("dspark.base_logits", "<f4").reshape(7, -1))
        self.gpu = read("dspark.tokens", "<i4").tolist()
        self.scores = {}
        self.states = {}
        self.target_ranks = {}

    def candidates(self, path):
        if path not in self.scores:
            depth = len(path)
            state = self.states[path[:-1]] if path else np.zeros(256, np.float32)
            token = path[-1] if path else self.anchor
            self.states[path], scores = self.head.score(
                self.hidden[depth], self.context, self.base[depth], token, state)
            # Match the GPU's lowest-token tie break, including ties spanning the shortlist.
            limit = 15
            cutoff = np.partition(scores, -limit)[-limit]
            ids = np.flatnonzero(scores >= cutoff)
            ids = ids[np.argsort(-scores[ids], kind="stable")[:limit]]
            log_z = np.log(np.exp(scores - scores[ids[0]]).sum(dtype=np.float64))
            self.scores[path] = [(int(i), float(scores[i] - scores[ids[0]] - log_z)) for i in ids]
            if depth < len(self.target) and path == tuple(self.target[:depth]):
                actual = self.target[depth]
                self.target_ranks[path] = 1 + int(np.sum(scores > scores[actual])) + int(
                    np.sum(scores[:actual] == scores[actual]))
        return self.scores[path]

    def tree(self, keep_chain, primary=None, width=15, renormalize=False, temperature=1., return_nodes=False):
        nodes = set()
        frontier = []
        order = 0
        selected = []

        def expand(path, log_probability):
            nonlocal order
            if len(path) == 7:
                return
            source = path if primary is None else primary[:len(path)]
            shortlist = [(token, lp / temperature) for token, lp in self.candidates(source)[:width]]
            log_mass = np.logaddexp.reduce([lp for _, lp in shortlist]) if renormalize else 0.
            for token, log_p in shortlist:
                heapq.heappush(frontier, (-(log_probability + log_p - log_mass), order, path + (token,)))
                order += 1

        expand((), 0.)
        if keep_chain:
            path = ()
            log_probability = 0.
            for _ in range(7):
                token, log_p = self.candidates(path)[0]
                path += (token,)
                log_probability += log_p
                nodes.add(path)
                selected.append(path)
                expand(path, log_probability)
        while len(nodes) < 15:
            cost, _, path = heapq.heappop(frontier)
            if path not in nodes:
                nodes.add(path)
                selected.append(path)
                if len(nodes) < 15:
                    expand(path, -cost)
        if return_nodes:
            indices = {(): 0, **{p: i for i, p in enumerate(selected, 1)}}
            return [x for p in selected for x in (indices[p[:-1]], p[-1])]
        return max((len(p) for p in nodes if p == tuple(self.target[:len(p)])), default=0)


def analyze(head, dump, request, verify_inputs, temperature):
    tokens = request["tokens"]
    anchor = 0
    rounds = []
    matched_total = 0
    for step in request["steps"]:
        if anchor + 1 >= len(tokens):
            break
        target = tokens[anchor+1:anchor+8]
        r = Round(head, dump, step, len(request["prompt_ids"]) + anchor, tokens[anchor], target)
        matched = leading_match(r.gpu, target)
        matched_total += matched
        if len(target) == 7:
            if verify_inputs.get(step + 1) != [tokens[anchor], *r.gpu]:
                raise ValueError(f"Target verify input disagrees with the reconstructed anchor at step {step}")
            chain = ()
            for _ in range(7):
                chain += (r.candidates(chain)[0][0],)
            cpu_matches = leading_match(chain, target)
            record = dict(step=step, anchor=anchor, chain=matched, cpu_chain=cpu_matches,
                          gpu_chain=r.gpu, reconstructed_chain=list(chain),
                          keep_chain=r.tree(True), best_first=r.tree(False),
                          shared_top2=r.tree(True, chain, 2),
                          shared_top4=r.tree(True, chain, 4),
                          conditional_top4=r.tree(False, width=4, renormalize=True, temperature=temperature),
                          cpu_nodes=r.tree(False, width=4, renormalize=True, temperature=temperature,
                                           return_nodes=True))
            if cpu_matches < 7:
                record["first_miss_rank"] = r.target_ranks[chain[:cpu_matches]]
            rounds.append(record)
        anchor += matched + 1
    # Generation at EOS or at the request limit can truncate the last accepted block.
    if abs(matched_total - request["timings"]["draft_n_accepted"]) > 7 or anchor < len(tokens)-1:
        raise ValueError(f"Trace alignment failed at token {anchor} of {len(tokens)}")
    return dict(prompt=request["prompt"], prompt_ids=request["prompt_ids"], tokens=tokens,
                text=request["text"], rounds=rounds, matched_total=matched_total,
                reported_accepted=request["timings"]["draft_n_accepted"])


def tree_paths(nodes):
    if len(nodes) != 30:
        raise ValueError("Expected 15 (parent,token) pairs")
    paths = [()]
    for parent, token in zip(nodes[::2], nodes[1::2]):
        if not 0 <= parent < len(paths):
            raise ValueError("Tree parent must precede its child")
        path = paths[parent] + (token,)
        if len(path) > 7 or path in paths:
            raise ValueError("Duplicate path or invalid tree depth")
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("requests", nargs="+")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--proposal-temperature", type=float, default=1.)
    parser.add_argument("--gpu-bench", type=Path, help="Optional compiled tree_bench.hip executable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.proposal_temperature) or args.proposal_temperature <= 0:
        parser.error("proposal temperature must be positive and finite")
    head = Head(args.model)
    result = {}
    log = (args.capture / "worker.log").read_text()
    verify_inputs = {int(step): list(map(int, ids.split())) for step, ids in
                     re.findall(r"step (\d+) in: \[([0-9 ]+)\]", log)}
    for name in args.requests:
        request = json.loads((args.capture / (name + ".json")).read_text())
        result[name] = analyze(head, args.capture / "dump", request, verify_inputs, args.proposal_temperature)
        print(name, len(result[name]["rounds"]), flush=True)
    if args.gpu_bench:
        manifest = [str(args.model.resolve()), " ".join(map(str, head.offsets))]
        records = {}
        for name, request in result.items():
            for row in request["rounds"]:
                step, anchor = row["step"], row["anchor"]
                prefix = args.capture.resolve() / "dump" / f"{step}-query-"
                manifest.append(f"{name} {prefix} {step} {len(request['prompt_ids']) + anchor} {request['tokens'][anchor]}")
                records[(name, step)] = row
        output = subprocess.run([args.gpu_bench.resolve(), str(args.proposal_temperature)], input="\n".join(manifest) + "\n",
                                text=True, stdout=subprocess.PIPE, check=True)
        for line in output.stdout.splitlines():
            name, step, chain_us, seven_us, eleven_us, tree_us, *nodes = line.split()
            row = records.pop((name, int(step)))
            target = result[name]["tokens"][row["anchor"] + 1:row["anchor"] + 8]
            nodes = list(map(int, nodes))
            paths = tree_paths(nodes)
            reference = tree_paths(row["cpu_nodes"])
            row.update(gpu_tree=max(len(p) for p in paths if p == tuple(target[:len(p)])),
                       gpu_tree7=max(len(p) for p in paths[:8] if p == tuple(target[:len(p)])),
                       gpu_tree11=max(len(p) for p in paths[:12] if p == tuple(target[:len(p)])),
                       gpu_nodes=nodes, topology_matches_cpu=(nodes == row["cpu_nodes"]),
                       path_sets_match_cpu=all(set(paths[:k+1]) == set(reference[:k+1]) for k in (7, 11, 15)),
                       chain_us=float(chain_us),
                       tree7_us=float(seven_us), tree11_us=float(eleven_us), tree_us=float(tree_us))
        if records:
            raise ValueError("GPU benchmark skipped recorded rounds")
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
