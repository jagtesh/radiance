#!/usr/bin/env python3
"""Offline validation/report for expanded real-weight MXFP4 AQL fixtures."""
import argparse
import json
from pathlib import Path
import statistics

MODES = ('baseline', 'fused', 'fused_dual')
SCOPES = ('gate_up_through_quant', 'gate_up_through_down')
ORDERS = (list(MODES), list(reversed(MODES)), ['fused', 'fused_dual', 'baseline'])


def report(directory, repeats=3, targets=64, drafts=5):
    layers = targets + drafts
    expected_checks = layers * 8 * 3 * 2
    cases, timings = [], {}
    for i in range(repeats):
        path = directory / f'native-{i}.jsonl'
        errors, rows = [], []
        if not path.exists():
            errors.append('Missing native JSONL')
        else:
            for n, line in enumerate(path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except (ValueError, TypeError):
                    errors.append(f'Malformed JSON line {n}')
        invocation_path = directory / f'native-{i}-invocation.json'
        invocation = {}
        try:
            invocation = json.loads(invocation_path.read_text())
            if invocation.get('returncode') != 0:
                errors.append('Fixture process did not return success')
        except (OSError, ValueError):
            errors.append('Missing/malformed invocation status')
        def singleton(kind):
            found = [r for r in rows if r.get('kind') == kind]
            if len(found) != 1:
                errors.append(f'Expected one {kind} record, found {len(found)}')
            return found[0] if len(found) == 1 else {}
        metadata, ids, order = singleton('metadata'), singleton('layer_ids'), singleton('timing_order')
        expected_ids = [f'blk.{l}.ffn_gate_up.weight' for l in range(targets)] + [f'dflash.blk.{l}.ffn_gate_up.weight' for l in range(drafts)]
        if not (metadata.get('backend') == 'aql' and metadata.get('layers') == layers and metadata.get('variant_count') == 2 and metadata.get('weight_metadata') == 'declared_logical_shape_stored_dtype' and metadata.get('fused_band_M') == 8):
            errors.append('Metadata does not prove native AQL, expected layer count, logical shapes, two variants and band8')
        if metadata.get('baseline_policy') != 'target_gemm_gated_quant__draft_gemm_silu_mul_quant_act':
            errors.append('Baseline does not reproduce actual target versus draft activation chains')
        if not (ids.get('target_layers') == targets and ids.get('draft_layers') == drafts and ids.get('gate_weights') == expected_ids):
            errors.append('Layer IDs/counts do not match expected target and draft weights')
        if not (metadata.get('fixture_order') == i % 3 and order.get('fixture_order') == i % 3 and order.get('modes') == ORDERS[i % 3]):
            errors.append('Timing order does not match expected rotated repeat order')
        checks = 0
        for m in range(1, 9):
            for mode in MODES[1:]:
                found = [r for r in rows if r.get('kind') == 'correctness' and r.get('M') == m and r.get('mode') == mode]
                if len(found) != 1 or not (found[0].get('real_layers') == layers and found[0].get('patterns') == 3 and found[0].get('q_scale_and_down_bf16_byte_parity') is True):
                    errors.append(f'Missing/invalid/duplicate parity M{m} {mode}')
                else:
                    checks += layers * 3
            for scope in SCOPES:
                for mode in MODES:
                    found = [r for r in rows if r.get('kind') == 'native_mxfp4_timing' and r.get('M') == m and r.get('scope') == scope and r.get('mode') == mode]
                    if len(found) != 1 or not (isinstance(found[0].get('us_per_layer'), (int, float)) and found[0]['us_per_layer'] > 0 and found[0].get('round_robin_layers') == layers and found[0].get('weight_bytes') == metadata.get('weight_bytes')):
                        errors.append(f'Missing/invalid/duplicate timing M{m} {scope} {mode}')
                    else:
                        timings[i, m, scope, mode] = found[0]['us_per_layer']
        cases.append({'repeat': i, 'source': str(path), 'valid': not errors, 'errors': errors, 'expected_parity_combinations': expected_checks, 'validated_parity_combinations': checks, 'metadata': metadata, 'invocation': invocation, 'timing_records': [r for r in rows if r.get('kind') == 'native_mxfp4_timing'], 'layer_ids': ids, 'timing_order': order})
    table = []
    for m in range(1, 9):
        for scope in SCOPES:
            values = {mode: [timings.get((i, m, scope, mode)) for i in range(repeats)] for mode in MODES}
            medians = {mode: statistics.median(v) if all(x is not None for x in v) else None for mode, v in values.items()}
            paired = {}
            for mode in MODES[1:]:
                pairs = [{'repeat': i, 'baseline_us': values['baseline'][i], 'candidate_us': values[mode][i], 'latency_change_percent': (values[mode][i] / values['baseline'][i] - 1) * 100} for i in range(repeats) if values['baseline'][i] is not None and values[mode][i] is not None]
                paired[mode] = {'repeats': pairs, 'paired_latency_change_percent_median': statistics.median(p['latency_change_percent'] for p in pairs) if len(pairs) == repeats else None}
            table.append({'M': m, 'scope': scope, 'median_us': medians, 'paired_comparisons': paired})
    return {'complete_and_valid': all(c['valid'] for c in cases), 'expected_parity_combinations': repeats * expected_checks, 'validated_parity_combinations': sum(c['validated_parity_combinations'] for c in cases), 'repeats': cases, 'timings': table, 'limitations': ['Parity count denotes layer/row-count/pattern/variant comparisons, each checking FP8 codes, F32 scales and final BF16 down outputs; it is not a count of individual bytes.', 'Timings use real weights and synthetic activations; input normalization/quantization, residual folding and full model scheduling are outside timed regions.', 'The expanded69-layer footprint includes64 target and5 draft weights; prior4-layer results have a different cache/weight-order/workload context. Differences do not isolate the cause of a speedup.', 'Results are component timing, not hosting TPS or significance evidence. Missing or failed data is invalid, never a successful optimization.']}


def markdown(data):
    lines = ['# Expanded native MXFP4 measurements', '', f"Complete and valid: **{data['complete_and_valid']}**. Validated parity comparisons: {data['validated_parity_combinations']} / {data['expected_parity_combinations']}.", '', '| M | Scope | Baseline us | Old fused us | Dual fused us | Old paired change | Dual paired change |', '|---:|---|---:|---:|---:|---:|---:|']
    def fmt(v, suffix=''):
        return 'missing' if v is None else f'{v:.3f}{suffix}'
    for row in data['timings']:
        v, p = row['median_us'], row['paired_comparisons']
        lines.append(f"| {row['M']} | {row['scope']} | {fmt(v['baseline'])} | {fmt(v['fused'])} | {fmt(v['fused_dual'])} | {fmt(p['fused']['paired_latency_change_percent_median'], '%')} | {fmt(p['fused_dual']['paired_latency_change_percent_median'], '%')} |")
    lines += ['', 'Negative paired latency change means faster. Each percentage is the median of matched within-repeat candidate/baseline ratios, not a ratio of unrelated best runs.', '']
    for case in data['repeats']:
        lines.append(f"Repeat {case['repeat']}: valid={case['valid']}; weight bytes={case['metadata'].get('weight_bytes', 'missing')}; order={case['timing_order'].get('modes', 'missing')}.")
        lines += [f'- {error}' for error in case['errors']]
        lines.append('')
    prior = data.get('prior_four_layer_comparison', {})
    if prior:
        lines += ['Prior four-layer context (different weight footprint and modes/order):', '', '| M | Scope | Prior baseline / old fused us | Expanded baseline / old fused us |', '|---:|---|---:|---:|']
        for row in prior.get('rows', []):
            lines.append(f"| {row['M']} | {row['scope']} | {fmt(row['prior_baseline_us'])} / {fmt(row['prior_fused_us'])} | {fmt(row['expanded_baseline_us'])} / {fmt(row['expanded_fused_us'])} |")
        lines += ['', f"Prior source: `{prior['source']}`. This comparison does not isolate weight-cache effects or prove that the larger footprint caused the change.", '']
    lines += ['Limitations:', ''] + [f'- {x}' for x in data['limitations']]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--prior', type=Path, default=Path(__file__).parent / 'results/mxfp4-production-abi-analysis/measurements.json')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--target-layers', type=int, default=64)
    parser.add_argument('--draft-layers', type=int, default=5)
    args = parser.parse_args()
    data = report(args.directory, args.repeats, args.target_layers, args.draft_layers)
    if args.prior.exists():
        try:
            prior = json.loads(args.prior.read_text())['native']
            comparisons = []
            for row in data['timings']:
                old = next((r for r in prior.get('comparisons', []) if r.get('M') == row['M'] and r.get('scope') == row['scope'] and r.get('mode') == 'fused'), None)
                if old:
                    comparisons.append({'M': row['M'], 'scope': row['scope'], 'prior_baseline_us': old.get('baseline_us_median'), 'prior_fused_us': old.get('fused_us_median'), 'expanded_baseline_us': row['median_us']['baseline'], 'expanded_fused_us': row['median_us']['fused']})
            data['prior_four_layer_comparison'] = {'source': str(args.prior), 'rows': comparisons}
        except (ValueError, KeyError, TypeError):
            data['prior_comparison_error'] = 'Could not read prior native measurements'
    out = args.out or args.directory / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'measurements.json').write_text(json.dumps(data, indent=2) + '\n')
    (out / 'README.md').write_text(markdown(data))
    print(json.dumps({'complete_and_valid': data['complete_and_valid'], 'expected': data['expected_parity_combinations'], 'validated': data['validated_parity_combinations'], 'out': str(out)}))


if __name__ == '__main__':
    main()
