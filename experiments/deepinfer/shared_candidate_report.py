#!/usr/bin/env python3
"""Offline report of the shared C1 snapshot A/B. Reads results; never controls services."""
import argparse
import json
from pathlib import Path
import re
import statistics


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def metric(rows):
    good = [r for r in rows if r.get('ok')]
    proposed = sum(r.get('timings', {}).get('draft_n', 0) for r in good)
    accepted = sum(r.get('timings', {}).get('draft_n_accepted', 0) for r in good)
    output = sum(r.get('timings', {}).get('predicted_n', len(r.get('tokens', []))) for r in good)
    return {'requests': len(rows), 'successful_requests': len(good), 'output_tokens': output,
        'ttft_median_ms': median(r.get('ttft_ms') for r in good),
        'request_median_s': median(r.get('elapsed_s') for r in good),
        'generation_tps_median': median(r.get('timings', {}).get('predicted_per_second') for r in good),
        'draft_proposed': proposed, 'draft_accepted': accepted,
        'draft_acceptance': accepted / proposed if proposed else None,
        'cache_tokens_total': sum(r.get('timings', {}).get('cache_n', 0) for r in good)}


def load_variant(root, name):
    directory = root / name
    work = directory / 'coexistence'
    rows = [json.loads(line) for line in (work / 'llm-requests.jsonl').read_text().splitlines() if line.strip()] if (work / 'llm-requests.jsonl').exists() else []
    images = [read(path) for path in sorted(work.glob('comfy-*.json'))]
    complete_images = [r for r in images if r.get('ok') and 'client_finished_monotonic_s' in r]
    begin = min((r['client_started_monotonic_s'] for r in complete_images), default=None)
    end = max((r['client_finished_monotonic_s'] for r in complete_images), default=None)
    selected, drain = [], []
    for row in rows:
        if end is not None and row.get('client_finished_monotonic_s', float('inf')) <= end:
            selected.append(row)
        else:
            drain.append(row)
    events = [(row['client_started_monotonic_s'] + event['at_ms'] / 1000, event.get('token_count', 0))
              for row in rows if 'client_started_monotonic_s' in row for event in row.get('events', [])]
    count = sum(tokens for stamp, tokens in events if begin is not None and begin <= stamp <= end)
    per_image = []
    for image in complete_images:
        a, b = image['client_started_monotonic_s'], image['client_finished_monotonic_s']
        delivered = sum(tokens for stamp, tokens in events if a <= stamp <= b)
        per_image.append({'index': image['index'], 'first_image': image['index'] == 0,
            'wall_s': image.get('end_to_end_s'), 'execution_s': image.get('execution_s'),
            'queue_s': image.get('queue_s'), 'output_images': image.get('output_images'),
            'llm_tokens_delivered_during_interval': delivered,
            'llm_delivery_tps_during_interval': delivered / (b - a) if b > a else None})
    text = (directory / 'server.log').read_text() if (directory / 'server.log').exists() else ''
    restored = re.findall(r'experiment draft-snapshot: restored position=(\d+) blocks=(\d+) slot=(\d+)', text)
    captured = re.findall(r'experiment draft-snapshot: captured position=(\d+) bytes=(\d+) slot=(\d+)', text)
    before, after = read(directory / 'stats-before.json', {}), read(directory / 'stats-after.json', {})
    stats_keys = set(before) | set(after)
    delta = {key: after[key] - before.get(key, 0) for key in sorted(stats_keys)
             if key in after and isinstance(after[key], (int, float)) and
             isinstance(before.get(key, 0), (int, float)) and any(s in key for s in ('snapshot', 'draft', 'checkpoint'))}
    later = [r for r in per_image if r['index'] > 0]
    later_seconds = sum(r['wall_s'] for r in later)
    later_tokens = sum(r['llm_tokens_delivered_during_interval'] for r in later)
    summary = read(work / 'summary.json', {})
    result = {'complete': bool(summary.get('ok') and after), 'image_summary': summary,
        'images': per_image, 'first_image': per_image[0] if per_image else None,
        'later_image_wall_median_s': median(r['wall_s'] for r in per_image if r['index'] > 0),
        'later_images_llm_delivery_tps': later_tokens / later_seconds if later_seconds else None,
        'later_images_delivered_tokens': later_tokens, 'later_images_wall_s': later_seconds,
        'later_image_execution_median_s': median(r['execution_s'] for r in per_image if r['index'] > 0),
        'first_llm_request': metric(rows[:1]), 'all_llm_requests_including_drain': metric(rows),
        'llm_requests_completed_by_last_image': metric(selected),
        'post_image_cutoff_drain_requests': metric(drain),
        'image_exposure_start_monotonic_s': begin, 'image_exposure_end_monotonic_s': end,
        'image_exposure_s': end - begin if begin is not None and end is not None else None,
        'llm_streamed_tokens_during_image_exposure': count,
        'llm_streamed_tps_during_image_exposure': count / (end - begin) if begin is not None and end > begin else None,
        'snapshot_log_captures': len(captured), 'snapshot_log_successful_restores': len(restored),
        'snapshot_captured_host_bytes': sorted({int(row[1]) for row in captured}),
        'snapshot_restore_positions': sorted({int(row[0]) for row in restored}),
        'diagnostic_stats_delta': delta, 'workload': read(work / 'llm-workload.json', {}),
        'raw_paths': {'requests': str(work / 'llm-requests.jsonl'), 'server_log': str(directory / 'server.log')}}
    return result, rows, selected


def comparison(left, right):
    # Match exact request indices completed before BOTH image cutoffs. Different
    # variant run lengths otherwise give unequal exposure and include drain work.
    a = {r['index']: r for r in left if r.get('ok') and r['index'] > 0}
    b = {r['index']: r for r in right if r.get('ok') and r['index'] > 0}
    ids = sorted(set(a) & set(b))
    aa, bb = [a[i] for i in ids], [b[i] for i in ids]
    prompt_equal = all(a[i].get('prompt_sha256') == b[i].get('prompt_sha256') for i in ids)
    differing = [i for i in ids if a[i].get('tokens') != b[i].get('tokens')]
    ma, mb = metric(aa), metric(bb)
    def change(key):
        x, y = ma[key], mb[key]
        return (y / x - 1) * 100 if x and y is not None else None
    return {'matched_requests': len(ids), 'request_indices': ids,
        'baseline': ma, 'snapshot': mb, 'prompt_sha256_equal': bool(ids) and prompt_equal,
        'output_token_ids_equal': bool(ids) and not differing, 'different_output_indices': differing,
        'ttft_change_percent': change('ttft_median_ms'),
        'generation_tps_change_percent': change('generation_tps_median'),
        'selection': 'Same successful warm request indices (>0), completed before both variants last image. Request workloads match; diffusion execution phase is not matched.'}


def number(value, suffix=''):
    return 'unavailable' if value is None else f'{value:.2f}{suffix}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    variants = {name: load_variant(args.directory, name) for name in ('baseline', 'snapshot')}
    restore = read(args.directory / 'restoration.json')
    ready = all(value[0]['complete'] for value in variants.values()) and restore is not None
    if not ready and not args.allow_incomplete:
        raise SystemExit('Results/restoration incomplete; rerun after the shared runner finishes (or --allow-incomplete).')
    result = {'complete': ready, 'protocol': read(args.directory / 'protocol.json', {}),
        'variants': {name: value[0] for name, value in variants.items()},
        'matched_warm_before_image_cutoff': comparison(variants['baseline'][2], variants['snapshot'][2]),
        'matched_warm_including_drain': comparison(variants['baseline'][1], variants['snapshot'][1]),
        'restoration': restore,
        'limitations': ['Sequential baseline then candidate; no randomized shared ABBA and no p95 claim from three images.',
            'First LLM request and first image are reported separately; later images may reuse weights but prompts/seeds differ and encoder work is remote.',
            'Generation rate comes from server predicted_per_second; streamed delivery rate includes gaps and speculative bursts.',
            'All-request totals include the final in-flight LLM request after image completion; image-window delivery and before-cutoff comparisons exclude that drain.',
            'Matched request index/count does not match the diffusion phase each request overlapped.',
            'Snapshot restore count comes from successful restore log lines, not startup enablement; counters include final drain requests.',
            'This compares a C1/11 GiB configuration with unchanged deployment settings; workflow is remote text encoder and local VAE.']}
    result['matched_warm_including_drain']['selection'] = 'Same successful warm request indices (>0), including post-image drain requests; diffusion phases and exposure lengths are not matched.'
    (args.directory / 'shared-comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    matched = result['matched_warm_before_image_cutoff']
    lines = ['# Shared C1 snapshot coexistence comparison', '',
        f"Completion: {'complete' if ready else 'INCOMPLETE'}. Services restored: {restore.get('ok') if restore else 'pending'}.", '',
        'Baseline and snapshot use one active sequence, 11 GiB GPU headroom, full configured context, repeated 8K code prompts and 128 output tokens while the existing ComfyUI workflow generates three images.', '',
        f"Equal-count warm comparison: {matched['matched_requests']} requests completed before both image cutoffs. Token IDs equal: {matched['output_token_ids_equal']}; prompt hashes equal: {matched['prompt_sha256_equal']}.", '',
        '| Metric | Baseline | Snapshot |', '|---|---:|---:|']
    for label, key, suffix in [('Warm TTFT median', 'ttft_median_ms', ' ms'), ('Generation rate median', 'generation_tps_median', ' tok/s'), ('Draft acceptance', 'draft_acceptance', '')]:
        lines.append(f"| {label} | {number(matched['baseline'][key], suffix)} | {number(matched['snapshot'][key], suffix)} |")
    for name in ('baseline', 'snapshot'):
        value = variants[name][0]
        lines += ['', f'## {name.capitalize()}', '',
            f"First LLM TTFT: {number(value['first_llm_request']['ttft_median_ms'], ' ms')}. First image wall time: {number((value['first_image'] or {}).get('wall_s'), ' s')}. Later image median: {number(value['later_image_wall_median_s'], ' s')}.",
            f"Later-image LLM delivery: {number(value['later_images_llm_delivery_tps'], ' tok/s')}.",
            f"LLM delivered {value['llm_streamed_tokens_during_image_exposure']} tokens inside the image exposure ({number(value['llm_streamed_tps_during_image_exposure'], ' tok/s')}). Successful snapshot restores: {value['snapshot_log_successful_restores']}. Post-cutoff drain requests: {value['post_image_cutoff_drain_requests']['requests']}.", '',
            '| Image | First image | Wall seconds | Execution seconds | LLM tokens during image |', '|---:|---|---:|---:|---:|']
        lines += [f"| {image['index']} | {image['first_image']} | {number(image['wall_s'])} | {number(image['execution_s'])} | {image['llm_tokens_delivered_during_interval']} |" for image in value['images']]
    lines += ['', '## Interpretation limits', ''] + ['- ' + note for note in result['limitations']]
    lines += ['', 'Raw request records, individual image records, server logs, workload hashes and restoration status remain beside this report. `shared-comparison.json` contains the matched indices, counts, all-request/drain splits and restore evidence.', '']
    (args.directory / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'complete': ready, 'matched_requests': matched['matched_requests'], 'restored': restore.get('ok') if restore else None}))

if __name__ == '__main__':
    main()
