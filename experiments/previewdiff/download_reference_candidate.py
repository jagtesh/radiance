"""Download one pinned reference candidate with hash and disk-budget checks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    args.output.mkdir(parents=True, exist_ok=False)
    selected = [item for item in info.siblings if '/' not in item.rfilename and
                not item.rfilename.startswith('.') and
                Path(item.rfilename).suffix in ('.safetensors', '.json', '.jinja', '.txt', '.model')]
    total = sum(item.size or 0 for item in selected)
    assert total < 10_000_000_000, 'Candidate exceeds research size budget'
    assert shutil.disk_usage(args.output).free > total + 2 * 1024**3
    receipt = {'repo': args.repo, 'revision': info.sha, 'files': []}
    for item in selected:
        path = Path(hf_hub_download(args.repo, item.rfilename, revision=info.sha, local_dir=args.output))
        digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
        if item.lfs:
            assert digest == item.lfs.sha256
        record = {'file': item.rfilename, 'bytes': path.stat().st_size, 'sha256': digest}
        receipt['files'].append(record)
        (args.output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2))
        if item.rfilename.endswith('.safetensors'):
            print(json.dumps(record), flush=True)
    receipt['complete'] = True
    (args.output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2))
    print('Complete', args.output, flush=True)


if __name__ == '__main__':
    main()
