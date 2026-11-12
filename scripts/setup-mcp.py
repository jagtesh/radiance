#!/usr/bin/env python3
"""Install the isolated MCP adapter runtime. Does not start/restart any service."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    runtime = ROOT / 'runtime/mcp/venv'
    subprocess.run(['uv', 'venv', '--allow-existing', '--python', '/code/ComfyUI/.venv/bin/python', str(runtime)], check=True)
    subprocess.run(['uv', 'pip', 'sync', '--python', str(runtime / 'bin/python'), '--require-hashes',
                    str(ROOT / 'mcp_adapter/requirements.lock')], check=True)
    subprocess.run([str(runtime / 'bin/python'), '-m', 'mcp_adapter', '--config',
                    str(ROOT / 'deploy/mcp/config.json'), '--check'], cwd=ROOT, check=True)
    print('MCP runtime installed; no services started or restarted.')


if __name__ == '__main__': main()
