"""Run both legacy client listeners; never start an inference engine."""
import argparse
import asyncio
import contextlib
import json
import signal

import uvicorn

from .config import load
from .http import create_app, legacy_policy
from .runner import Runner


async def serve(settings, router, registry):
    from pathlib import Path
    proxy = json.loads(Path(settings['legacy_proxy_config']).read_text())
    for listener in settings['listeners']: legacy_policy(proxy, listener['legacy_server'])
    runner = Runner(settings, registry, router['apiKeys'][0])
    servers = [uvicorn.Server(uvicorn.Config(
        create_app(settings, listener, registry, runner, proxy),
        host=listener['host'], port=listener['port'], access_log=False,
        proxy_headers=False, log_level='warning', lifespan='on', timeout_graceful_shutdown=20)) for listener in settings['listeners']]
    loop = asyncio.get_running_loop()
    def stop():
        for server in servers: server.should_exit = True
    for sig in (signal.SIGTERM, signal.SIGINT): loop.add_signal_handler(sig, stop)
    for server in servers:
        # One signal owner for the pair, so both listeners stop together.
        server.capture_signals = contextlib.nullcontext
    tasks = [asyncio.create_task(server.serve()) for server in servers]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        stop()
        await asyncio.gather(*pending)
        for task in done: task.result()
    finally:
        stop()
        await runner.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    settings, router, registry = load(args.config)
    if args.check:
        from pathlib import Path
        proxy = json.loads(Path(settings['legacy_proxy_config']).read_text())
        for listener in settings['listeners']: legacy_policy(proxy, listener['legacy_server'])
        print(json.dumps({'listeners': [x['public_url'] + '/mcp' for x in settings['listeners']],
                          'workflows': len(registry.blueprints), 'auth': 'existing Basic bcrypt accounts',
                          'backend': settings['router_url']}))
        return
    asyncio.run(serve(settings, router, registry))


if __name__ == '__main__': main()
