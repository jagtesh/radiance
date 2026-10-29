"""Real pinned llama-swap routing; no GPU models, production reloads or KV changes."""
import asyncio
import json
from pathlib import Path
import shlex
import signal
import socket
import sys
import tempfile
import unittest

from aiohttp import ClientSession,ClientTimeout,ClientError

ROOT=Path(__file__).resolve().parents[2]


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return sock.getsockname()[1]


class CriticRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_private_alias_reuses_one_process_with_global_concurrency_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            public_port,backend_port=port(),port()
            config=dict(startPort=backend_port,healthCheckTimeout=10,captureBuffer=0,
                globalConcurrencyLimit=1,includeAliasesInList=False,
                upstream=dict(ignorePaths=['^/internal/critic/']),
                models={'radiance-swift':dict(cmd=shlex.join([sys.executable,
                    str(ROOT/'tests/inference/fake_critic_backend.py')])+' --port ${PORT}',
                    useModelName='radiance-swift',checkEndpoint='/health',ttl=0,concurrencyLimit=32,
                    filters=dict(setParamsByID={'radiance-swift-critic-2k':dict(request_class='critic')}))})
            path=root/'config.json';path.write_text(json.dumps(config))
            with (root/'router.log').open('wb') as log:
                process=await asyncio.create_subprocess_exec(str(ROOT/'build/llama-swap/llama-swap'),
                    '-config',str(path),'-listen',f'127.0.0.1:{public_port}',cwd=ROOT,
                    stdout=log,stderr=log,start_new_session=True)
                try:
                    async with ClientSession(timeout=ClientTimeout(total=15)) as client:
                        base=f'http://127.0.0.1:{public_port}'
                        async with asyncio.timeout(10):
                            while True:
                                try:
                                    async with client.get(base+'/health') as response:
                                        if response.status==200: break
                                except ClientError: pass
                                await asyncio.sleep(.02)
                        hidden='/upstream/radiance-swift-critic-2k/internal/critic/chat/completions'
                        async def post(url,body):
                            async with client.post(base+url,json=body) as response:
                                return response.status,await response.json()
                        async with client.post(base+hidden,json={}) as response:
                            self.assertEqual(response.status,409)  # must not load a backend
                        code,warm=await post('/v1/chat/completions',dict(model='radiance-swift'))
                        self.assertEqual(code,200)
                        pending=asyncio.create_task(post('/v1/chat/completions',dict(model='radiance-swift',hold=True)))
                        async with asyncio.timeout(5):
                            while True:
                                async with client.get(base+'/upstream/radiance-swift/stats') as response:
                                    state=await response.json()
                                if state['normal_active']==1: break
                                await asyncio.sleep(.02)
                        reviews=await asyncio.gather(post(hidden,{}),post(hidden,{}))
                        for code,result in reviews:
                            self.assertEqual(code,200)
                            self.assertEqual(result['pid'],warm['pid'])
                            self.assertEqual(result['normal_active'],1)
                            self.assertEqual(result['critic_peak'],1)
                        async with client.get(base+'/v1/models') as response:
                            ids={m['id'] for m in (await response.json())['data']}
                        self.assertIn('radiance-swift',ids)
                        self.assertNotIn('radiance-swift-critic-2k',ids)
                        async with client.get(base+'/upstream/radiance-swift/release') as response:
                            self.assertEqual(response.status,200)
                        self.assertEqual((await pending)[0],200)
                finally:
                    process.terminate()
                    try: await asyncio.wait_for(process.wait(),5)
                    except TimeoutError:
                        import os
                        os.killpg(process.pid,signal.SIGKILL)
                        await process.wait()


if __name__=='__main__': unittest.main()
