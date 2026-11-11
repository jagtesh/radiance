"""Cross-process GPU leases for llama-swap's model launchers.

A lease is a conservative peak envelope, not current allocator occupancy. All
admissions serialize on one flock. Only confirmed Radiance unmaps may fund an
image launch. A failed request never releases another launcher's lease.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.error
import urllib.request
import uuid

from .config import ROOT

MIB = 1024 ** 2


def process_identity(pid):
    try:
        # comm may contain spaces or parentheses; starttime is field 22.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def descendants(pid):
    found, pending = set(), [pid]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        found.add(current)
        try:
            pending.extend(map(int, Path(f'/proc/{current}/task/{current}/children').read_text().split()))
        except OSError:
            pass
    return found


def rpc(port, body=None):
    request = urllib.request.Request(f'http://127.0.0.1:{port}/admin/memory',
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    deadline = time.monotonic() + 30
    while True:
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            result = json.load(exc)
        # A competing control operation has not submitted this request. Retrying
        # this explicit busy response cannot duplicate a resize or eviction.
        if result.get('error') != 'memory control already pending':
            return result
        if time.monotonic() >= deadline:
            raise RuntimeError('memory control remained busy for 30 seconds')
        time.sleep(0.02)


class Budget:
    def __init__(self, policy_path):
        self.policy = json.loads(Path(policy_path).read_text())
        self.directory = ROOT / self.policy['state_directory']
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / 'leases.json'
        self.device = Path(self.policy['device'])

    @contextmanager
    def locked(self):
        with (self.directory / 'leases.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(self.state_path.read_text()) if self.state_path.exists() else []
            state = [lease for lease in state if process_identity(lease['pid']) == lease['identity']]
            try:
                yield state
            finally:
                temporary = self.state_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(state, indent=2) + '\n')
                temporary.replace(self.state_path)

    def startup_headroom(self, lease, base_mib):
        from .gpu_budget import resident_client_memory
        with self.locked() as state:
            owners = set()
            for image in state:
                if image['kind'] == 'image':
                    owners.update(descendants(image['pid']))
            resident = resident_client_memory(self.device.name, pids=owners) // MIB
            return base_mib + max(0, lease['initial_images_mib'] - resident)

    def unspent_images_mib(self, state):
        from .gpu_budget import resident_client_memory
        unspent = 0
        for image in state:
            if image['kind'] != 'image':
                continue
            resident = resident_client_memory(self.device.name, pids=descendants(image['pid'])) // MIB
            unspent += max(0, image['peak_mib'] - resident)
        return unspent

    def image_budget(self, model, config=None, profile=None, pixels=None):
        if config is not None and config.get('kind') == 'radiance-image':
            return config['peak_vram_mib']
        from .image_budget import reservation
        if 'image_workflows' in self.policy and config is None:
            raise ValueError('workflow configuration is required for profile-aware image budgets')
        return reservation(self.policy, config or {'id': model}, profile, pixels)['reservation_mib']

    def wait_free(self, state):
        deadline = time.monotonic() + 10
        while True:
            free = (int((self.device / 'mem_info_vram_total').read_text()) - int((self.device / 'mem_info_vram_used').read_text())) // MIB
            if free >= self.unspent_images_mib(state) + self.policy['safety_mib']:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('device has insufficient free memory after confirmed KV shrink')
            time.sleep(0.05)

    def switch_image(self, token, config, profile, pixels=None):
        """Caller must have reaped its old tensor worker before invoking this method."""
        from .image_budget import reservation
        details = reservation(self.policy, config, profile, pixels)
        with self.locked() as state:
            lease = next(item for item in state if item['token'] == token)
            previous = dict(lease)
            lease.update(peak_mib=details['reservation_mib'], budget=details)
            try:
                self.apply(state)
                self.wait_free(state)
            except BaseException:
                lease.clear()
                lease.update(previous)
                self.apply(state, wait=False)
                raise
        return details

    def apply(self, state, *, wait=True):
        images = sum(lease['peak_mib'] for lease in state if lease['kind'] == 'image')
        for text in (lease for lease in state if lease['kind'] == 'text' and lease.get('ready')):
            status = rpc(text['port'])
            if not status.get('supported'):
                raise RuntimeError('running text engine does not support dynamic KV budgeting')
            baseline_kv = text['initial_kv_mib'] if text.get('image_first_virtual_kv') else text['max_kv_mib']
            target = min(text['max_kv_mib'], baseline_kv + text['initial_images_mib'] - images)
            if target < self.policy['minimum_kv_mib']:
                raise RuntimeError('image reservations would leave insufficient LLM cache')
            request = {'kv_budget_mib': target, 'evict_idle': target * MIB < status['kv_committed_bytes'], 'drain': wait}
            deadline = time.monotonic() + (self.policy['admission_timeout_seconds'] if wait else 0)
            while True:
                result = rpc(text['port'], request)
                if result.get('http_status', 200) == 200:
                    # Physical backing, including retained partial mapping granules, must fit.
                    if result['kv_committed_bytes'] > target * MIB:
                        raise RuntimeError('engine did not confirm the requested physical KV budget')
                    break
                if result.get('http_status') != 409 or time.monotonic() >= deadline:
                    # Undo a temporary drain. Preserve the current capacity on failure.
                    current = rpc(text['port'])
                    rpc(text['port'], {'max_context_tokens': current['context_limit'], 'drain': False})
                    raise RuntimeError('GPU budget admission refused: ' + result.get('error', 'unknown engine response'))
                time.sleep(0.1)

    @contextmanager
    def lease(self, config, port):
        kind = 'text' if config['kind'] == 'radiance' else 'image'
        token = uuid.uuid4().hex
        lease = {'token': token, 'pid': os.getpid(), 'identity': process_identity(os.getpid()),
                 'model': config['id'], 'kind': kind, 'port': port, 'device': str(self.device)}
        with self.locked() as state:
            if kind == 'text':
                if any(item['kind'] == 'text' for item in state):
                    raise RuntimeError('only one text model may own the GPU')
                lease['initial_images_mib'] = sum(item['peak_mib'] for item in state if item['kind'] == 'image')
                lease['ready'] = False
            else:
                if any(item['kind'] == 'text' and not item.get('ready') for item in state):
                    raise RuntimeError('text engine is starting; retry image admission after readiness')
                from .image_budget import reservation, idle_config
                startup = idle_config(config) if 'image_workflows' in self.policy and config.get('worker', {}).get('lora_profiles') else config
                lease['budget'] = ({'reservation_mib': config['peak_vram_mib'], 'method': 'native-fixed-envelope'}
                    if config['kind'] == 'radiance-image' else reservation(self.policy, startup))
                lease['peak_mib'] = lease['budget']['reservation_mib']
                free = (int((self.device / 'mem_info_vram_total').read_text()) - int((self.device / 'mem_info_vram_used').read_text())) // MIB
                if not any(item['kind'] == 'text' for item in state):
                    # Reserve all idle image envelopes too; current free memory alone can
                    # include capacity those loaded models will use in their next inference.
                    committed = sum(item['peak_mib'] for item in state if item['kind'] == 'image')
                    total = int((self.device / 'mem_info_vram_total').read_text()) // MIB
                    if committed + lease['peak_mib'] + self.policy['safety_mib'] > total:
                        raise RuntimeError('image peak reservations exceed GPU capacity')
                state.append(lease)
                try:
                    self.apply(state)
                    self.wait_free(state)
                except BaseException:
                    state.remove(lease)
                    self.apply(state, wait=False)
                    raise
            if kind == 'text':
                state.append(lease)
        try:
            yield lease
        finally:
            with self.locked() as state:
                state[:] = [item for item in state if item['token'] != token]
                try:
                    self.apply(state, wait=False)
                except (OSError, RuntimeError, ValueError) as exc:
                    # Retaining a smaller cache is safe; log failed growth and retry
                    # on the next model transition. Never undo a live image lease.
                    print(f'dynamic GPU budget: cache growth deferred: {exc}', flush=True)

    def text_ready(self, lease):
        status = rpc(lease['port'])
        if not status.get('supported'):
            raise RuntimeError('text backend lacks runtime KV control')
        with self.locked() as state:
            entry = next(item for item in state if item['token'] == lease['token'])
            entry.update(ready=True, max_kv_mib=(status['kv_max_bytes'] + MIB - 1) // MIB,
                         initial_kv_mib=status['kv_committed_bytes'] // MIB,
                         image_first_virtual_kv=status.get('image_first_virtual_kv', False))
            self.apply(state)


def run_native_image(command, env, budget):
    """Supervise a native server only to retain its shared GPU reservation.

    The native executable owns HTTP, queueing and inference. Lease cleanup in the
    caller runs only after this child is reaped and its private DRM memory clears.
    """
    from .gpu_budget import resident_client_memory
    process = subprocess.Popen(command, env=env, cwd=ROOT)
    owners = {process.pid}
    stopped = None
    def stop(signum, frame):
        nonlocal stopped
        stopped = time.monotonic()
        if process.poll() is None:
            process.send_signal(signum)
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        while process.poll() is None:
            owners.update(descendants(process.pid))
            try:
                returncode = process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if stopped is not None and time.monotonic() - stopped >= 60:
                    process.kill()
        else:
            returncode = process.wait()
        return returncode
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        else:
            process.wait()
        # Do not return capacity to text while any tracked private allocation is
        # still live. Signals remain forwarded until this release is confirmed.
        while resident_client_memory(budget.device.name, pids=owners):
            time.sleep(0.05)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_text(config, command, env, port, budget, lease):
    if config.get('image_first_virtual_kv', False) and lease['initial_images_mib']:
        env['RADIANCE_INITIAL_IMAGE_RESERVATION_MIB'] = str(lease['initial_images_mib'])
    else:
        env.pop('RADIANCE_INITIAL_IMAGE_RESERVATION_MIB', None)
    process = subprocess.Popen(command, env=env, cwd=ROOT)
    def stop(signum, frame):
        process.send_signal(signum)
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        deadline = time.monotonic() + 600
        while process.poll() is None:
            try:
                budget.text_ready(lease)
                break
            except (OSError, urllib.error.URLError):
                if time.monotonic() >= deadline:
                    raise RuntimeError('text engine readiness timed out')
                time.sleep(0.2)
        if process.poll() is not None:
            raise RuntimeError(f'text engine exited during startup: {process.returncode}')
        return process.wait()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
