"""scripts/kv-multiturn-recall.py --saved finds its engine through the manager (/manager/status), not
the retired board (it exited "is not on the board", audit 3.5), and compares the saved pass with the
warm one only where both hit at the same depth (it assumed equal depths everywhere)."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

from fakes import ROOT, SECRET, Server, authorized, write_conf

N_TURNS = 20
FACTS = 'The code is QX-4471 and the archivist was Ilse Varga.'


class Fleet:
    """One served model, radiance-swift, whose worker is a real (sleeping) process: an exit order
    kills it, and the next request through the fake manager starts another, which reports the
    save it adopted."""

    def __init__(self, depth_shift_turns=(), lose_restore=False, reword_turns=()):
        self.lock = threading.Lock()
        self.proc = None
        self.started_after_exit = False
        self.depth_shift_turns = set(depth_shift_turns)
        self.lose_restore = lose_restore
        self.reword_turns = set(reword_turns)
        self.restored = 0
        self.exit_orders = 0
        self.worker = Server(self.handle_worker)
        self.manager = Server(self.handle_manager)

    def start(self):
        self.proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def handle_manager(self, srv, method, path, headers, body):
        if not authorized(headers):
            return 401, {'error': {'message': 'a valid API key is required'}}
        if path == '/manager/status':
            with self.lock:
                w = {'model': 'radiance-swift', 'state': 'ready' if self.alive() else 'stopped',
                     'pid': self.proc.pid if self.alive() else None, 'port': self.worker.port if self.alive() else None}
            return 200, {'manager': {}, 'workers': [w]}
        if path == '/v1/chat/completions':
            req = json.loads(body)
            with self.lock:
                fresh = not self.alive()
                if fresh:
                    self.start()
                    self.started_after_exit = self.exit_orders > 0
                    self.restored = 0
            turn = sum(1 for m in req['messages'] if m['role'] == 'user')
            prompt = 2000 * turn
            cached = prompt - 40
            if fresh and self.exit_orders and turn in self.depth_shift_turns:
                cached = prompt - 900          # resumed from an earlier snapshot: a deeper prefill
            if turn == 1 and not getattr(self, 'warmed', False):
                cached, self.warmed = 0, True  # the very first turn of the cold pass is cold
            if fresh and self.exit_orders and not self.lose_restore:
                self.restored = 1
            text = FACTS if turn == N_TURNS else f'noted record batch {turn}'
            if fresh and self.exit_orders and turn in self.depth_shift_turns | self.reword_turns:
                text += ' (worded a little differently)'
            return 200, {'choices': [{'message': {'role': 'assistant', 'content': text}}],
                         'usage': {'prompt_tokens': prompt, 'completion_tokens': 400,
                                   'prompt_tokens_details': {'cached_tokens': cached}}}
        return 404, {}

    def handle_worker(self, srv, method, path, headers, body):
        if path == '/admin/mem/exit' and method == 'POST':
            with self.lock:
                self.exit_orders += 1
                self.proc.kill()
                self.proc.wait()
            return 200, {'state': 'exiting'}
        if path == '/admin/mem':
            return 200, {'kv_exec': {'saved': {'restored': {'requests': self.restored},
                                               'adopted': {'entries': 3000 if self.restored else 0}}}}
        return 404, {}

    def close(self):
        if self.alive():
            self.proc.kill()
            self.proc.wait()
        self.worker.close()
        self.manager.close()


class RecallSavedTests(unittest.TestCase):
    def run_saved(self, fleet):
        self.addCleanup(fleet.close)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        conf = write_conf(temp.name, fleet.manager.port)
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/kv-multiturn-recall.py'), '--saved', '--config', str(conf),
                            '--exit-turns', '2,8,14,20'],
                           capture_output=True, text=True, timeout=120, env={**os.environ, 'OUT': temp.name})
        self.assertNotIn(SECRET, r.stdout + r.stderr)
        return r

    def test_exits_are_ordered_on_the_workers_port_from_the_manager_and_restores_pass(self):
        fleet = Fleet(depth_shift_turns={8})
        r = self.run_saved(fleet)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-2000:])
        self.assertIn('PASS', r.stdout)
        self.assertEqual(fleet.exit_orders, 4)
        # Turn 8 resumed from an earlier snapshot: reported, not a failure.
        self.assertIn('other depths (reported only): turns [8]', r.stdout)
        for line in ('turn  2', 'turn 14', 'turn 20'):
            self.assertIn('restored from the save', next(l for l in r.stdout.splitlines() if '[saved] ' + line in l))

    def test_a_different_answer_at_the_same_depth_fails(self):
        r = self.run_saved(Fleet(reword_turns={14}))
        self.assertEqual(r.returncode, 1, r.stdout[-3000:] + r.stderr[-2000:])
        self.assertIn('saved and warm differ at the same depth on turns [14]', r.stdout)

    def test_a_turn_after_an_exit_that_was_not_restored_fails(self):
        r = self.run_saved(Fleet(lose_restore=True))
        self.assertEqual(r.returncode, 1, r.stdout[-3000:] + r.stderr[-2000:])
        self.assertIn('turn 2 after an exit was not restored from the save', r.stdout)


if __name__ == '__main__':
    unittest.main()
