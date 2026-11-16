"""scripts/radiance-capacity.py reads the manager (/manager/status, /running) and each running
worker's loopback /capacity and /admin/mem; it used to read the retired board and reported every
model "not loaded" (audit 3.5)."""
import json
import subprocess
import sys
import tempfile
import unittest

from fakes import ROOT, SECRET, Server, authorized, write_conf

GIB = 1 << 30


def engine(model, in_flight, committed):
    def handle(srv, method, path, headers, body):
        if path == '/capacity':
            return 200, {'model': model, 'in_flight': in_flight, 'queue_cap': 24, 'max_num_seqs': 12,
                         'waiting': 1, 'max_waiting': 32, 'admission_policy': 'wait', 'retry_after_seconds': 1}
        if path == '/admin/mem':
            # The engine refuses a forwarded request (loopback only, core/server/admin.cpp).
            if headers.get('X-Forwarded-For'):
                return 403, {'error': 'loopback_only'}
            return 200, {'model': model, 'state': 'warm', 'admission': {'admitted': in_flight, 'waiting': 1},
                         'tiers': {'vram': {'capacity': 32 * GIB, 'free': 2 * GIB, 'headroom': GIB, 'level': 'none',
                                            'self': {'committed': committed, 'slack': 0, 'kv_idle': 0, 'weights': committed}}}}
        return 404, {}
    return Server(handle)


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.swift = engine('radiance-swift', 2, 18 * GIB)
        self.krea = engine('krea2', 0, 7 * GIB)
        workers = [
            {'model': 'krea2', 'use': 'image', 'state': 'ready', 'pid': 111, 'port': self.krea.port,
             'in_flight': 0, 'held': 0, 'limit': 36, 'starts': 2},
            {'model': 'kroma-031', 'use': 'image', 'state': 'stopped', 'pid': None, 'port': None,
             'in_flight': 0, 'held': 0, 'limit': 32, 'starts': 0},
            {'model': 'radiance-swift', 'use': 'text', 'state': 'ready', 'pid': 222, 'port': self.swift.port,
             'in_flight': 2, 'held': 0, 'limit': 56, 'starts': 1},
        ]

        def manager(srv, method, path, headers, body):
            if not authorized(headers):
                return 401, {'error': {'message': 'a valid API key is required'}}
            if path == '/manager/status':
                return 200, {'manager': {'pid': 1, 'protocol': 9, 'pool': {'chunks': 80, 'held': 60},
                                         'arbiter': {'granted': 130, 'refused': 0}}, 'workers': workers}
            if path == '/running':
                return 200, {'running': [{'model': w['model'], 'state': w['state'], 'pid': w['pid'],
                                          'proxy': f"http://127.0.0.1:{w['port']}", 'ttl': 0}
                                         for w in workers if w['state'] != 'stopped']}
            return 404, {}
        self.manager = Server(manager)
        self.temp = tempfile.TemporaryDirectory()
        self.conf = write_conf(self.temp.name, self.manager.port)

    def tearDown(self):
        for s in (self.swift, self.krea, self.manager):
            s.close()
        self.temp.cleanup()

    def run_tool(self, *args):
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/radiance-capacity.py'), '--config', str(self.conf), *args],
                           capture_output=True, text=True, timeout=30)
        self.assertNotIn(SECRET, r.stdout + r.stderr)
        return r

    def test_resident_workers_report_their_queue_and_memory_through_the_manager(self):
        r = self.run_tool()
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        models = {m['model']: m for m in data['models']}
        self.assertEqual(set(models), {'krea2', 'kroma-031', 'radiance-swift'})
        swift = models['radiance-swift']
        self.assertEqual((swift['state'], swift['pid'], swift['port']), ('ready', 222, self.swift.port))
        self.assertEqual((swift['in_flight'], swift['queue_cap'], swift['waiting'], swift['max_waiting']), (2, 24, 1, 32))
        self.assertEqual(swift['free_slots'], 24 + 32 - 2 - 1)
        self.assertEqual(swift['limit'], 56)
        self.assertEqual(swift['vram']['committed'], 18 * GIB)
        self.assertEqual(models['krea2']['vram']['committed'], 7 * GIB)
        self.assertEqual(models['kroma-031']['state'], 'stopped')
        self.assertNotIn('vram', models['kroma-031'])
        self.assertEqual(data['vram']['capacity'], 32 * GIB)
        self.assertEqual(data['manager']['arbiter']['granted'], 130)
        # Every request to the manager carried the key; the workers were asked on loopback, directly.
        self.assertTrue(all(authorized(h) for _, _, h, _ in self.manager.requests))
        paths = {p for _, p, _, _ in self.manager.requests}
        self.assertLessEqual({'/manager/status', '/running'}, paths)
        self.assertIn('/admin/mem', {p for _, p, _, _ in self.swift.requests})

    def test_brief_lists_one_line_per_model(self):
        r = self.run_tool('--brief')
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.strip().splitlines()
        swift = next(l for l in lines if l.startswith('radiance-swift'))
        self.assertIn('ready', swift)
        self.assertIn('18.0 GiB', swift)
        self.assertTrue(any(l.startswith('kroma-031') and 'stopped' in l for l in lines), lines)
        self.assertFalse(any('not loaded' in l for l in lines if l.startswith(('radiance-swift', 'krea2'))), lines)

    def test_a_wrong_key_is_an_error_that_does_not_show_the_key(self):
        (self.conf.parent / 'keys').write_text('wrong-key-0000\n')
        r = self.run_tool()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('401', r.stderr)
        self.assertNotIn('wrong-key-0000', r.stdout + r.stderr)


if __name__ == '__main__':
    unittest.main()
