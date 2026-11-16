"""The checked-in deployment, as the manager and the engine read it: every path it names resolves,
nothing points into the retired llama-swap trees, and the catalog clients rely on is the one the
manager serves (llama-swap's test_checked_in_catalog_is_current and "every catalog model renders")."""
import json
import os
from pathlib import Path
import subprocess
import unittest

from fakes import ROOT

BIN = Path(__file__).resolve().parents[2] / 'build/bin'   # this tree's build, whichever ROOT is checked
RADIANCE = BIN / 'radiance'
MANAGER = BIN / 'radiance-manager'


def parse_ini(text):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    import manager_client
    return manager_client.parse_ini(text)


def table(text, prefix='--'):
    """--print-config's rows (radiance's and the manager's): name -> value. The source is the
    bracketed group that ends a line, which may hold brackets itself."""
    rows = {}
    for line in text.splitlines():
        name, _, rest = line.partition(' ')
        rest = rest.rstrip()
        if not name.startswith(prefix) or not rest.endswith(']'):
            continue
        depth = 0
        for k in range(len(rest) - 1, -1, -1):
            depth += {']': 1, '[': -1}.get(rest[k], 0)
            if depth == 0:
                rows[name] = rest[:k].strip()
                break
    return rows


def print_config(*args):
    r = subprocess.run([str(RADIANCE), *args, '--print-config'], capture_output=True, text=True, cwd=BIN.parents[1], timeout=60)
    if r.returncode != 0:
        raise AssertionError(r.stderr)
    return table(r.stdout)


def is_new_calib(value):
    return value == 'runtime/mem/calib.json' or value == str(ROOT / 'runtime/mem/calib.json')


class DeployPathTests(unittest.TestCase):
    def setUp(self):
        self.conf = parse_ini((ROOT / 'radiance.conf').read_text())

    @unittest.skipUnless(RADIANCE.exists(), 'build/bin/radiance is not built')
    def test_the_calibration_file_resolves_outside_the_llama_swap_tree(self):
        # The engine's built-in default, and what every served model resolves from radiance.conf.
        self.assertEqual(print_config('--no-config', '--model', '/nonexistent.rad')['--mem-calib'], 'runtime/mem/calib.json')
        for model in ('radiance-swift', 'krea2'):
            value = print_config('--config', str(ROOT / 'radiance.conf'), '--served-model-name', model)['--mem-calib']
            self.assertTrue(is_new_calib(value), f'{model}: {value}')
        self.assertNotIn('llama-swap', (ROOT / 'radiance.defaults.conf').read_text().split('mem-calib =')[1].splitlines()[0])
        if os.environ.get('RADIANCE_TEST_DEPLOYED'):   # the machine's own runtime/, not a checkout's
            calib = json.loads((ROOT / 'runtime/mem/calib.json').read_text())
            self.assertTrue(calib)

    def test_every_image_aux_config_and_its_lora_profiles_resolve(self):
        seen = 0
        for section, rows in self.conf.items():
            for key, value in rows:
                if key != 'image-aux-config':
                    continue
                aux = ROOT / value
                self.assertTrue(aux.is_file(), f'[{section}] {value}')
                spec = json.loads(aux.read_text())
                if 'lora_profiles_file' in spec:
                    profiles = (aux.parent / spec['lora_profiles_file']).resolve()
                    self.assertTrue(profiles.is_file(), f'[{section}] {profiles}')
                    self.assertNotIn('llama-swap', str(profiles))
                    seen += 1
        self.assertGreaterEqual(seen, 1)

    def test_nothing_checked_in_points_into_the_llama_swap_trees(self):
        r = subprocess.run(['git', 'grep', '-n', '-E', r'(deploy|runtime)/llama-swap|active\.yaml|llama-swap\.service',
                            '--', 'core', 'manager', 'scripts', 'deploy', 'mcp_adapter', 'tests', 'tools', 'plugin',
                            'radiance.conf', 'radiance.defaults.conf', 'AGENTS.md', 'start.sh', 'build.sh',
                            ':!tests/router_tools/test_deploy_paths.py',
                            ':!deploy/radiance-update'],   # dated records of past engine updates
                           capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.stdout, '', 'references to the retired llama-swap deployment:\n' + r.stdout)
        self.assertFalse((ROOT / 'deploy/llama-swap').exists())
        self.assertFalse((ROOT / 'deploy/manager/rollback-to-llama-swap.sh').exists())


@unittest.skipUnless(MANAGER.exists() and RADIANCE.exists(), 'build/bin is not built')
class ManagerCatalogTests(unittest.TestCase):
    def run_manager(self, *args):
        return subprocess.run([str(MANAGER), '--config', str(ROOT / 'radiance.conf'), *args],
                              capture_output=True, text=True, cwd=ROOT, timeout=120)

    def setUp(self):
        keys = ROOT / 'runtime/manager/api-keys'
        if not os.access(keys, os.R_OK):
            self.skipTest('the API key file is not readable here')

    def test_every_served_model_resolves_through_the_engine(self):
        r = self.run_manager('--check')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        conf = parse_ini((ROOT / 'radiance.conf').read_text())
        served = [s[len('model:'):] for s in conf if s.startswith('model:')
                  and dict(conf.get('manager:' + s[len('model:'):], [])).get('enabled', 'on') != 'off']
        for model in served:
            self.assertTrue(any(l.startswith(model + ' ') and 'ok, limit' in l for l in r.stdout.splitlines()),
                            f'{model}: {r.stdout}')

    def test_the_ids_clients_use_are_served(self):
        r = self.run_manager('--print-config')
        self.assertEqual(r.returncode, 0, r.stderr)
        ids = set()
        for name, value in table(r.stdout, prefix='').items():
            if name.endswith('.enabled'):
                ids.add(name[:-len('.enabled')])
            elif name.endswith('.aliases'):
                ids.update(a.strip() for a in value.split(',') if a.strip())
        ids.update(line.split()[1] for line in r.stdout.splitlines() if line.startswith('preset '))
        mcp = json.loads((ROOT / 'deploy/mcp/config.json').read_text())
        self.assertLessEqual(set(mcp['workflows']), ids)
        self.assertIn(mcp['default_workflow'], ids)
        # The Mac's adapters, the presets and the manager's own config agree on krea2's routes.
        presets = json.loads((ROOT / 'deploy/manager/presets.json').read_text())
        for pid, preset in presets.items():
            if not pid.startswith('_'):
                self.assertIn(preset['model'], ids, pid)


if __name__ == '__main__':
    unittest.main()
