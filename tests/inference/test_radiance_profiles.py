"""Launch profiles become direct llama-swap commands; nothing is launched here."""
import json
from pathlib import Path
import shlex
import tempfile
import unittest

from support import ROOT
import radiance_profiles
from radiance_profiles import ProfileError, launch, load

PROFILES = ROOT / 'deploy/llama-swap/profiles'
RADIANCE = str(ROOT / 'build/bin/radiance')
HOME = f'RADIANCE_HOME={ROOT}/build/radiance_home'


class DeployedProfileTests(unittest.TestCase):
    # The GpuLease flags are appended only for the rollback configuration (mem-manager = off).
    def test_text_dynamic_profile_names_the_policy_and_no_image_peak(self):
        profile = load(PROFILES / 'radiance-swift-dynamic.json')
        cmd, env = launch(profile, manager='off')
        command = shlex.split(cmd)
        self.assertEqual(command[0], RADIANCE)
        self.assertEqual(command[command.index('--port') + 1], '${PORT}')
        self.assertIn('--port ${PORT} ', cmd)  # the macro must stay unquoted
        self.assertEqual(command[-2:], ['--gpu-policy', profile['dynamic_gpu_policy']])
        for flag in ('--gpu-peak-mib', '--image-first-virtual-kv', '--shared-gpu-device'):
            self.assertNotIn(flag, command)
        self.assertEqual(env, [HOME])
        self.assertNotIn('{', cmd.replace('${PORT}', ''))

    def test_image_profile_carries_policy_and_peak(self):
        profile = load(PROFILES / 'native-qwen-image.json')
        cmd, env = launch(profile, manager='off')
        command = shlex.split(cmd)
        self.assertEqual(command[0], RADIANCE)
        self.assertEqual(command[-4:], ['--gpu-policy', profile['dynamic_gpu_policy'],
                                        '--gpu-peak-mib', str(profile['peak_vram_mib'])])
        self.assertEqual(env, [HOME])

    def test_shared_gpu_memory_profile(self):
        profile = load(PROFILES / 'radiance-swift-with-critic.json')
        command = shlex.split(launch(profile, manager='off')[0])
        shared = profile['shared_gpu_memory']
        self.assertEqual(command[-4:], ['--shared-gpu-device', shared['device'],
                                        '--shared-gpu-min-headroom-mib', str(shared['minimum_headroom_mib'])])
        self.assertNotIn('--gpu-policy', command)

    def test_with_the_memory_manager_on_no_lease_flag_is_emitted(self):
        # Stage 4 (docs/MEMORY_PRESSURE.md §5.5): the engines arbitrate the card through the board.
        for name in ('radiance-swift-dynamic.json', 'native-qwen-image.json', 'native-krea2.json',
                     'radiance-swift-with-critic.json'):
            with self.subTest(profile=name):
                profile = load(PROFILES / name)
                command = shlex.split(launch(profile, manager='on')[0])
                self.assertFalse(set(radiance_profiles.DERIVED_FLAGS) & set(command), command)
                source = [part.replace('{root}', str(ROOT)).replace('{port}', '${PORT}') for part in profile['command']]
                self.assertEqual(command, source)

    def test_with_the_memory_manager_on_the_router_limit_is_the_engines_admission(self):
        # --max-queued-requests + --max-waiting-requests (radiance.conf), so the router never
        # queues ahead of the engine.
        waiting = radiance_profiles.option([], '--max-waiting-requests', 32)
        profile = load(PROFILES / 'native-krea2.json')
        model = radiance_profiles.apply({'ttl': 0, 'concurrencyLimit': 32}, profile, manager='on')
        self.assertEqual(model['concurrencyLimit'], 4 + waiting)
        model = radiance_profiles.apply({'ttl': 0, 'concurrencyLimit': 32}, profile, manager='off')
        self.assertEqual(model['concurrencyLimit'], 32)
        self.assertEqual(radiance_profiles.concurrency_limit(['radiance', '--max-num-seqs', '12']), 96 + waiting)

    def test_coresident_set_names_every_model(self):
        self.assertEqual(radiance_profiles.coresident(['a', 'b', 'c']), {'co-resident': 'a & b & c'})

    def test_disabled_route_profile_quotes_its_reason_and_has_no_lease(self):
        profile = load(PROFILES / 'disabled-kroma.json')
        cmd, env = launch(profile)
        source = json.loads((PROFILES / 'disabled-kroma.json').read_text())['command']
        self.assertEqual(shlex.split(cmd), [RADIANCE] + [part.replace('{port}', '${PORT}') for part in source[1:]])
        self.assertIn(' ', shlex.split(cmd)[-1])
        self.assertEqual(env, [])
        self.assertFalse(set(radiance_profiles.DERIVED_FLAGS) & set(shlex.split(cmd)))

    def test_every_deployed_profile_loads_and_every_catalog_model_renders(self):
        paths = sorted(PROFILES.glob('*.json'))
        self.assertGreaterEqual(len(paths), 11)
        for path in paths:
            with self.subTest(path=path.name):
                profile = load(path)
                if profile.get('enabled', True):
                    launch(profile)
        for model, path in radiance_profiles.catalog_profiles().items():
            with self.subTest(model=model):
                profile = load(path)
                self.assertEqual(profile['id'], model)
                self.assertEqual(shlex.split(launch(profile)[0])[0], RADIANCE)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.policy = self.folder / 'policy.json'
        self.write_policy()

    def write_policy(self, **changes):
        policy = {'device': '/sys/bus/pci/devices/0000:03:00.0', 'state_directory': str(self.folder / 'state'),
                  'safety_mib': 512, 'minimum_kv_mib': 1024, 'admission_timeout_seconds': 1}
        policy.update(changes)
        self.policy.write_text(json.dumps(policy))

    def text(self, **changes):
        profile = {'id': 'text', 'kind': 'radiance',
                   'command': ['{root}/build/bin/radiance', '--port', '{port}', '--tp', '1',
                               '--vram-reserve-mib', '1024']}
        profile.update(changes)
        return profile

    def image(self, **changes):
        profile = {'id': 'native', 'kind': 'radiance-image', 'peak_vram_mib': 4096,
                   'command': ['{root}/build/bin/radiance', '--port', '{port}']}
        profile.update(changes)
        return profile

    def stored(self, profile):
        path = self.folder / 'profile.json'
        path.write_text(json.dumps(profile))
        return path

    def test_image_first_virtual_kv_is_a_bare_flag_after_the_policy(self):
        command = shlex.split(launch(self.text(dynamic_gpu_policy=str(self.policy),
                                               image_first_virtual_kv=True), manager='off')[0])
        self.assertEqual(command[-3:], ['--gpu-policy', str(self.policy), '--image-first-virtual-kv'])
        self.assertNotIn('--image-first-virtual-kv', launch(self.text(dynamic_gpu_policy=str(self.policy)), manager='off')[0])
        for profile in (self.text(image_first_virtual_kv=True),
                        self.text(image_first_virtual_kv=1, dynamic_gpu_policy=str(self.policy)),
                        self.image(image_first_virtual_kv=True, dynamic_gpu_policy=str(self.policy))):
            with self.assertRaises(ProfileError):
                launch(profile)

    def test_all_lease_flags_together_in_a_fixed_order(self):
        profile = self.text(dynamic_gpu_policy=str(self.policy), image_first_virtual_kv=True,
                            shared_gpu_memory={'device': '/sys/devices/gpu', 'minimum_headroom_mib': 128})
        self.assertEqual(shlex.split(launch(profile, manager='off')[0])[7:],
                         ['--gpu-policy', str(self.policy), '--image-first-virtual-kv',
                          '--shared-gpu-device', '/sys/devices/gpu', '--shared-gpu-min-headroom-mib', '128'])

    def test_image_without_policy_takes_no_lease(self):
        self.assertEqual(shlex.split(launch(self.image())[0]), [RADIANCE, '--port', '${PORT}'])

    def test_environment_and_placeholders_render(self):
        profile = self.image(command=['{root}/build/bin/radiance', '--listen=127.0.0.1:{port}',
                                      '--note', "it's {config_path}"],
                             environment={'RADIANCE_HOME': '{root}/build/radiance_home', 'SPACED': 'a b', 'EMPTY': ''})
        path = self.stored(profile)
        cmd, env = launch(load(path))
        self.assertEqual(shlex.split(cmd), [RADIANCE, '--listen=127.0.0.1:${PORT}', '--note', f"it's {path.resolve()}"])
        self.assertEqual(env, [HOME, 'SPACED=a b', 'EMPTY='])
        self.assertEqual(launch(profile | {'command': profile['command'][:2]}, root='/elsewhere')[1][0],
                         'RADIANCE_HOME=/elsewhere/build/radiance_home')
        with self.assertRaisesRegex(ProfileError, 'config_path'):
            launch(profile)  # not loaded from a file

    def test_apply_replaces_command_and_environment_in_place(self):
        model = {'cmd': 'python -m old', 'env': ['STALE=1'], 'useModelName': 'native', 'ttl': 0}
        updated = radiance_profiles.apply(model, self.image(environment={'A': 'b'}), manager='off')
        self.assertEqual(list(updated), ['cmd', 'env', 'useModelName', 'ttl'])
        self.assertEqual(updated['env'], ['A=b'])
        self.assertEqual(model['env'], ['STALE=1'])
        self.assertNotIn('env', radiance_profiles.apply(model, self.image(), manager='off'))
        self.assertEqual(list(radiance_profiles.apply({'ttl': 0}, self.image(), manager='off')), ['cmd', 'ttl'])
        # With the manager on, the router limit is added.
        self.assertEqual(list(radiance_profiles.apply({'ttl': 0}, self.image(), manager='on')),
                         ['cmd', 'ttl', 'concurrencyLimit'])

    def test_resolved_arguments_for_direct_launch(self):
        profile = self.image(dynamic_gpu_policy=str(self.policy))
        self.assertEqual(radiance_profiles.arguments(profile, 5899, manager='off'),
                         [RADIANCE, '--port', '5899', '--gpu-policy', str(self.policy), '--gpu-peak-mib', '4096'])
        self.assertEqual(radiance_profiles.arguments(profile, 5899, manager='on'), [RADIANCE, '--port', '5899'])

    def test_retired_kinds_are_rejected(self):
        comfy = {'id': 'comfy-kroma', 'kind': 'comfyui', 'engine': {'command': ['python', 'main.py']}}
        with self.assertRaisesRegex(ProfileError, 'ComfyUI services were retired'):
            load(self.stored(comfy))
        with self.assertRaisesRegex(ProfileError, 'ComfyUI services were retired'):
            launch(comfy)
        with self.assertRaisesRegex(ProfileError, 'PyTorch HTTP/pipe serving was retired'):
            load(self.stored({'id': 'retired', 'kind': 'pytorch'}))
        with self.assertRaisesRegex(ProfileError, 'kind must be'):
            launch(self.text(kind='other'))

    def test_disabled_profile_validates_but_cannot_be_launched(self):
        profile = load(self.stored(self.text(enabled=False, disabled_reason='archive removed')))
        with self.assertRaisesRegex(ProfileError, 'service is disabled: archive removed'):
            launch(profile)

    def test_invalid_profiles_fail_at_generation(self):
        cases = [self.image(command=[]), self.image(command='radiance'), self.image(command=[None]),
                 self.image(command=['']), self.image(peak_vram_mib=True), self.image(peak_vram_mib=0),
                 self.image(peak_vram_mib=1.5), self.image(environment={'A': 12}),
                 self.image(environment={'A=B': 'value'}), self.text(environment=['A=b']),
                 self.image(command=['native', '{unknown}', '{port}']),
                 self.image(environment={'A': '{port}'}),
                 self.image(command=['native']),  # llama-swap could not assign the port
                 self.image(command=['native', '{port}', '${MODEL_ID}']),
                 self.image(command=['native', '{port}', 'two\nlines']),
                 self.image(environment={'A': '${PORT}'}),
                 self.image(command=['native', '{port}', '--gpu-peak-mib', '1']),
                 self.text(command=['radiance', '--port', '{port}', '--gpu-policy', str(self.policy)]),
                 self.text(id=''), self.text(enabled='yes'),
                 # --max-n spelled out: radiance.conf's [global] max-n would otherwise apply.
                 self.text(command=['radiance', '--port', '{port}', '--max-num-seqs', '1', '--max-n', '8',
                                    '--max-queued-requests', '5']),
                 self.text(shared_gpu_memory={'device': 'relative', 'minimum_headroom_mib': 128}),
                 self.text(shared_gpu_memory={'device': '/sys/gpu', 'minimum_headroom_mib': 0}),
                 self.text(shared_gpu_memory={'device': '/sys/gpu', 'minimum_headroom_mib': 2048}),
                 self.text(command=['radiance', '--port', '{port}'],
                           shared_gpu_memory={'device': '/sys/gpu', 'minimum_headroom_mib': 128}),
                 self.image(shared_gpu_memory={'device': '/sys/gpu', 'minimum_headroom_mib': 128}),
                 self.text(dynamic_gpu_policy='relative/policy.json'),
                 self.text(dynamic_gpu_policy=str(self.folder / 'missing.json')),
                 self.image(dynamic_gpu_policy=str(self.policy), peak_vram_mib=512)]
        for profile in cases:
            with self.subTest(profile=profile), self.assertRaises(ProfileError):
                launch(profile)

    def test_policy_fields_the_engine_needs_are_checked(self):
        for changes in ({'safety_mib': 0}, {'minimum_kv_mib': '1024'}, {'admission_timeout_seconds': -1},
                        {'minimum_context_tokens': 0}, {'state_directory': 'runtime/llama-swap/gpu-budget'},
                        {'device': 'card0'}):
            self.write_policy(**changes)
            with self.subTest(changes=changes), self.assertRaises(ProfileError):
                launch(self.text(dynamic_gpu_policy=str(self.policy)))
        self.write_policy(minimum_context_tokens=32768)
        launch(self.text(dynamic_gpu_policy=str(self.policy)))

    def test_deployed_policy_is_absolute(self):
        policy = radiance_profiles.validate_policy(str(ROOT / 'deploy/llama-swap/gpu-policy.json'))
        self.assertEqual(policy['state_directory'], '/opt/radiance/runtime/llama-swap/gpu-budget')


if __name__ == '__main__':
    unittest.main()
