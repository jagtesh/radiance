import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from host_parity_audit import audit, direct_calls, symbol_ranges, SYMBOLS


class HostParityAuditTests(unittest.TestCase):
    def test_rejects_unpinned_image_before_tools_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / 'engine'
            engine.write_bytes(b'not the reviewed engine')
            out = Path(tmp) / 'evidence'
            with patch('host_parity_audit.subprocess.check_output') as command:
                with self.assertRaisesRegex(ValueError, 'unreviewed binary'):
                    audit(engine, out)
                command.assert_not_called()
            self.assertFalse(out.exists())

    def test_exact_symbols_keep_lambdas_cold_clones_and_ctor_aliases_out(self):
        text = '\n'.join(f'{i+1:016x} 0000000000000010 T {name}'
                         for i, name in enumerate(SYMBOLS.values()))
        text += '\n000000000000ffff 0000000000000010 t ' + SYMBOLS['round'] + '.cold'
        text += '\n000000000000ffff 0000000000000010 T ' + SYMBOLS['constructor'].replace('C1E', 'C2E')
        found = symbol_ranges(text)
        self.assertEqual(len(found), len(SYMBOLS))
        self.assertEqual(found['round'], (9, 16))
        with self.assertRaisesRegex(ValueError, 'missing exact symbols'):
            symbol_ranges(text.replace(SYMBOLS['block_verify'], 'unrelated'))
        with self.assertRaisesRegex(ValueError, 'duplicate exact symbol'):
            symbol_ranges(text + '\n000000000000ffff 0000000000000010 T ' + SYMBOLS['round'])

    def test_direct_calls_do_not_turn_jumps_or_indirect_calls_into_route_evidence(self):
        assembly = '''
  10ed25: call   1442d0 <megacapybara::Sampler::block_verify(float const* const*)>
  10ed2a: jmp    1442d0 <megacapybara::Sampler::block_verify(float const* const*)>
  10ed2f: call   *%rax
  10ed31: callq  1438d0 <megacapybara::Sampler::rrs(float const*)>
  10ed36: call   *0x123(%rip) # 1442d0 <indirect>
'''
        calls = direct_calls(assembly)
        self.assertEqual([c['site'] for c in calls], ['0x10ed25', '0x10ed31'])
        self.assertEqual([c['target'] for c in calls], ['0x1442d0', '0x1438d0'])


if __name__ == '__main__':
    unittest.main()
