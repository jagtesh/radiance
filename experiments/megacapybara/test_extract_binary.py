import unittest
from extract_binary import kernel_fields, sections, LEAVES


class SignatureTests(unittest.TestCase):
    def test_pointer_alignment_is_not_argument_alignment(self):
        self.assertEqual(kernel_fields('.param .u64 .ptr .align 1 a, .param .u32 n'),
                         ['std::uint64_t', 'std::uint32_t'])
        self.assertEqual(kernel_fields('.param .u64 .ptr .global .align 16 a'), ['std::uint64_t'])

    def test_explicit_argument_array_alignment_and_scalars(self):
        self.assertEqual(kernel_fields('.param .align 8 .b8 a[16], .param .f32 t, .param .s64 n'),
                         ['alignas(8) std::array<std::uint8_t, 16>', 'float', 'std::int64_t'])

    def test_unknown_parameter_is_not_given_a_guessed_header(self):
        self.assertIsNone(kernel_fields('.param .unknown a'))
        self.assertIsNone(kernel_fields('.param .v4 .u32 a'))

    def test_no_arbitrary_binary_leaf_execution(self):
        self.assertEqual([len(bytes.fromhex(x[1])) for x in LEAVES.values()], [44,29,26])
        for _, code in LEAVES.values(): self.assertEqual(bytes.fromhex(code)[-1], 0xc3)
        with self.assertRaises(ValueError): sections(b'not an ELF image')


if __name__ == '__main__': unittest.main()
