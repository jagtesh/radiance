"""Verify the memory startup contract without importing Torch or touching a GPU."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inference_service.comfy_memory import prepare, activate


class ComfyMemoryTests(unittest.TestCase):
    def test_rocm_startup_and_dynamic_patcher(self):
        args = SimpleNamespace(reserve_vram=None, disable_nvml_pressure=False,
                               enable_dynamic_vram=False, vram_headroom=1.5)
        control = Mock()
        control.init_devices.side_effect = lambda devices: list(devices) == [(0, 1610612736)]
        management = SimpleNamespace(is_nvidia=lambda: False, is_amd=lambda: True,
            rocm_version=(7, 14), torch_version_numeric=(2, 14),
            get_all_torch_devices=lambda: [SimpleNamespace(index=0)])
        dynamic = object()
        patcher = SimpleNamespace(CoreModelPatcher=object(), ModelPatcherDynamic=dynamic)
        memory = SimpleNamespace(aimdo_enabled=False)
        allocator = SimpleNamespace(get_torch_version_noimport=lambda: '2.14.1+rocm7.14')
        with patch.dict(os.environ, {}, clear=True):
            prepare(args, control, allocator)
            self.assertEqual(os.environ['OCL_SET_SVM_SIZE'], '4194304')
            self.assertEqual(os.environ['TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'], '1')
        control.init.assert_called_once_with(simple_vram_headroom=None, nvml_pressure=True)
        activate(args, control, management, patcher, memory)
        self.assertIs(patcher.CoreModelPatcher, dynamic)
        self.assertTrue(memory.aimdo_enabled)
        control.set_log_info.assert_called_once()

    def test_failed_device_initialization_does_not_silently_use_legacy_patcher(self):
        args = SimpleNamespace(enable_dynamic_vram=False, vram_headroom=0)
        control = Mock()
        control.init_devices.return_value = False
        management = SimpleNamespace(is_nvidia=lambda: True, torch_version_numeric=(2, 14),
            get_all_torch_devices=lambda: [SimpleNamespace(index=0)])
        original = object()
        patcher = SimpleNamespace(CoreModelPatcher=original, ModelPatcherDynamic=object())
        memory = SimpleNamespace(aimdo_enabled=False)
        with self.assertRaisesRegex(RuntimeError, 'failed to initialize'):
            activate(args, control, management, patcher, memory)
        self.assertIs(patcher.CoreModelPatcher, original)
        self.assertFalse(memory.aimdo_enabled)
