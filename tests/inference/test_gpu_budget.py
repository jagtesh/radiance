import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from inference_service.gpu_budget import radiance_command, resident_client_memory, memory_bytes


class SharedBudgetTests(unittest.TestCase):
    def test_existing_tenant_is_counted_once_and_room_for_growth_remains(self):
        with tempfile.TemporaryDirectory() as directory:
            device = Path(directory)
            (device / "mem_info_vram_total").write_text(str(32 * 1024 ** 3))
            config = {"shared_gpu_memory": {"device": directory, "minimum_headroom_mib": 128}}
            command = ["radiance", "--gpu-headroom-mib", "9776"]
            for used_mib, expected in [(0, 9776), (256, 9520), (4096, 5680), (9216, 560), (10000, 128)]:
                with self.subTest(used_mib=used_mib):
                    (device / "mem_info_vram_used").write_text(str(used_mib * 1024 ** 2))
                    with patch("inference_service.gpu_budget.resident_client_memory", return_value=used_mib * 1024 ** 2):
                        result = radiance_command(command, config)
                    self.assertEqual(int(result[-1]), expected)
                    self.assertGreaterEqual(used_mib + int(result[-1]), 9776)
            self.assertEqual(command[-1], "9776")

    def test_unshared_profile_keeps_native_headroom(self):
        command = ["radiance", "--gpu-headroom-mib", "9776"]
        self.assertIs(radiance_command(command, {}), command)

    def test_invalid_device_accounting_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            device = Path(directory)
            (device / "mem_info_vram_total").write_text("100")
            (device / "mem_info_vram_used").write_text("101")
            with self.assertRaisesRegex(ValueError, "invalid shared GPU"):
                radiance_command(["radiance", "--gpu-headroom-mib", "9776"],
                    {"shared_gpu_memory": {"device": directory, "minimum_headroom_mib": 128}})


class ResidentClientTests(unittest.TestCase):
    def test_drm_zero_and_memory_units(self):
        self.assertEqual(memory_bytes("0"), 0)
        self.assertEqual(memory_bytes("64 KiB"), 65536)

    def test_credits_live_private_memory_once_and_ignores_other_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for pid, device, client in [(1, "0000:03:00.0", 7), (2, "0000:03:00.0", 7), (3, "0000:04:00.0", 8)]:
                info = root / str(pid) / "fdinfo"
                info.mkdir(parents=True)
                text = f"drm-pdev: {device}\ndrm-client-id: {client}\ndrm-resident-vram: 8192 MiB\ndrm-shared-vram: 1024 MiB\n"
                (info / "4").write_text(text)
                (info / "5").write_text(text)
            self.assertEqual(resident_client_memory("0000:03:00.0", root), 7 * 1024 ** 3)

    def test_retired_device_allocations_do_not_reduce_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "mem_info_vram_total").write_text(str(32 * 1024 ** 3))
            (root / "mem_info_vram_used").write_text(str(24 * 1024 ** 3))
            config = {"shared_gpu_memory": {"device": directory, "minimum_headroom_mib": 128}}
            with patch("inference_service.gpu_budget.resident_client_memory", return_value=0):
                self.assertEqual(radiance_command(["radiance", "--gpu-headroom-mib", "9776"], config)[-1], "9776")
