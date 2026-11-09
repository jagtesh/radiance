"""Account for an existing GPU tenant when launching a shared Radiance profile."""
from pathlib import Path


def memory_bytes(value):
    amount, *unit = value.split()
    multiplier = {"KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "B": 1}[unit[0]] if unit else 1
    return int(amount) * multiplier


def resident_client_memory(device, proc=Path("/proc"), pids=None):
    clients = {}
    processes = proc.glob("[0-9]*") if pids is None else (proc / str(pid) for pid in pids)
    for process in processes:
        try:
            for info in (process / "fdinfo").iterdir():
                fields = dict(line.split(":", 1) for line in info.read_text().splitlines() if ":" in line)
                if fields.get("drm-pdev", "").strip() != device:
                    continue
                client = fields["drm-client-id"].strip()
                clients[client] = max(0, memory_bytes(fields["drm-resident-vram"]) - memory_bytes(fields["drm-shared-vram"]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sum(clients.values())


def radiance_command(command, config):
    shared = config.get("shared_gpu_memory")
    if shared is None:
        return command
    used = int((Path(shared["device"]) / "mem_info_vram_used").read_text())
    capacity = int((Path(shared["device"]) / "mem_info_vram_total").read_text())
    if not 0 <= used <= capacity:
        raise ValueError("invalid shared GPU memory accounting")
    index = command.index("--gpu-headroom-mib") + 1
    reserve = int(command[index])
    # Device-wide usage can include retired allocations awaiting driver cleanup.
    # Credit only private resident allocations belonging to live DRM clients.
    resident = min(used, resident_client_memory(Path(shared["device"]).name))
    remaining = max(shared["minimum_headroom_mib"], reserve - resident // (1024 ** 2))
    command = list(command)
    command[index] = str(remaining)
    return command
