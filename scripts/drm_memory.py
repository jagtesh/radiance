"""Per-process GPU memory from DRM fdinfo, for the measurement and validation scripts."""
from pathlib import Path


def memory_bytes(value):
    amount, *unit = value.split()
    multiplier = {"KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "B": 1}[unit[0]] if unit else 1
    return int(amount) * multiplier


def descendants(pid):
    """The process and every live descendant."""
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


def resident_client_memory(device, proc=Path("/proc"), pids=None):
    """Private resident VRAM in bytes on a PCI device, counting each DRM client once."""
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
