"""CPU-only stand-in for the private tensor worker's pipe protocol."""
import base64
import json
import os
import signal
import sys
import time

print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    options = json.loads(line)
    if options["prompt"] == "crash":
        os._exit(1)
    if options["prompt"] == "oom":
        os.kill(os.getpid(), signal.SIGKILL)
    if options["prompt"] == "hold":
        time.sleep(60)
    if options["prompt"] == "bad-protocol":
        print("not JSON", flush=True)
        continue
    data = base64.b64encode(b"\x89PNG\r\n\x1a\n" + json.dumps(options).encode()).decode()
    print(json.dumps({"b64_json": data, '_gpu_peak': {'allocated_bytes': 1048576, 'reserved_bytes': 2097152}}), flush=True)
