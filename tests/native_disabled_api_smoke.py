#!/usr/bin/env python3
"""Loopback integration receipt for the native disabled-model API (never starts production)."""
import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(args.binary.resolve()), "--disabled-model-reason", "native adapter pending",
               "--served-model-name", "org/disabled-model", "--host", "127.0.0.1", "--port", str(port),
               "--http-threads", "4", "--max-body-mib", "1", "--api-key", "smoke-key",
               "--model", "/nonexistent/disabled-must-not-open.rad",
               "--image-aux-config", "/nonexistent/disabled-must-not-open.json",
               "--image-min-available-ram-mib", "1048576"]

    def request(method, path, body=None, auth=True):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        headers = {"Content-Type": "application/json", "Origin": "https://example.test"}
        if auth:
            headers["Authorization"] = "Bearer smoke-key"
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        conn.close()
        return result

    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        receipt = {}
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise AssertionError("Native disabled API exited during startup")
                try:
                    status, _, body = request("GET", "/health", auth=False)
                    if status == 200:
                        break
                except OSError:
                    time.sleep(0.025)
            else:
                raise AssertionError("Native disabled API did not listen")
            receipt["health"] = json.loads(body)
            fds = []
            for fd in Path(f"/proc/{process.pid}/fd").iterdir():
                try:
                    fds.append(os.readlink(fd))
                except FileNotFoundError:
                    pass
            assert not any("/dev/dri/" in f or "/dev/kfd" in f for f in fds), fds
            receipt["gpu_device_fds"] = []
            status, _, _ = request("POST", "/v1/images/generations", "{}", auth=False)
            assert status == 401, status
            receipt["unauthenticated_inference"] = status
            paths = ["/v1/images/generations", "/v1/images/edits", "/v1/images/upscale",
                     "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"]
            for path in paths:
                status, headers, body = request("POST", path, "invalid JSON")
                payload = json.loads(body)
                assert status == 503, (path, status, payload)
                assert payload["error"]["code"] == "model_disabled", payload
                assert payload["error"]["type"] == "service_unavailable", payload
                assert payload["error"]["model"] == "org/disabled-model", payload
                assert headers.get("Access-Control-Allow-Origin") == "*", headers
                assert "Retry-After" not in headers, headers
            receipt["inference_paths_503"] = paths
            receipt["example_error"] = payload
            status, _, body = request("GET", "/v1/models")
            assert status == 200 and json.loads(body)["data"][0]["disabled"]
            receipt["models"] = json.loads(body)
            status, _, _ = request("POST", "/v1/images/generations", "x" * ((1 << 20) + 1))
            assert status == 413, status
            receipt["body_limit"] = status
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=10) == 0
            receipt["sigterm_exit_code"] = process.returncode
            receipt["nonexistent_model_and_encoder_config_bypassed"] = True
            receipt["impossible_image_ram_floor_bypassed"] = True
            print(json.dumps(receipt, indent=2))
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.wait()
            log.seek(0)
            print(log.read().decode(errors="replace"))
            raise


if __name__ == "__main__":
    main()
