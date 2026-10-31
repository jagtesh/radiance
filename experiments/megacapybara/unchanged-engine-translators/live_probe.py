#!/usr/bin/env python3
"""Bounded real-weight unchanged-engine inference attempt through ZLUDA."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from probe import ENGINE, EXPECTED, ROOT, sha

FIXTURES = ROOT / "experiments/megacapybara/results/20261030-production/live-retry"
MODEL_SHA = "5bec1521fd7f1c99a5150ae37dca06122fbf5745f1b7baa167cf20cfd7c41118"
DRAFT_SHA = "e6cb73f63d7c85d8a3f8e15ff222b3d99b375c3437c2d61f031115fb04013854"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def memory(pid=None):
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            info[key + "_bytes"] = int(value.split()[0]) * 1024
    if pid:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, value = line.split(":", 1)
                    info[key + "_bytes"] = int(value.split()[0]) * 1024
        except FileNotFoundError:
            pass
    return info


def terminate(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--drafter", type=Path)
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--speculation", choices=["off", "dflash2"], default="off")
    ap.add_argument("--draft-tree",type=int,default=7,help="Native draft-tree budget;0 selects the smallest linear DFlash path")
    ap.add_argument("--draft-len",type=int,help="Explicit native speculative draft length")
    ap.add_argument("--activations", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--kv-mode", default="6/6", choices=["6/6", "16/16"])
    ap.add_argument("--port", type=int, default=18948)
    ap.add_argument("--startup-timeout", type=float, default=120)
    ap.add_argument("--request-timeout", type=float, default=120)
    ap.add_argument("--minimum-available-gib", type=float, default=4)
    ap.add_argument("--trace", action="store_true", help="Use official ZLUDA API tracer over the real translator")
    ap.add_argument("--no-graphs", action="store_true", help="Native MEGACAPYBARA_NO_GRAPHS=1 diagnostic")
    ap.add_argument("--short-only", action="store_true", help="Only the <=16-token instruction-following check")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--short-task",action="store_true",help="Require a completed arithmetic/JSON API response after HELLO")
    ap.add_argument("--long-max-tokens",type=int,choices=(32,64,128),help="Explicit output cap for unchanged held-out prompt smoke checks; not the original full benchmark")
    ap.add_argument("--progress-watchdog",action="store_true",help="Read real native shim counters and stop after120s stagnation")
    ap.add_argument("--native-env", action="append", default=[], metavar="NAME=VALUE",
                    help="Explicit native MEGACAPYBARA_ diagnostic switch, recorded in receipt")
    ap.add_argument("--ptx-override-dir", type=Path,
                    help="Explicit hash-selected transformed PTX directory for library_override_audit")
    ap.add_argument("--tensor-audit", action="store_true",
                    help="Enable the separately compiled tensor audit only after the API is ready")
    ap.add_argument("--tensor-warmup-prompt", type=int,
                    help="Instead activate on the native warmup log for this prompt length")
    ap.add_argument("--stop-on-tensor-capture", action="store_true",
                    help="End the diagnostic after its first complete tensor capture")
    ap.add_argument('--stop-on-contract-error',action='store_true',help='Stop immediately after an adapter rejects the actual native ABI contract')
    ap.add_argument('--stop-on-kernel-error',action='store_true',help='Stop after an actual failed kernel lookup or launch, retaining the real diagnostic')
    args = ap.parse_args()
    if not 1024 <= args.context <= 1048576:
        ap.error("Native max_context must be1024..1048576")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "actual_inference": False, "actual_inference_attempted": False,
              "generation_response_received": False, "throughput_valid": False,
              "model_tensors_loaded": None,
              "engine_binary_modified": False, "identity_interposition": True,
              "synthetic_model_input": False, "cases": {}, "mode": args.speculation,
              "comparison_limit": "Same request fixtures, different checkpoint/quantization/runtime; no parity or isolated runtime-speed claim."}
    assert sha(ENGINE) == EXPECTED
    assert args.model.stat().st_size == 16594763776
    report["model"] = {"path": str(args.model.resolve()), "bytes": args.model.stat().st_size,
                       "sha256": sha(args.model)}
    assert report["model"]["sha256"] == MODEL_SHA, "Genuine complete decoder SHA mismatch"
    if args.speculation == "dflash2":
        assert args.drafter
        report["drafter"] = {"path": str(args.drafter.resolve()), "bytes": args.drafter.stat().st_size,
                             "sha256": sha(args.drafter)}
        assert report["drafter"]["sha256"] == DRAFT_SHA
    runroot = Path("/tmp/mc-unchanged-translators/runroots") / out.name
    runroot.mkdir(parents=True, exist_ok=False)
    executable = runroot / "megacapybara"
    shutil.copy2(ENGINE, executable)
    shutil.copy2(ENGINE.parent / "settings.json", runroot / "settings.json")
    assert sha(executable) == EXPECTED
    command = [str(executable), "--model", str(args.model.resolve()), "--no-vision",
               "--max-context", str(args.context), "--max-concurrency", "1", "--ram-tier-gb", "0",
               "--disk-tier-gb", "0", "--vram-check-minutes", "0", "--vram-reserve-gb", "2",
               "--host", "127.0.0.1", "--port", str(args.port), "--no-tui", "--log-level", "debug",
               "--activations", args.activations, "--kv-mode", args.kv_mode, "--no-prompt-reuse"]
    if args.speculation == "off":
        command += ["--no-speculation"]
    else:
        command += ["--drafter", str(args.drafter.resolve()), "--speculator", "dflash2",
                    "--draft-tree", str(args.draft_tree), "--draft-tree-sampled" if args.draft_tree else "--no-draft-tree-sampled"]
        if args.draft_len is not None:command += ["--draft-len",str(args.draft_len)]
    env = os.environ.copy()
    env.update(LD_LIBRARY_PATH=f"{args.runtime.resolve()}:/opt/rocm/core-10.0/lib",
               LD_AUDIT=str(args.audit.resolve()), XDG_CACHE_HOME=str(runroot / "compiler-cache"),
               ZLUDA_LOG_ENABLE="true", ZLUDA_LOG_DIR=str(runroot / "zluda-log"), HETGPU_STRICT="1")
    env["MC_REAL_CUDA_LIB"] = str(args.runtime.resolve() / "libcuda.so.1")
    if args.no_graphs:
        env["MEGACAPYBARA_NO_GRAPHS"] = "1"
    if args.trace:
        env["LD_LIBRARY_PATH"] = f"{args.runtime.resolve()}/trace:" + env["LD_LIBRARY_PATH"]
        env["ZLUDA_CUDA_LIB"] = str(args.runtime.resolve() / "libcuda.so.1")
    for setting in args.native_env:
        key, value = setting.split("=", 1)
        if not key.startswith("MEGACAPYBARA_"):
            raise ValueError("Native diagnostic overrides must use MEGACAPYBARA_ prefix")
        env[key] = value
    if args.ptx_override_dir:
        env["MC_PTX_OVERRIDE_DIR"] = str(args.ptx_override_dir.resolve())
    if args.tensor_audit:
        (out / "tensor").mkdir()
        env["MC_TENSOR_SENTINEL"] = str(runroot / "tensor-audit-enabled")
        env["MC_TENSOR_OUTPUT_DIR"] = str(out / "tensor")
    report.update(command=command, engine_sha256=EXPECTED, runtime=str(args.runtime.resolve()),
                  runtime_sha256=sha(args.runtime / "libnvcuda.so"),
                  audit_sha256=sha(args.audit), startup_timeout=args.startup_timeout,
                  request_timeout=args.request_timeout,
                  environment_overrides={k: env[k] for k in
                  ["LD_LIBRARY_PATH", "LD_AUDIT", "XDG_CACHE_HOME", "ZLUDA_LOG_ENABLE", "ZLUDA_LOG_DIR", "HETGPU_STRICT",
                   "MEGACAPYBARA_NO_GRAPHS", "ZLUDA_CUDA_LIB", "MC_REAL_CUDA_LIB", "MC_PTX_OVERRIDE_DIR",
                   "MC_TENSOR_SENTINEL", "MC_TENSOR_OUTPUT_DIR", "MC_FUSED_SEQUENCE", "MC_ATTN_COMPACT_LDS", "MC_COPY2D_ONE_ROW", "MC_COPY2D_ROWS"] if k in env})
    report["environment_overrides"].update({k: v for k, v in env.items() if k.startswith("MEGACAPYBARA_")})
    if args.ptx_override_dir:
        report["transformed_ptx_overrides"] = [{"path": str(p.resolve()), "sha256": sha(p),
                "original_fatbin_sha256": p.stem} for p in sorted(args.ptx_override_dir.glob("*.ptx"))]
    for name in ("code-greedy", "thinking-sampled"):
        case = out / name
        case.mkdir()
        shutil.copy2(FIXTURES / name / "request.json", case / "source-request.json")
        shutil.copy2(FIXTURES / name / "result.json", case / "historical-radiance-result.json")
    write(out / "receipt.json", report)
    child = None
    progress_child = None
    done = threading.Event()
    watchdog_error = []
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(route, body=None, timeout=1):
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}" + route,
                  data=json.dumps(body).encode() if body is not None else None,
                  headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as response:
            return json.loads(response.read().decode())

    def watch():
        with (out / "memory.jsonl").open("w") as sink:
            start = time.monotonic()
            error_offset=0
            error_tail=b''
            deadline = args.startup_timeout + (4 if args.short_task else 3) * args.request_timeout + 30
            while not done.is_set():
                sample = {"elapsed_s": time.monotonic() - start, **memory(child.pid)}
                sink.write(json.dumps(sample) + "\n")
                sink.flush()
                if args.tensor_audit and args.tensor_warmup_prompt and not Path(env["MC_TENSOR_SENTINEL"]).exists():
                    native_log=(out / "stdout.log").read_text(errors="replace")
                    needle=f"0 of {args.tensor_warmup_prompt} prompt tokens reused"
                    if needle in native_log:
                        Path(env["MC_TENSOR_SENTINEL"]).touch()
                        write(out / "tensor-activation.json", {"scope": "native warmup", "prompt_tokens": args.tensor_warmup_prompt,
                              "elapsed_seconds": sample["elapsed_s"], "poll_interval_seconds": .5})
                if (args.stop_on_contract_error or args.stop_on_kernel_error) and (out/'stderr.log').exists():
                    with (out/'stderr.log').open('rb') as errors:
                        errors.seek(error_offset)
                        chunk=error_tail+errors.read()
                        error_offset=errors.tell()
                        error_tail=chunk[-512:]
                    if args.stop_on_contract_error and b'[MC_FUSED_SEQUENCE] rejected=' in chunk:
                        watchdog_error.append('Native adapter contract rejected; stop diagnostic immediately')
                    if args.stop_on_kernel_error and (b'[MC_LAUNCH_ERROR]' in chunk or re.search(rb'\[MC_KERNEL_LOOKUP\] rc=(?!0\b)\d+',chunk)):
                        watchdog_error.append('Real kernel lookup or launch error; stop diagnostic immediately')
                if args.stop_on_tensor_capture and list((out / "tensor").glob("*-capture-complete")):
                    watchdog_error.append("Diagnostic complete: first non-finite tensor captured during native warmup")
                if sample["MemAvailable_bytes"] < args.minimum_available_gib * 1024**3:
                    watchdog_error.append("Host available memory below safety floor")
                if sample["elapsed_s"] > deadline:
                    watchdog_error.append("Whole experiment deadline exceeded")
                if watchdog_error:
                    terminate(child)
                    return
                done.wait(0.5)

    with open("/tmp/radiance-gpu-experiments.lock", "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        service = subprocess.run(["systemctl", "show", "llama-swap.service", "--property=ActiveState,MainPID", "--no-pager"],
                                 capture_output=True, text=True, check=True, timeout=10)
        write(out / "service-before.json", {"stdout": service.stdout})
        assert "MainPID=0" in service.stdout, "Resident service must already be stopped"
        write(out / "memory-before.json", memory())
        assert memory()["MemAvailable_bytes"] >= (args.minimum_available_gib + 2) * 1024**3
        try:
            stdout = (out / "stdout.log").open("wb")
            stderr = (out / "stderr.log").open("wb")
            started = time.monotonic()
            child = subprocess.Popen(command, cwd=runroot, env=env, stdout=stdout, stderr=stderr,
                                     start_new_session=True)
            stdout.close()
            stderr.close()
            report['native_pid']=child.pid
            if args.progress_watchdog:
                progress_dir=out/'progress';progress_dir.mkdir()
                monitor=Path(__file__).with_name('watch_native_progress.py')
                with (progress_dir/'controller.log').open('wb') as progress_log:
                    progress_child=subprocess.Popen([sys.executable,str(monitor),'--pid',str(child.pid),'--executable',str(executable),'--out',str(progress_dir),'--seconds',str(int(args.startup_timeout+(4 if args.short_task else 3)*args.request_timeout+30))],stdout=progress_log,stderr=subprocess.STDOUT,start_new_session=True)
            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if child.poll() is not None:
                    raise RuntimeError(f"Engine exited before ready: {child.returncode}")
                if watchdog_error:
                    raise RuntimeError(watchdog_error[-1])
                if time.monotonic() >= deadline:
                    raise TimeoutError("Engine startup deadline")
                try:
                    models = request("/v1/models")
                    break
                except (OSError, urllib.error.HTTPError, ValueError):
                    done.wait(0.25)
            write(out / "models.json", models)
            def snapshot_stats(label):
                # Read the native endpoint without assuming its counter schema.
                # An unavailable diagnostics endpoint is evidence, not an inference error.
                try:
                    value = {"available": True, "response": request("/stats")}
                except (OSError, urllib.error.HTTPError, ValueError) as error:
                    value = {"available": False, "error": f"{type(error).__name__}: {error}"}
                write(out / f"stats-{label}.json", value)
            snapshot_stats("before-requests")
            report["startup_seconds"] = time.monotonic() - started
            if args.tensor_audit:
                Path(env["MC_TENSOR_SENTINEL"]).touch()
            model_id = models["data"][0]["id"]
            warm = {"model": model_id, "messages": [{"role": "user", "content": "Reply with exactly HELLO and no other text."}],
                    "max_tokens": 16, "temperature": 0, "seed": 42, "stream": False,
                    "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
            write(out / "warm-request.json", warm)
            report["actual_inference_attempted"] = True
            response = request("/v1/chat/completions", warm, args.request_timeout)
            write(out / "warm-response.json", response)
            report["generation_response_received"] = bool(response.get("choices"))
            content = response["choices"][0]["message"].get("content", "") or ""
            report["basic_instruction_following_passed"] = content.strip().rstrip("!.").upper() == "HELLO"
            if not report["basic_instruction_following_passed"]:
                raise RuntimeError("Correctness failure: real-weight engine failed exact HELLO instruction; skip long fixtures and reject throughput")
            report["actual_inference"] = True
            snapshot_stats("after-hello")
            if args.short_task:
                task=dict(model=model_id,messages=[dict(role='user',content='Compute 17 + 25. Return a JSON object with one key named answer and the integer result. Return only JSON.')],max_tokens=32,temperature=0,seed=42,stream=False,reasoning_effort='none',chat_template_kwargs=dict(enable_thinking=False))
                write(out/'short-task-request.json',task)
                before=time.monotonic();result=request('/v1/chat/completions',task,args.request_timeout)
                write(out/'short-task-response.json',result)
                text=result['choices'][0]['message'].get('content','') or ''
                try:parsed=json.loads(text)
                except (ValueError,TypeError):parsed=None
                passed=parsed=={'answer':42} and result['choices'][0].get('finish_reason')=='stop'
                report['short_completed_task']=dict(passed=passed,elapsed_client_seconds=time.monotonic()-before,expected={'answer':42},parsed=parsed,finish_reason=result['choices'][0].get('finish_reason'),throughput_valid=False)
                if not passed:raise RuntimeError('Completed arithmetic/JSON task failed; preserve response and reject quality claim')
                snapshot_stats("after-short-task")
            for name in (() if args.short_only else ("code-greedy", "thinking-sampled")):
                case = out / name
                body = json.loads((case / "source-request.json").read_text())
                source_sha = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                body["model"] = model_id
                original_max_tokens=body.get('max_tokens')
                if args.long_max_tokens:body['max_tokens']=args.long_max_tokens
                write(case / "request.json", body)
                before = time.monotonic()
                response = request("/v1/chat/completions", body, args.request_timeout)
                elapsed = time.monotonic() - before
                write(case / "response.json", response)
                usage = response.get("usage", {})
                count = usage.get("completion_tokens")
                old = json.loads((FIXTURES / name / "response.json").read_text())
                result = {"source_request_sha256": source_sha, "elapsed_client_s": elapsed,
                          "usage": usage, "timings": response.get("timings"),
                          "completion_tokens_per_client_second": count / elapsed if count else None,
                          "finish_reason": response["choices"][0].get("finish_reason"),
                          "message_equals_historical_radiance": response["choices"][0]["message"] == old["choices"][0]["message"],
                          "source_max_tokens":original_max_tokens,"requested_max_tokens":body.get('max_tokens'),
                          "output_cap_changed":bool(args.long_max_tokens),"same_prompt_and_sampling_parameters":True,
                          "throughput_valid":False,"scope":"Long original benchmark prompt with explicitly capped output; no completed-task quality or original full-benchmark claim" if args.long_max_tokens else "Original fixture settings"}
                write(case / "result.json", result)
                if result['finish_reason'] not in ('stop','length') or not count:
                    raise RuntimeError('Long-prompt smoke test returned error or no generated tokens')
                report["cases"][name] = result
                snapshot_stats("after-" + name)
                write(out / "receipt.json", report)
                print(json.dumps({"case": name, **result}), flush=True)
            report["passed"] = True
        except Exception as error:
            report["error"] = f"{type(error).__name__}: {error}"
        finally:
            done.set()
            if child is not None:
                terminate(child)
                watcher.join(timeout=3)
                if progress_child is not None:terminate(progress_child)
                report["returncode"] = child.returncode
                report["elapsed_total_seconds"] = time.monotonic() - started
                logs = "\n".join((out / name).read_text(errors="replace")
                                 for name in ("stdout.log", "stderr.log"))
                report["native_weight_load_completion_logged"] = "weights loaded in " in logs
                if report["native_weight_load_completion_logged"]:
                    report["model_tensors_loaded"] = True
            if watchdog_error:
                report["watchdog_errors"] = watchdog_error
            report["engine_sha256_after"] = sha(ENGINE)
            report["isolated_engine_sha256_after"] = sha(executable)
            assert report["engine_sha256_after"] == report["isolated_engine_sha256_after"] == EXPECTED
            write(out / "memory-after.json", memory())
            write(out / "receipt.json", report)
    print(json.dumps({k: report.get(k) for k in ["passed", "actual_inference", "error", "elapsed_total_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
