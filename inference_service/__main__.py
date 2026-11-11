import argparse
import json
import os
import signal
from contextlib import nullcontext

from .config import ROOT, load, resolve
from .gpu_budget import radiance_command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--check", action="store_true", help="validate and print resolved launch; never start")
    args = parser.parse_args()
    config = load(args.config)
    port = args.port or 5800
    if not 1024 <= port <= 65535:
        parser.error("port must be between 1024 and 65535")
    if config["kind"] == "radiance":
        command = radiance_command(resolve(config["command"], port=port), config)
    elif config["kind"] == "radiance-image":
        command = resolve(config["command"], port=port, config_path=config["config_path"])
    elif config["kind"] == "pytorch":
        command = resolve(config["worker"]["command"], port=port, config_path=config["config_path"])
    else:
        command = resolve(config["engine"]["command"], port=port, engine_port=config["engine"]["port"])
    if args.check:
        print(json.dumps({"id": config["id"], "kind": config["kind"], "enabled": config.get("enabled", True), "command": command}, indent=2))
        return
    if not config.get("enabled", True):
        parser.error("service is disabled: " + config.get("disabled_reason", "disabled in profile"))
    policy = config.get("dynamic_gpu_policy")
    if policy:
        from .dynamic_budget import Budget, run_text, run_native_image
        def interrupted(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, interrupted)
        budget = Budget(policy)
        lease_context = budget.lease(config, port)
    else:
        lease_context = nullcontext(None)
    with lease_context as lease:
        if lease is not None:
            config['_dynamic_gpu_lease'] = lease
        if config["kind"] in ("radiance", "radiance-image"):
            env = os.environ.copy()
            env.update({key: value.format(root=str(ROOT)) for key, value in config.get("environment", {}).items()})
            os.chdir(ROOT)
            if policy:
                if config["kind"] == "radiance-image":
                    raise SystemExit(run_native_image(command, env, budget))
                if lease['initial_images_mib']:
                    index = command.index('--gpu-headroom-mib') + 1
                    command[index] = str(budget.startup_headroom(lease, int(command[index])))
                raise SystemExit(run_text(config, command, env, port, budget, lease))
            os.execvpe(command[0], command, env)
        else:
            from aiohttp import web
            if config["kind"] == "pytorch":
                from .pytorch import create_app
            else:
                from .comfy import create_app
            web.run_app(create_app(config), host="127.0.0.1", port=port,
                        handler_cancellation=True, shutdown_timeout=config["queue"]["cancel_timeout"] + 5)



if __name__ == "__main__":
    main()
