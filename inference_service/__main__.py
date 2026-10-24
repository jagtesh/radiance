import argparse
import json
import os

from .config import ROOT, load, resolve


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
        command = resolve(config["command"], port=port)
    elif config["kind"] == "pytorch":
        command = resolve(config["worker"]["command"], port=port, config_path=config["config_path"])
    else:
        command = resolve(config["engine"]["command"], port=port, engine_port=config["engine"]["port"])
    if args.check:
        print(json.dumps({"id": config["id"], "kind": config["kind"], "enabled": config.get("enabled", True), "command": command}, indent=2))
        return
    if not config.get("enabled", True):
        parser.error("service is disabled: " + config.get("disabled_reason", "disabled in profile"))
    if config["kind"] == "radiance":
        env = os.environ.copy()
        env.update({key: value.format(root=str(ROOT)) for key, value in config.get("environment", {}).items()})
        os.chdir(ROOT)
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
