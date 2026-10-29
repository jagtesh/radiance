"""Review a stored image, or run an opt-in checkpoint/feedback experiment."""
import argparse
import json
from pathlib import Path

from .critic import MacCritic
from .search import assess, run_search, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--critic-config', type=Path, required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--image', type=Path, help='review an existing PNG; no generator loads')
    mode.add_argument('--workflow-profile', type=Path, help='run standalone GPU sampling research')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--checkpoint', type=int, default=4)
    parser.add_argument('--size', default='768x768')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be a new directory')
    if not 0 <= args.seed < 2**53 or not 3 <= args.steps <= 100 or not 1 <= args.checkpoint < args.steps:
        parser.error('use seed 0..2^53-1, 3..100 steps and an interior checkpoint')
    if not args.prompt.strip() or len(args.prompt) > 18000:
        parser.error('prompt must contain 1..18000 characters')
    config = json.loads(args.critic_config.read_text())
    if config.get('kind') == 'radiance':
        from .radiance_critic import RadianceCritic
        critic_class = RadianceCritic
    else:
        critic_class = MacCritic
    with critic_class(config) as critic:
        if args.image:
            image = args.image.read_bytes()
            args.output.mkdir(parents=True)
            result = {'scope': 'Single-image critic probe; detection accuracy not certified',
                'prompt': args.prompt, 'critic': critic.ready,
                **assess(critic, image, args.prompt, 'final')}
            save_json(args.output / 'result.json', result)
        else:
            from inference_service.config import load
            from .sampling import EulerBackend
            import importlib
            profile = load(args.workflow_profile)
            module = importlib.import_module(profile['workflow'])
            request = module.parse_request({'prompt': args.prompt, 'seed': args.seed,
                'steps': args.steps, 'size': args.size}, profile['id'])
            # Match the private worker's containment policy for this standalone
            # tensor owner; the router and existing LLM are unaffected.
            with open('/proc/self/oom_score_adj', 'w') as adjustment:
                adjustment.write(str(profile['worker'].get('oom_score_adj', 500)))
            # bootstrap rewrites sys.argv; argparse is deliberately complete.
            backend = EulerBackend(profile, request)
            result = run_search(backend, critic, prompt=args.prompt, seed=args.seed,
                steps=args.steps, checkpoint=args.checkpoint, output=args.output)
    print(json.dumps({'result': str(args.output / 'result.json'),
        'status': result.get('status', 'reviewed'), 'accepted': result.get('accepted'),
        'assessment': result.get('assessment'), 'error': result.get('error')}))
    if result.get('error'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
