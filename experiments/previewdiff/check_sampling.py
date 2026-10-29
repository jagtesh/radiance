"""CPU numerical check of installed Euler/schedule/flow continuation mechanics.

The denoiser is synthetic. This checks the adapter against the real installed
sampler, not fidelity or quality of the large image-generation checkpoints.
Run with the existing PyTorch interpreter; no checkpoint or GPU is loaded.
"""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    sys.path.insert(0, '/code/ComfyUI')
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv = ['previewdiff-sampler-check', '--cpu']
    import torch
    import comfy.sample
    import comfy.samplers
    import comfy.model_sampling
    from .sampling import EulerBackend

    class Flow(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    flow = Flow()
    latent_format = SimpleNamespace(latent_channels=1, latent_dimensions=2,
                                   fix_empty_latent=lambda value: value)
    inner = SimpleNamespace(model_sampling=flow,
        process_latent_in=lambda value: (value - .1) / 1.2,
        process_latent_out=lambda value: value * 1.2 + .1)
    model = SimpleNamespace(load_device=torch.device('cpu'), model_options={}, model=inner,
        get_model_object=lambda name: flow if name == 'model_sampling' else latent_format)

    class Wrapper:
        inner_model = inner
        model_patcher = model
        cfg = 1

        def __call__(self, value, sigma, **kwargs):
            return value * .12 + sigma.reshape((-1, 1, 1, 1)) * .04 + .2

    def sample(model, noise, positive, negative, cfg, device, sampler, sigmas,
               model_options=None, latent_image=None, denoise_mask=None, callback=None,
               disable_pbar=False, seed=None):
        if torch.count_nonzero(latent_image) > 0:
            latent_image = inner.process_latent_in(latent_image)
        result = sampler.sample(Wrapper(), sigmas, {'model_options': {}, 'seed': seed},
            callback, noise, latent_image, disable_pbar=True)
        return inner.process_latent_out(result)

    backend = EulerBackend.__new__(EulerBackend)
    backend.engine = SimpleNamespace(model=model, inference_mode=nullcontext,
        empty_latent=lambda w, h: {'samples': torch.zeros(1, 1, 2, 2)})
    backend.request = SimpleNamespace(width=16, height=16)
    backend.conditioning = lambda prompt: ([], [])
    checks = []
    with patch.object(comfy.samplers, 'sample', sample):
        for steps, checkpoint in ((8, 1), (8, 4), (25, 12), (25, 24)):
            initial = backend.engine.empty_latent(16, 16)
            whole = backend.segment(initial, 'scene', 42, steps, 0, steps, add_noise=True)
            noisy, clean = backend.prefix('scene', 42, steps, checkpoint)
            resumed = backend.resume(noisy, 'scene', 42, steps, checkpoint)
            error = float((whole['samples'] - resumed['samples']).abs().max())
            assert error < 1e-6, (steps, checkpoint, error)
            assert not torch.equal(noisy['samples'], clean['samples'])
            branch = backend.renoise(clean, 'scene corrected', 43, steps, checkpoint - 1)
            assert torch.isfinite(branch['samples']).all()
            checks.append({'steps': steps, 'checkpoint': checkpoint,
                           'whole_vs_split_max_abs': error, 'branch_finite': True})
    result = {'scope': 'Synthetic CPU denoiser with installed Euler, flow scaling and schedule',
              'checks': checks, 'passed': True}
    path = Path('build/previewdiff/sampler-cpu-check.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
