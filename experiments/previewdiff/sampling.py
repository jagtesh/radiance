"""Experimental Euler-only adapter over the installed diffusion library.

Use the complete schedule for every segment. The sampler converts its partial
output out of model space; continuation converts it back using the next sigma.
For flow models the inverse noise scaling is essential even with zero noise.
The denoised x0 estimate is decoded for review; the noisy state is for resuming.
"""
import base64
import importlib


class EulerBackend:
    def __init__(self, config, request):
        if config['workflow'] not in (
                'inference_service.workflows.kreation',
                'inference_service.workflows.qwen_image'):
            raise ValueError('Research adapter supports only Kreation and Qwen Image')
        module = importlib.import_module(config['workflow'])
        self.workflow = module.Workflow(config['worker'])
        self.engine = self.workflow.engine
        self.request = request
        self.conditionings = {}
        self.identity = {'workflow': config['workflow'], 'sampler': 'euler',
            'scheduler': 'simple', 'cfg': 1, 'width': request.width, 'height': request.height}

    def conditioning(self, prompt):
        if prompt not in self.conditionings:
            if self.identity['workflow'].endswith('.kreation'):
                positive = self.engine.encode(prompt, port=8201)
                negative = self.engine.zero_conditioning(positive)
            else:
                positive, negative, _ = self.engine.encode(prompt, resolution=1024)
            self.conditionings[prompt] = (positive, negative)
        return self.conditionings[prompt]

    def segment(self, latent, prompt, seed, steps, start, end, *, add_noise, capture=False):
        import comfy.sample
        import torch
        engine = self.engine
        positive, negative = self.conditioning(prompt)
        with engine.inference_mode():
            samples = comfy.sample.fix_empty_latent_channels(engine.model, latent['samples'])
            noise = (comfy.sample.prepare_noise(samples, seed) if add_noise
                     else comfy.sample.prepare_empty_noise(samples))
            last = {}

            def callback(step, x0, x, total):
                # Only the last prediction of this segment is needed. CPU
                # storage frees VRAM before decoding and remote evaluation.
                if step == total - 1:
                    last['x0'] = x0.detach().to('cpu').clone()

            result = comfy.sample.sample(engine.model, noise, steps, 1.0, 'euler', 'simple',
                positive, negative, samples, denoise=1.0, disable_noise=not add_noise,
                start_step=start, last_step=end, force_full_denoise=end == steps,
                callback=callback if capture else None, seed=seed)
            output = {**latent, 'samples': result}
            if not capture:
                return output
            if 'x0' not in last:
                raise RuntimeError('Sampler did not provide a denoised checkpoint')
            clean = engine.model.model.process_latent_out(last['x0'].to(torch.float32))
            return output, {**latent, 'samples': clean}

    def prefix(self, prompt, seed, steps, checkpoint):
        latent = self.engine.empty_latent(self.request.width, self.request.height)
        return self.segment(latent, prompt, seed, steps, 0, checkpoint,
                            add_noise=True, capture=True)

    def resume(self, state, prompt, seed, steps, checkpoint):
        return self.segment(state, prompt, seed, steps, checkpoint, steps, add_noise=False)

    def renoise(self, denoised, prompt, seed, steps, rewind):
        return self.segment(denoised, prompt, seed, steps, rewind, steps, add_noise=True)

    def decode(self, latent):
        from inference_service.torch_runtime import png_base64
        with self.engine.inference_mode():
            pixels = self.engine.decode_tiled(latent, tile_size=512, overlap=64)
            return base64.b64decode(png_base64(pixels[0]))
