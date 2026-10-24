"""LTX 2.5 audio/video inference primitives and conventional ROCm weight loading."""
import base64
import io

from .diffusion import Diffusion


class LTX2_5(Diffusion):
    def __init__(self, worker, *, transformer, video_vae, audio_vae, upscaler, text_encoder):
        super().__init__(worker)
        stable = self.extension("radiance_ltx_stable", "ltx25_stable_loader.py")
        self.stable = stable
        self.transformer = transformer
        self.model = None
        self.vae, = stable.LTX25StableVAELoader().load_vae(video_vae)
        self.audio_vae, = self.nodes.VAELoader().load_vae(audio_vae)
        self.upscaler, = stable.LTX25StableUpscaleLoader().load(upscaler)
        self.text_encoder = text_encoder
        self.clip = None

    def encode_local(self, prompt):
        if self.clip is None:
            self.release_diffusion()
            self.load_clip(self.text_encoder, family="ltxv")
        return super().encode_local(prompt)

    def release_diffusion(self):
        import gc
        import comfy.model_management
        if self.model is not None:
            comfy.model_management.unload_all_models()
            self.model = None
            gc.collect()
            comfy.model_management.soft_empty_cache(force=True)

    def prepare_sampling(self):
        if self.model is None:
            self.model, = self.stable.LTX25StableTransformerLoader().load(self.transformer, "default")

    def release_text_encoders(self):
        # The 15 GiB Gemma encoder and 21 GiB diffusion checkpoint cannot both
        # keep CPU/offload copies on this 40 GiB host while sampling. Conditioning
        # tensors are independent of CLIP: release it before loading diffusion.
        import gc
        import comfy.model_management
        comfy.model_management.unload_all_models()
        self.clip = None
        if hasattr(self, "prompt_clip"):
            del self.prompt_clip
        gc.collect()
        comfy.model_management.soft_empty_cache(force=True)

    def condition(self, positive, negative, *, fps):
        from comfy_extras.nodes_lt import LTXVConditioning
        return LTXVConditioning.execute(positive, negative, fps).result

    def expand_prompt(self, prompt, *, seed, image=None):
        from ..text_generation import expand_prompt
        if not hasattr(self, "prompt_clip"):
            self.release_diffusion()
            self.prompt_clip = self.nodes.CLIPLoader().load_clip(
                "gemma4_e2b_it_int8_convrot.safetensors", "ltxv", "default")[0]
        try:
            return expand_prompt(self.prompt_clip, prompt, seed=seed, max_length=600,
                                  repetition_penalty=1.15, image=image, ltx=True)
        finally:
            # The prompt generator must be gone BEFORE the 15 GiB main encoder
            # loads, not merely before diffusion. Only its string result survives.
            self.release_text_encoders()

    def empty_video(self, width, height, *, frames):
        from comfy_extras.nodes_lt import EmptyLTXVLatentVideo
        return EmptyLTXVLatentVideo.execute(width, height, frames, 1)[0]

    def empty_audio(self, *, frames, fps):
        from comfy_extras.nodes_lt_audio import LTXVEmptyLatentAudio
        return LTXVEmptyLatentAudio.execute(frames, fps, 1, self.audio_vae)[0]

    def concat_av(self, video, audio):
        from comfy_extras.nodes_lt import LTXVConcatAVLatent
        return LTXVConcatAVLatent.execute(video, audio)[0]

    def separate_av(self, latent):
        from comfy_extras.nodes_lt import LTXVSeparateAVLatent
        return LTXVSeparateAVLatent.execute(latent).result

    def sample_av(self, latent, positive, negative, *, seed, sigmas, video_cfg, audio_cfg):
        import torch
        from comfy_extras.nodes_lt import LTXVDualCFGGuider
        from comfy_extras.nodes_custom_sampler import RandomNoise, KSamplerSelect, SamplerCustomAdvanced
        noise = RandomNoise.execute(seed)[0]
        guider = LTXVDualCFGGuider.execute(self.model, positive, negative, video_cfg, audio_cfg)[0]
        sampler = KSamplerSelect.execute("euler_ancestral")[0]
        return SamplerCustomAdvanced.execute(noise, guider, sampler, torch.tensor(sigmas), latent)[0]

    def upscale(self, video):
        from comfy_extras.nodes_lt_upsampler import LTXVLatentUpsampler
        return LTXVLatentUpsampler.execute(video, self.upscaler, self.vae)[0]

    def decode_audio(self, latent):
        from comfy_extras.nodes_lt_audio import LTXVAudioVAEDecode
        return LTXVAudioVAEDecode.execute(latent, self.audio_vae)[0]

    def prepare_image(self, image, *, longer_size, compression):
        import comfy.utils
        from comfy_extras.nodes_lt import LTXVPreprocess
        h, w = image.shape[1:3]
        scale = longer_size / max(w, h)
        image = comfy.utils.common_upscale(image.movedim(-1, 1), round(w * scale),
            round(h * scale), "lanczos", "disabled").movedim(1, -1)
        return LTXVPreprocess.execute(image, compression)[0]

    def guide_image(self, latent, image, *, strength):
        from comfy_extras.nodes_lt import LTXVImgToVideoInplace
        return LTXVImgToVideoInplace.execute(self.vae, image, latent, strength, bypass=False)[0]

    def encode_video(self, images, audio, *, fps):
        from comfy_extras.nodes_video import CreateVideo
        from comfy_api.latest import Types
        video = CreateVideo.execute(images, fps, audio, bit_depth=8, color_space="sRGB", codec="none")[0]
        output = io.BytesIO()
        video.save_to(output, format=Types.VideoContainer("mp4"), codec=Types.VideoCodec("auto"))
        return {"b64_json": base64.b64encode(output.getvalue()).decode("ascii"),
                "media_type": "video/mp4", "frames": images.shape[0],
                "width": images.shape[2], "height": images.shape[1], "fps": fps}
