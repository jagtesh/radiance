"""LTX 2.5 image-to-video, with explicit first-frame guidance at both stages."""
from ..models.ltx2_5 import LTX2_5
from ..video_requests import VideoRequest as Request, parse_video_request
from ..torch_runtime import image_tensor

INPUT_KIND = "image"
OUTPUT_KIND = "video"


def parse_request(body, service_id):
    return parse_video_request(body, service_id, width=320, height=640, seconds=10)


class Workflow:
    def __init__(self, worker):
        self.engine = LTX2_5(worker,
            transformer="ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
            video_vae="ltx-2.5-video-vae-conv-bf16.safetensors",
            audio_vae="ltx-2.5-audio-vae-bf16.safetensors",
            upscaler="ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            text_encoder="gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")

    def generate(self, request):
        with self.engine.inference_mode():
            pixels = image_tensor(request.image_b64)
            pixels = self.engine.prepare_image(pixels, longer_size=1536, compression=18)
            prompt = request.prompt
            if request.expand_prompt:
                prompt = self.engine.expand_prompt(prompt, seed=request.seed, image=pixels)
            positive = self.engine.encode_local(prompt)
            negative = self.engine.encode_local("pc game, console game, video game, cartoon, childish, ugly")
            positive, negative = self.engine.condition(positive, negative, fps=request.fps)
            self.engine.release_text_encoders()
            self.engine.prepare_sampling()
            frames = request.seconds * request.fps + 1
            video = self.engine.empty_video(request.width // 2, request.height // 2, frames=frames)
            video = self.engine.guide_image(video, pixels, strength=0.7)
            audio = self.engine.empty_audio(frames=frames, fps=request.fps)
            latent = self.engine.concat_av(video, audio)
            sampled = self.engine.sample_av(latent, positive, negative, seed=request.seed,
                sigmas=[1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0],
                video_cfg=1, audio_cfg=1)
            video, audio = self.engine.separate_av(sampled)
            video = self.engine.upscale(video)
            video = self.engine.guide_image(video, pixels, strength=1)
            latent = self.engine.concat_av(video, audio)
            refined = self.engine.sample_av(latent, positive, negative, seed=request.seed,
                sigmas=[0.85, 0.7250, 0.4219, 0.0], video_cfg=1, audio_cfg=1)
            video, audio = self.engine.separate_av(refined)
            self.engine.release_diffusion()
            images = self.engine.decode_tiled(video, tile_size=512, overlap=64, temporal_overlap=16)
            waveform = self.engine.decode_audio(audio)
            return self.engine.encode_video(images, waveform, fps=request.fps)
