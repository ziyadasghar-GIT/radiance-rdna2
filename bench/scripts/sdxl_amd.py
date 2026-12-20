#!/usr/bin/env python3
"""Local SDXL on the RX 6700 XT (12 GB, ROCm). Plain fp16, whole pipeline resident on GPU.
Run with the ROCm venv and HSA_OVERRIDE_GFX_VERSION=10.3.0 (gfx1031 is not on ROCm's official list).
Usage: gen_amd.py <jobs.json> [steps_override]
jobs: [{"out": "x.jpg", "prompt": "...", "neg": "...", "seed": 1}]"""
import sys, json, time, torch
from diffusers import StableDiffusionXLPipeline, AutoencoderKL, DPMSolverMultistepScheduler
from PIL import Image

NEG = ("people, person, man, woman, child, human figure, silhouette, face, rider, crowd, "
       "text, letters, writing, watermark, signature, border, frame, photo, 3d render, blurry, lowres, deformed")
M = "stabilityai/stable-diffusion-xl-base-1.0"
import gc
from diffusers import UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTextModelWithProjection
F16 = dict(torch_dtype=torch.float16)
def gpu(m):
    """ROCm: a direct GPU copy from mmap-backed safetensors hangs, and disable_mmap doubles host RAM
    (OOM). So copy tensor by tensor: clone into ordinary RAM (small, per tensor), then to VRAM."""
    for mod in m.modules():
        for n, p in list(mod.named_parameters(recurse=False)):
            p.data = p.data.clone().to("cuda")
        for n, b in list(mod.named_buffers(recurse=False)):
            setattr(mod, n, b.clone().to("cuda"))
    gc.collect(); return m
unet = gpu(UNet2DConditionModel.from_pretrained(M, subfolder="unet", variant="fp16", **F16))
vae = gpu(AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", **F16))
te1 = gpu(CLIPTextModel.from_pretrained(M, subfolder="text_encoder", variant="fp16", **F16))
te2 = gpu(CLIPTextModelWithProjection.from_pretrained(M, subfolder="text_encoder_2", variant="fp16", **F16))
pipe = StableDiffusionXLPipeline.from_pretrained(M, unet=unet, vae=vae, text_encoder=te1, text_encoder_2=te2, **F16)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
pipe.vae.enable_tiling()
print("loaded", flush=True)
steps_o = int(sys.argv[2]) if len(sys.argv) > 2 else None
for j in json.load(open(sys.argv[1])):
    t = time.time()
    g = torch.Generator("cpu").manual_seed(j.get("seed", 1))
    im = pipe(prompt=j["prompt"], negative_prompt=j.get("neg", NEG), width=768, height=1344,
              num_inference_steps=steps_o or j.get("steps", 30), guidance_scale=j.get("cfg", 6.5),
              generator=g).images[0]
    mean = sum(im.convert("L").resize((64, 112)).getdata()) / (64 * 112)
    if mean < 2: print("WARNING: image is black (NaN?)", flush=True)
    im.resize((1536, 2752), Image.LANCZOS).save(j["out"], quality=93)
    print(j["out"], round(time.time() - t, 1), "s", "peak VRAM", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True)
