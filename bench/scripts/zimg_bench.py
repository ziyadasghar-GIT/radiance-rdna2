#!/usr/bin/env python3
"""Benchmark copy of gen_zimg.py: size from $W/$H, saves at native size (no upscale).
Z-Image Turbo on the RX 6700 XT (12 GB, ROCm). Two phases so it fits in VRAM:
  1. Qwen3-4B text encoder (bf16, ~7.5 GB) encodes every prompt, then is freed.
  2. Q8_0 GGUF transformer (~6.7 GB) + VAE render with the cached embeddings.
Usage: gen_zimg.py <jobs.json> [steps]    jobs: [{"out": "x.jpg", "prompt": "...", "seed": 1}]
Turbo = no CFG (guidance 0), so put exclusions ("no people, no text") in the prompt itself."""
import sys, json, time, gc, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer
from diffusers import ZImagePipeline, ZImageTransformer2DModel, AutoencoderKL, GGUFQuantizationConfig
from PIL import Image

REPO = "Tongyi-MAI/Z-Image-Turbo"
DT = torch.bfloat16
import os
W, H = int(os.environ.get("W", 768)), int(os.environ.get("H", 1344))

def gpu(m):
    """ROCm: a direct GPU copy from mmap-backed weights (safetensors or GGUF) hangs.
    Clone tensor by tensor into ordinary RAM, then move it to VRAM."""
    for mod in m.modules():
        for n, p in list(mod.named_parameters(recurse=False)):
            p.data = p.data.clone().to("cuda")
        for n, b in list(mod.named_buffers(recurse=False)):
            setattr(mod, n, b.clone().to("cuda"))
    gc.collect(); return m

import torch.nn.functional as F
_sdpa = F.scaled_dot_product_attention
def _chunked_sdpa(*a, **kw):
    """RDNA2 has no flash/mem-efficient SDPA kernel, so PyTorch falls back to the math path, which
    builds the full (heads x 4k x 4k) score matrix and OOMs 12 GB. Split the queries instead."""
    names = ("query", "key", "value")
    qkv = list(a[:3]) + [kw.pop(nm) for nm in names[len(a[:3]):]]
    q, k, v = qkv; a = a[3:]
    n = q.shape[-2]; step = 1024
    if n <= step or kw.get("attn_mask") is not None and kw["attn_mask"].shape[-2] != n:
        return _sdpa(q, k, v, *a, **kw)
    m = kw.pop("attn_mask", None) if not a else None
    outs = []
    for i in range(0, n, step):
        kk = dict(kw)
        if m is not None: kk["attn_mask"] = m[..., i:i + step, :]
        outs.append(_sdpa(q[..., i:i + step, :], k, v, *a, **kk))
    return torch.cat(outs, dim=-2)
F.scaled_dot_product_attention = _chunked_sdpa

jobs = json.load(open(sys.argv[1]))
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 9

# Phase 1: text encoding
t = time.time()
te = gpu(AutoModel.from_pretrained(REPO, subfolder="text_encoder", torch_dtype=DT))
tok = AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
enc = ZImagePipeline(scheduler=None, vae=None, text_encoder=te, tokenizer=tok, transformer=None)
embeds = []
with torch.no_grad():
    for j in jobs:
        pe, _ = enc.encode_prompt(j["prompt"], device="cuda", do_classifier_free_guidance=False)
        embeds.append([e.detach().clone() for e in pe])
del enc, te; gc.collect(); torch.cuda.empty_cache()
print(f"encoded {len(jobs)} prompts in {time.time() - t:.0f}s", flush=True)

# Phase 2: render
t = time.time()
gguf = hf_hub_download("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q8_0.gguf")
tr = ZImageTransformer2DModel.from_single_file(
    gguf, config=REPO, subfolder="transformer", torch_dtype=DT,
    quantization_config=GGUFQuantizationConfig(compute_dtype=DT))
tr = gpu(tr)
pipe = ZImagePipeline.from_pretrained(REPO, transformer=tr, vae=None, text_encoder=None, tokenizer=tok, torch_dtype=DT)
print(f"loaded transformer in {time.time() - t:.0f}s", flush=True)

lats = []
for j, pe in zip(jobs, embeds):
    t = time.time()
    g = torch.Generator("cuda").manual_seed(j.get("seed", 1))
    lats.append(pipe(prompt_embeds=pe, height=H, width=W, num_inference_steps=steps,
                     guidance_scale=0.0, generator=g, output_type="latent").images)
    print("sampled", j["out"].split("/")[-1], round(time.time() - t, 1), "s", flush=True)

# Phase 3: free the transformer, then decode (decoding next to it OOMs 12 GB)
del pipe, tr; gc.collect(); torch.cuda.empty_cache()
vae = gpu(AutoencoderKL.from_pretrained(REPO, subfolder="vae", torch_dtype=DT))
vae.enable_tiling()
from diffusers.image_processor import VaeImageProcessor
proc = VaeImageProcessor(vae_scale_factor=16)
for j, lat in zip(jobs, lats):
    with torch.no_grad():
        x = vae.decode(lat.to(DT) / vae.config.scaling_factor + vae.config.shift_factor).sample
    im = proc.postprocess(x.float(), output_type="pil")[0]
    mean = sum(im.convert("L").resize((64, 112)).getdata()) / (64 * 112)
    if mean < 2: print("WARNING: image is black (NaN?)", flush=True)
    im.save(j["out"], quality=93)
    print(j["out"], "peak VRAM", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True)
