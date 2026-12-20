# Image, voice and alignment speeds on an RX 6700 XT (ROCm 7.1)

Same machine as the [Radiance write-up](../README.md): RX 6700 XT 12 GB (gfx1031), Ryzen 5 3600,
16 GB DDR4-2666, ReBAR off, card also driving the desktop. Run on 20 Dec 2026.

The 6700 XT isn't on ROCm's official support list. Everything here runs with
`HSA_OVERRIDE_GFX_VERSION=10.3.0`, which makes ROCm use its gfx1030 (RX 6800/6900) kernels.

**Software:** PyTorch 2.13.0+rocm7.1 (HIP 7.1.52802), diffusers 0.43.0, transformers 5.23.0
(alignment: 5.26.0), chatterbox-tts 0.1.7 on PyTorch 2.11.0+rocm7.1. Linux 7.0, in-kernel amdgpu.

**Method:** each stage is a fresh process. Per-item times come from the scripts' own timers, after
the models are loaded. "Stage wall time" is the whole process, including Python start-up and model
loading from a SATA SSD. Fixed seeds; 4 prompts per image test. One run of each stage.

## Results

| Task | Settings | Per item (median) | Peak VRAM | Stage wall time |
|-|-|-|-|-|
| Z-Image Turbo, 768×1344 | Q8_0 GGUF transformer, bf16, 9 steps, no CFG | **126 s** (118–129) | 8.2 GiB | 9 m 57 s for 4 |
| Z-Image Turbo, 1088×1920 | same | **294 s** (279–297) | 9.6 GiB | 30 m 53 s for 4 |
| SDXL base 1.0, 768×1344 | fp16, 30 steps | **47 s** (46.7–48.0) | 9.6 GiB | 8 m 25 s for 4 |
| Chatterbox TTS, English voice clone | exaggeration 0.5, cfg 0.3 | 3 clips, 20.3 s of audio | not logged | **67 s** for all 3, incl. load |
| MMS-300m CTC forced alignment | fp32, batch 8; 60-min Urdu lecture, 8,123 words | **54 s** (48 s emissions) | 6.65 GB | 1 m 15 s |

Notes on the numbers:

- **Z-Image Turbo** runs about 13.8 s per step at 768×1344 once warm. 1088×1920 has 2.0× the pixels
  and takes 2.3× as long. The text encoder runs first and is unloaded before the transformer loads
  (prompt encoding 27–34 s for 4 prompts, transformer load 23–27 s), which is how it fits in 12 GB.
  The 1088×1920 run peaked at 12.3 GiB of **system** RAM out of 16 GB, close to the limit.
- **SDXL** is about 2.7× faster per image than Z-Image at the same size, at noticeably lower quality.
- **Chatterbox** times weren't logged per clip; the 67 s includes loading the model. Expect a stream
  of MIOpen "IsEnoughWorkspace" warnings on RDNA2. They're harmless.
- **Alignment** got through an hour of audio in under a minute, about **66× real time**. The same
  lecture took 11 min 19 s on the Ryzen CPU in an earlier test, so the GPU is roughly 12× faster.

## Gotchas

- **Direct GPU copies from memory-mapped weights hang under ROCm** on this card. The Z-Image script
  copies each tensor into RAM first (see `gpu()` in `scripts/zimg_bench.py`).
- Z-Image Turbo uses no CFG, so exclusions ("no people, no text") have to go in the prompt itself.
- The alignment library shells out to `ffmpeg`. Under a minimal PATH (systemd, cron) it fails with
  `ImportError: ffmpeg not found`. That happened once in this run, and the stage was repeated.

## Files

- `run_bench.sh`: runs every stage.
- `scripts/`: `zimg_bench.py`, `sdxl_amd.py`, `tts_amd.py`, `align_gpu.py`.
- `jobs_*.json`: the exact prompts, seeds and sentences.
- `samples/`: the generated images (Z-Image 768×1344 ×4, one 1088×1920, SDXL ×4).

R9700 (RDNA4, 32 GB) results will go next to these, from the same script, once it's installed.
