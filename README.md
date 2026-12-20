# Radiance on an RX 6700 XT (RDNA2 / gfx1031): build notes and measurements

[Radiance](https://codeberg.org/StillDeadcode/radiance) ships Docker images for its main targets
(RDNA4, RDNA3, CDNA, Strix Halo), but none for RDNA2. Its `libr2d` kernel library does cover the
gfx103x family (`gfx1030`..`gfx1036`), so this is a record of building it for an
**RX 6700 XT (Navi 22, gfx1031, 12 GB)**, what ran, what didn't, and what it measured, including
driving it from an agent framework over the OpenAI-compatible API.

Short version: it builds cleanly in ~46 minutes, Qwen3.5-9B serves with correct tool calls at
**~30–56 tok/s generation** and **~366 tok/s prefill**, and the two ready-made small `.rad`
models tried do **not** start on RDNA2.

All numbers are from one machine and one run each. Treat them as a data point, not a benchmark.

## Test machine

- GPU: AMD Radeon RX 6700 XT, 12 GB, gfx1031, PCIe 3.0 x16
- **Resizable BAR off** (256 MiB BAR). Radiance warns about this at startup; see "Caveats".
- CPU: Ryzen 5 3600 (6C/12T), 16 GB DDR4-2666
- Board: ASRock A520M-HVS
- Host: Linux kernel 7.0.0-28, amdgpu in-kernel driver, `cwsr_enable=1`, Docker 29.6
- Radiance: commit `fb0b4a3c` ("Radiance 2.10.1", 16 Dec 2026)
- Base image: `rocm/dev-ubuntu-24.04:10.1.0-full`

## The build

[`Dockerfile`](Dockerfile) is a slimmed version of upstream's, run from a Radiance checkout:

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
docker buildx build --load -f /path/to/Dockerfile -t radiance-r2d:2.10.1 .
```

What it changes from upstream's Dockerfile:

- `RAD_GPU_TARGETS=gfx1031` only (use `gfx1030`/`gfx1032` for other RDNA2 cards).
- **No rebuilt libLLVM stage:** `RAD_HIP_VOPD_REPEATABLE=OFF` and ROCm's own clang. That stage only
  matters for RDNA3+ VOPD reproducibility.
- **No ffmpeg** (`RAD_WITH_FFMPEG=OFF`), so no audio/video endpoints. `RAD_BUILD_TESTS=OFF`.
- No separate runtime stage: the build image is the runtime.

Result: 715/715 build steps, **2,756 s (~46 min) with `-j4`** on the 3600, no errors.
The image is **36.2 GB** because it keeps the full ROCm dev base. A two-stage build would shrink it.

Run it (note the numeric group IDs: `--group-add render` failed on this host because the
group doesn't exist inside the image; pass `getent group video/render` GIDs instead):

```sh
docker run -d --name radiance-r2d --device /dev/kfd --device /dev/dri \
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined -p 127.0.0.1:8000:8000 \
  -v $HOME/models/rad:/models:ro -v $PWD:/data \
  radiance-r2d:2.10.1 --config /data/r2d.yaml
```

## What didn't run: ready-made small models

Two prebuilt `.rad` files from the author's Hugging Face page were tried first, because they're
small. **Both refused to start** with "the kernel libraries loaded have no kernel for the device
band(s) above":

- `StillDeadcode/minicpm5-2b-iq8r`: the bf16 `logits_gemm` row needs `n_embd >= 2049` (the model
  has 2048), and its drafter's `w2a8` GEMM has no libr2d kernel.
- `StillDeadcode/ling-3.0-tiny-iq8r`: no RDNA2 kernels for MLA attention (`mla_project`,
  `mla_attn_paged`) or for its group-128 MoE layout.

This is Radiance refusing up front, which is good behaviour; it never fell back to the slow
reference kernels. But on RDNA2 you can't assume a published `.rad` will load. Stick to what
`libr2d/README.md` lists as tested end to end.

## What did run: Qwen3.5-9B converted locally to IQ8R

`libr2d/README.md` says rotated int8 (IQ8R) containers of the Qwen3.5 dense family serve on
gfx1031, so the bf16 `Qwen/Qwen3.5-9B` checkpoint was converted with
[`q35-9b-iq8r-rtn.recipe`](q35-9b-iq8r-rtn.recipe). That's upstream's
`q38-27b-iq8r-rtn.recipe` without the drafter rows: round to nearest, no calibration data.

```sh
docker run --rm -v ~/models/hf/Qwen3.5-9B:/in:ro -v ~/models/rad:/out -v $PWD:/r:ro \
  --entrypoint rad-convert radiance-r2d:2.10.1 /in --recipe /r/q35-9b-iq8r-rtn.recipe \
  --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 \
  --max-seqs 2 -o /out/qwen3.5-9b-iq8r.rad
```

- ~11 minutes on CPU (no GPU passed to the converter), 133 large weights.
- Output: 10.44 GiB of weights, 11.2 GB file. Mean relative error per recipe line ~6.9e-3, worst
  7.2e-3 (`blk.0.ssm_out`).

Served with [`r2d.yaml`](r2d.yaml): 1 sequence, 64K context, int8 KV cache.

- **Load:** 24.9 s. Holds 9.44 GiB of the card: weights 7.72 GiB, KV cache 1.23 GiB
  (65,584 tokens), activations 0.49 GiB. ~2.2 GiB left unclaimed.
- The 1.89 GiB n-gram table stays in pinned host RAM.

## Measurements

| Test | Result |
|-|-|
| Generation, 387 tokens, thinking off | 12.9 s wall, **30.1 tok/s** including time to first token |
| Generation, server-reported per request | **21–56 tok/s** (lower with longer prompts) |
| Prefill, 26,426-token prompt | 72.2 s, **366 tok/s** |
| Tool call (1 function, thinking on) | correct `tool_calls`, **2.0 s**, 0.54 s TTFT |
| Agent task, 8 tools, ~6K-token system prompt | first turn 7.9 s TTFT; follow-up hit 4,096 cached tokens, 3.3 s TTFT |

For comparison on the same card: llama.cpp (Vulkan) ran Qwen3-VL-8B Q8_0 at ~35 tok/s generation.
So on RDNA2, Radiance's generation speed is **about level with llama.cpp**, not the multiples
reported on RDNA4. That fits the hardware: RDNA2 has no matrix cores (no WMMA/MFMA), so libr2d
runs every matmul on VALU dot instructions, and prefill is where that shows most.

## Agent integration

Radiance serves an OpenAI-compatible `/v1/chat/completions` with tools. Pointed at it as a custom
provider (`base_url: http://127.0.0.1:8000/v1`, model `qwen3.5-9b`, no fallback), the
[Hermes Agent](https://hermes-agent.nousresearch.com) framework completed a two-tool task
("check free disk space and count the .rad files, reply in two lines") correctly in **26 s end to
end**: two tool-calling turns plus the answer.

Tool calling relies on Radiance's grammar-constrained sampler. Each tool set compiled to a GBNF
grammar in ~100–140 ms.

## Caveats

- **ReBAR was off.** Radiance warns that kernel arguments then stay in host memory and cross the
  PCIe link on every dispatch. Results with ReBAR on should be at least this good.
- **No sampling defaults** in this conversion: Radiance warns that requests without sampler fields
  run at temperature 1 over the full vocabulary. Pass `temperature`/`top_p`, or set
  `--generation-config` defaults.
- **The card is shared with the desktop** (no iGPU), which costs some VRAM headroom.
- Single runs, no warm-up averaging, one model. A 9B dense model is near the ceiling for 12 GB at
  64K context in IQ8R.

## Files

- [`bench/`](bench/): **image, voice and alignment speeds on the same card** (Z-Image Turbo, SDXL,
  Chatterbox, MMS forced alignment)
- [`Dockerfile`](Dockerfile): the RDNA2 build
- [`q35-9b-iq8r-rtn.recipe`](q35-9b-iq8r-rtn.recipe): Qwen3.5-9B → IQ8R
- [`r2d.yaml`](r2d.yaml): serve config for 12 GB
- [`run.sh`](run.sh): start/stop helper

Thanks to StillDeadcode for Radiance and for documenting `libr2d` well enough that this worked on
the first serious attempt.
