#!/usr/bin/env python3
"""Local voice on the RX 6700 XT (ROCm). Replaces batch_clone.py / recite_mtl.py (CUDA, 1660-era).
Usage: tts_amd.py <en|mtl> <ref.wav> <jobs.json>   jobs: [{"out": "x.wav", "text": "...", "seed": 1234, "lang": "ar"}]
  en  English narration, ChatterboxTTS voice clone (exaggeration 0.5, cfg 0.3 matched Gemini Charon)
  mtl recitation via ChatterboxMultilingualTTS, per-job "lang" (default ar; also tr etc. - no fa/ur support).
      exaggeration 0.4, cfg 0.5. Never use for Qur'an.
Run with: env -u PYTHONPATH HSA_OVERRIDE_GFX_VERSION=10.3.0 .venv-rocm/bin/python tts_amd.py ..."""
import sys, json, torch, soundfile as sf

mode, ref, jobs = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
if mode == "en":
    from chatterbox.tts import ChatterboxTTS as M
    kw = dict(exaggeration=0.5, cfg_weight=0.3)
else:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS as M
    kw = dict(exaggeration=0.4, cfg_weight=0.5)
model = M.from_pretrained(device="cuda")
for j in jobs:
    torch.manual_seed(j.get("seed", 1234))
    extra = {} if mode == "en" else {"language_id": j.get("lang", "ar")}
    wav = model.generate(j["text"], audio_prompt_path=ref, **kw, **extra)
    sf.write(j["out"], wav.squeeze(0).cpu().numpy(), model.sr)  # torchaudio>=2.9 save needs torchcodec
    print(j["out"], round(wav.shape[-1] / model.sr, 2), flush=True)
