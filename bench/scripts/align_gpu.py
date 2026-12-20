"""GPU (ROCm, RX 6700 XT) version of align.py. Same alignment + clip logic, emissions on the GPU.
align_gpu.py NNN [NNN ...]  -> $OUTDIR/clips/NNN_KKKK.wav + $OUTDIR/NNN.jsonl
OUTDIR defaults to data_gpu (kept apart from the CPU baseline in data/).
Refuses to run if the GPU is not usable: there is deliberately no CPU fallback.
Run with HSA_OVERRIDE_GFX_VERSION=10.3.0 (gfx1031 card)."""
import sys, os, json, re, time, wave
import torch, numpy as np
from ctc_forced_aligner import (load_audio, generate_emissions, preprocess_text,
                                get_alignments, get_spans, postprocess_results)
from transformers import AutoModelForCTC, AutoTokenizer

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("OUTDIR", "data_gpu")
os.makedirs(f"{OUT}/clips", exist_ok=True)
BATCH = int(os.environ.get("BATCH", "8"))
DTYPE = torch.float16 if os.environ.get("FP16") == "1" else torch.float32

if not torch.cuda.is_available():
    sys.exit("GPU not available - refusing to run (no CPU fallback by design)")
dev = torch.device("cuda")
print("device:", torch.cuda.get_device_name(0), "| dtype:", DTYPE, "| batch:", BATCH, flush=True)

t = time.time()
MP = "MahmoudAshraf/mms-300m-1130-forced-aligner"
model = AutoModelForCTC.from_pretrained(MP, dtype=DTYPE).eval()
# this card hangs moving mmap-backed weights straight to the GPU: copy weight by weight
with torch.no_grad():
    for mod in model.modules():
        for name, p in list(mod.named_parameters(recurse=False)):
            p.data = p.data.clone().to(dev)
        for name, b in list(mod.named_buffers(recurse=False)):
            mod._buffers[name] = b.clone().to(dev)
assert next(model.parameters()).device.type == "cuda"
tok = AutoTokenizer.from_pretrained(MP, word_delimiter_token=None)
print(f"model loaded in {time.time()-t:.1f}s", flush=True)
MAXLEN, MINLEN = 28.0, 3.0


def clean(txt):
    lines = []
    for l in txt.splitlines():
        l = l.strip()
        if not l or re.fullmatch(r"[\W\d_]+", l):
            continue
        lines.append(l)
    return " ".join(lines)


FAILED = []


def align_piece(em, a, b, piece, fps):
    fa, fb = int(a * fps), int(b * fps)
    tks, txs = preprocess_text(" ".join(piece), romanize=True, language="urd", star_frequency="edges")
    segs, scores, blank = get_alignments(em[fa:fb], tks, tok)
    spans = get_spans(tks, segs, blank)
    return postprocess_results(txs, spans, stride, scores)


def run_one(n):
    global stride
    out = f"{OUT}/{n}.jsonl"
    if os.path.exists(out):
        print(n, "exists"); return
    t0 = time.time()
    text = clean(open(f"tx/{n}.txt", encoding="utf-8").read())
    wav = load_audio(f"audio/{n}.mp3", DTYPE, dev)
    t1 = time.time()
    em, stride = generate_emissions(model, wav, batch_size=BATCH)
    em = em.float().cpu()
    torch.cuda.synchronize()
    t2 = time.time()
    fps = 1000 / stride
    total_s = em.shape[0] / fps
    allw = text.split()
    PIECE = 700
    rate = len(allw) / total_s
    words, pos_s, wi = [], 0.0, 0
    while wi < len(allw):
        piece = allw[wi:wi + PIECE]
        exp = len(piece) / rate
        a = max(0.0, pos_s - 5); b = min(total_s, pos_s + exp * 1.35 + 45)
        if wi + PIECE >= len(allw): b = total_s
        try:
            ws = align_piece(em, a, b, piece, fps)
        except RuntimeError as e:
            if "too long" not in str(e):
                raise
            # window too short for this piece's text: retry once with a much wider window
            print(f"  {n}: piece at word {wi} too long for {b-a:.0f}s window; retrying wider", flush=True)
            a2, b2 = max(0.0, pos_s - 30), total_s if b >= total_s - 1 else min(total_s, b + exp + 120)
            ws = align_piece(em, a2, b2, piece, fps)
            a = a2
        ws = [w for w in ws if w["text"] != "<star>"]
        for w in ws: w["start"] += a; w["end"] += a
        words += ws
        pos_s = ws[-1]["end"] if ws else b
        wi += PIECE
    t3 = time.time()
    clips, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["end"] - cur[0]["start"] > MAXLEN):
            clips.append(cur); cur = []
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 99
        dur = w["end"] - cur[0]["start"]
        if dur > 8 and (gap > 0.6 or w["text"].endswith(("۔", "؟", "!"))):
            clips.append(cur); cur = []
    if cur: clips.append(cur)
    pcm = wav.float().cpu().numpy().astype(np.float32)
    del wav; torch.cuda.empty_cache()
    kept = 0
    with open(out, "w", encoding="utf-8") as f:
        for k, c in enumerate(clips):
            s, e = max(0, c[0]["start"] - 0.2), c[-1]["end"] + 0.2
            if e - s < MINLEN or e - s > 30: continue
            sc = float(np.mean([w["score"] for w in c]))
            path = f"{OUT}/clips/{n}_{k:04d}.wav"
            seg = pcm[int(s * 16000):int(e * 16000)]
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                wf.writeframes((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
            f.write(json.dumps({"audio": path, "text": " ".join(w["text"] for w in c), "start": round(s, 2),
                                "end": round(e, 2), "score": round(sc, 3)}, ensure_ascii=False) + "\n"); kept += 1
    t4 = time.time()
    print(f"{n}: {len(words)} words, {kept} clips | total {(t4-t0)/60:.2f} min "
          f"(load {t1-t0:.0f}s, emissions {t2-t1:.0f}s, align {t3-t2:.0f}s, write {t4-t3:.0f}s) "
          f"| peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB", flush=True)


for n in sys.argv[1:]:
    try:
        run_one(n)
    except Exception as e:  # one bad lecture must not stop the batch
        FAILED.append(n)
        print(f"FAILED {n}: {type(e).__name__}: {e}", flush=True)
        torch.cuda.empty_cache()
print(f"DONE. failed: {' '.join(FAILED) if FAILED else 'none'}", flush=True)
