#!/usr/bin/env bash
# RX 6700 XT local-AI benchmark: Z-Image Turbo (2 sizes), SDXL, Chatterbox, MMS CTC forced alignment.
# Each stage is a fresh process timed with /usr/bin/time -v, so wall time includes model load.
# Set IMG_PY / TTS_PY / ALIGN_PY to the python of each venv; ffmpeg must be on PATH.
set -u
B=$(cd "$(dirname "$0")" && pwd); L=$B/logs; S=$B/scripts; mkdir -p $L $B/out
export HSA_OVERRIDE_GFX_VERSION=10.3.0   # gfx1031 -> use ROCm's gfx1030 kernels
run(){ name=$1; shift; echo "== $name $(date +%T)"; /usr/bin/time -v -o $L/$name.time "$@" > $L/$name.log 2>&1; echo "rc=$? $name"; }
cd $B
sed 's/_S_/_768x1344_/'  jobs_zimg.json > out/j1.json; W=768  H=1344 run zimg_768x1344  $IMG_PY -u $S/zimg_bench.py out/j1.json 9
sed 's/_S_/_1088x1920_/' jobs_zimg.json > out/j2.json; W=1088 H=1920 run zimg_1088x1920 $IMG_PY -u $S/zimg_bench.py out/j2.json 9
run sdxl_768x1344_30steps $IMG_PY -u $S/sdxl_amd.py jobs_sdxl.json 30
run chatterbox_en $TTS_PY -u $S/tts_amd.py en voice_ref.wav jobs_tts.json
# alignment expects audio/NNN.mp3 + tx/NNN.txt in the working directory
OUTDIR=$B/out/align run align_lecture $ALIGN_PY -u $S/align_gpu.py 030
