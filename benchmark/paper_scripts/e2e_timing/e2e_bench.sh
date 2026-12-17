#!/bin/bash
# End-to-end pipeline timing (video in -> detections out); run on an otherwise idle GPU.
export PATH=/usr/local/cuda/bin:$PATH
export LIBRARY_PATH=/usr/local/cuda/lib64/stubs:/usr/lib/wsl/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
PY=~/dehaze_bench/venv/bin/python
RT=/path/to/repo/real_time_dehazing_OD
ENG=/path/to/repo/dehazing_app/runs/detect/yolo26m_clean_only-4/weights/best.engine
# the paper reports the mean of two runs: bash e2e_bench.sh; bash e2e_bench.sh _run2
OUT=/path/to/repo/benchmark/results/e2e_selective_cuda${1:-}.csv
HERE=$(cd "$(dirname "$0")" && pwd)
cd ~/dehaze_bench
echo "===== [e2e_bench] START $(date +%T)"
$PY "$HERE/make_bench_video.py"
echo "config,gate,dehazer,avg_fps,avg_ms" > $OUT
run() {   # name gate dehazer extra-args
  line=$($PY -u $RT/realtime_dehaze_od.py -i ~/dehaze_bench/e2e_bench_b002.mp4 -o ~/dehaze_bench/_e2e_$1.mp4 \
         -w $ENG --gate $2 --dehazer $3 --resize 1024 --imgsz 1024 --max-frames 300 $4 2>&1 | tee -a /path/to/work/e2e_bench_full.log | grep -a "pipeline avg" | tail -1)
  fps=$(echo "$line" | sed -E 's/.*pipeline avg ([0-9.]+) FPS.*/\1/')
  ms=$(python3 -c "print(round(1000/float('$fps'),2))" 2>/dev/null || echo NA)
  echo "$1,$2,$3,$fps,$ms" >> $OUT; echo "  $1: $line"
}
run det_only        off       selective-cuda ""
run sel_always      always    selective-cuda ""
run sel_proxygate   proxy     selective-cuda "--proxy-thr 0.0"
run sel_fadecuda    fade-cuda selective-cuda "--fade-thr 0.0"
run dcp_always      always    cuda           ""
cat $OUT
echo "===== [e2e_bench] EXIT $(date +%T)"
