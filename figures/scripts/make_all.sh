#!/usr/bin/env bash
# Rebuild every figure (CPU only, except collect_dehaze_grid.py: GPU, a few seconds). Run inside WSL:
#   bash figures/scripts/make_all.sh [--collect] [--per-scale]
# --collect   re-copies the small score files, redraws the qualitative selections and rescores the FADE sets into
#             ../data (done automatically when ../data is empty)
# --per-scale recomputes ../data/per_scale.json from the cached single-pass detections (~10 min CPU, reads ~300 MB)
set -e
cd "$(dirname "$0")"
PY=~/dehaze_bench/venv/bin/python
COLLECT=""
[ -f ../data/qual_fcs.json ] || COLLECT=--collect
[ -f ../data/per_scale.json ] || $PY collect_data.py --per-scale
for a in "$@"; do
  [ "$a" = "--collect" ] && COLLECT=--collect
  [ "$a" = "--per-scale" ] && $PY collect_data.py --per-scale
done
if [ -n "$COLLECT" ]; then
  $PY collect_data.py
  $PY collect_fade_fcs.py
  $PY collect_fade_fd1024.py
  $PY collect_dehaze_grid.py
fi
$PY make_bars.py
$PY make_analysis.py
$PY make_diagrams.py
$PY make_qual.py
$PY make_findings.py fade_examples fade_dist dehaze_grid $COLLECT
$PY make_fade_pairs.py
