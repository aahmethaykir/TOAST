#!/bin/bash
# Seeds 1 and 2 of the two detectors used for the seed check: the in-domain RTTS detector (abc_A_raw) and the
# Cityscapes detector (yolo26m_clean_only-4, trained on DCP+gamma-dehazed Foggy Cityscapes beta 0.01), each with the exact recipe of its seed-0 run.
# A run that stops is resumed (up to five attempts); seed_train.py writes <run>/DONE when it finishes.
set -u
cd "$(dirname "$0")"
RUNS=${RUNS:-/path/to/repo/dehazing_app/runs/detect}
one() {  # one <seed-0 run> <seed>
  local n=$1_s$2 i
  for i in 1 2 3 4 5; do
    [ -f "$RUNS/$n/DONE" ] && return 0
    python -u seed_train.py "$1" "$2"
  done
}
one abc_A_raw 1
one yolo26m_clean_only-4 1
one abc_A_raw 2
one yolo26m_clean_only-4 2
python seed_eval.py export,gen,indomain,realfog,fc,post
