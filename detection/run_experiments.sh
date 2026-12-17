#!/bin/bash
# RF-DETR experiments of the paper, in order. Run one step at a time:  bash run_experiments.sh <step>
# Steps: data, cityscapes, cityscapes_eval, tta, indomain, rtts, speed, bootstrap
# Datasets are read from ~/dehaze_bench and ~/datasets (see the prep_*.py scripts); per-pass TTA detections go to
# $HOME/tta_* (bootstrap_ci.py reads them from there). Fusion: consensus WBF, IoU 0.55, at most 300 boxes per image.
set -u
cd "$(dirname "$0")"
R=${RUNS:-$HOME/runs/detect}
export FUSE=pmax FUSE_THR=0.55 MAXDET=300
P8=n1792,n1792f,n2048,n2048f,n2304,n2304f,n2560,n2560f
S8=s448,s448f,s576,s576f,s704,s704f,s832,s832f
M8=$(echo ${P8//,/+} | sed 's/n/Mn/g')
L8=${M8//M/L}
S=$R/rfdetr_cs_clean_src
MN=$R/rfdetr_cs_clean_native2048
LN=$R/rfdetr_L_cs_clean_native2048

link() {  # link <pass dir> <ensemble dir> <prefix>
  mkdir -p "$2"
  for f in "$1"/*.json; do ln -sf "$f" "$2/$3$(basename "$f")"; done
}

case "${1:-}" in
  data)
    # Cityscapes: gtFine instance masks -> COCO -> YOLO labels (clear and foggy images), clean_only training set
    (cd cityscapes_to_coco && python main.py --datadir ~/dehaze_bench/foggy_cs_native --outdir ~/dehaze_bench/foggy_cs_native/coco)
    python prep_cityscapes.py
    python prep_vocfog.py
    python prep_indomain.py ;;

  cityscapes)
    # source only: RF-DETR-M on clean Cityscapes at the default 576 input, then the native 2048x1024 fine-tune;
    # RF-DETR-L from COCO weights with the same native schedule. Checkpoint = best on clean Cityscapes val.
    mkdir -p "$S" "$MN" "$LN"
    python train_rfdetr_cs_clean.py "$S" > "$S/train.log" 2>&1
    python train_rfdetr_cs_native.py "$S/checkpoint_best_total.pth" "$MN" 1024 2048 15 > "$MN/train.log" 2>&1
    MODEL=L python train_rfdetr_cs_native.py coco "$LN" 1024 2048 15 > "$LN/train.log" 2>&1 ;;

  cityscapes_eval)
    # single pass, Foggy Cityscapes beta=0.02 and ACDC fog (last argument "clean" = clean Cityscapes val)
    python ckpt_to_pth.py "$S"
    python cs_fog_eval.py "$S/last_model.pth" "$S/cs_fog_eval.json"
    python cs_fog_eval.py "$S/last_model.pth" "$S/clean_val_last_576.json" "" clean
    python cs_fog_eval.py "$S/checkpoint_best_total.pth" "$S/cs_fog_eval_besttotal_576.json" 576
    python cs_fog_eval.py "$S/checkpoint_best_total.pth" "$S/clean_val_besttotal_576.json" 576 clean
    python cs_fog_eval.py "$S/checkpoint_best_total.pth" "$S/cs_fog_eval_besttotal_n2048.json" n2048
    python cs_fog_eval.py "$S/checkpoint_best_total.pth" "$S/clean_val_besttotal_n2048.json" n2048 clean
    python cs_fog_eval.py "$MN/checkpoint_best_total.pth" "$MN/clean_val_n2048.json" n2048 clean
    python cs_fog_eval.py "$MN/checkpoint_best_total.pth" "$MN/cs_fog_eval_n2048.json" n2048
    python ckpt_to_pth.py "$MN" ema
    python cs_fog_eval.py "$MN/last_ema_model.pth" "$MN/cs_fog_eval_lastema_n2048.json" n2048 ;;

  tta)
    # TTA set picked on clean Cityscapes val only; fog sets scored once. fcs3 = all three fog densities pooled.
    for m in M L; do
      ck=$MN/checkpoint_best_total.pth; od=$HOME/tta_m
      [ $m = L ] && { ck=$LN/checkpoint_best_total.pth; od=$HOME/tta_l; }
      python tta_eval.py run $m "$ck" "$od" clean $P8
      python tta_eval.py select "$od"
      for s in clean fcs acdc fcs3; do
        [ $s = clean ] || python tta_eval.py run $m "$ck" "$od" $s $P8
        python tta_eval.py score "$od" $s n2048     # single pass, long side 2048
        mv "$od/${s}_score_pmax0.55.json" "$od/${s}_score_pmax0.55_n2048.json"
        python tta_eval.py score "$od" $s           # picked pass set
      done
      # classic WBF (box average), all eight passes, up to 1000 boxes per image
      for s in clean fcs acdc; do FUSE=avg MAXDET=1000 python tta_eval.py score "$od" $s $P8; done
    done
    # M+L ensemble, all sixteen passes (fixed in advance)
    for s in clean fcs acdc fcs3; do
      link $HOME/tta_m/$s $HOME/tta_ml/$s M
      link $HOME/tta_l/$s $HOME/tta_ml/$s L
      python tta_eval.py score $HOME/tta_ml $s $M8+$L8
    done ;;

  indomain)
    # fog labels available: init = the source-only native model, final-epoch EMA weights are scored
    for spec in "fcs002_rfdetr rfdetr_fcs002_indomain 15" "acdcfog_rfdetr rfdetr_acdcfog_ft 50"; do
      set -- $spec
      out=$R/$2; mkdir -p "$out"
      python train_rfdetr_cs_native.py "$MN/checkpoint_best_total.pth" "$out" 1024 2048 $3 ~/dehaze_bench/$1 > "$out/train.log" 2>&1
      python ckpt_to_pth.py "$out" ema
      python cs_fog_eval.py "$out/last_ema_model.pth" "$out/cs_fog_eval.json" n2048
    done ;;

  rtts)
    # train on synthetic VOC-FOG (checkpoint = best on VOC-FOG test), TTA set picked on VOC-FOG test only,
    # all 4,322 RTTS images scored once. Single pass: M at 576, L at 704.
    for m in M L; do
      out=$R/rfdetr_vocfog; od=$HOME/tta_rtts; one=s576
      [ $m = L ] && { out=$R/rfdetr_L_vocfog; od=$HOME/tta_rtts_L; one=s704; }
      mkdir -p "$out"
      MODEL=$m python train_rfdetr_vocfog.py "$out" > "$out/train.log" 2>&1
      ck=$out/checkpoint_best_total.pth
      if [ $m = M ]; then
        python rtts_voc_eval.py "$ck" "$out/rtts_voc_eval.json"
        python ckpt_to_pth.py "$out"
        python ckpt_to_pth.py "$out" ema
        python rtts_voc_eval.py "$out/last_model.pth" "$out/rtts_voc_eval_last.json"
        python rtts_voc_eval.py "$out/last_ema_model.pth" "$out/rtts_voc_eval_lastema.json"
      fi
      MODEL=$m python tta_rtts.py run "$ck" "$od" vocfog $S8
      python tta_rtts.py select "$od"
      MODEL=$m python tta_rtts.py run "$ck" "$od" rtts "$one,$(tr '+' ',' < "$od/selected_pmax.txt")"
      python tta_rtts.py score "$od" rtts $one
      python tta_rtts.py score "$od" rtts
    done
    # M+L ensemble = the two picked TTA sets (fixed in advance)
    E=$HOME/tta_rtts_ml
    for s in vocfog rtts; do
      link $HOME/tta_rtts/$s $E/$s M
      link $HOME/tta_rtts_L/$s $E/$s L
    done
    MS=$(sed 's/s/Ms/g' $HOME/tta_rtts/selected_pmax.txt); LS=$(sed 's/s/Ls/g' $HOME/tta_rtts_L/selected_pmax.txt)
    python tta_rtts.py score $E rtts $MS+$LS ;;

  speed)
    # latency on an otherwise idle GPU: PyTorch FP32, FP16 and TensorRT FP16 single pass, then TensorRT TTA
    python fps_bench.py "$MN/checkpoint_best_total.pth" "$MN/fps_bench.json" 100
    python fps_bench_fast.py all "$MN/checkpoint_best_total.pth" $HOME/fps_fast
    O=$HOME/trt_tta
    mkdir -p $O
    python tta_trt.py export M "$MN/checkpoint_best_total.pth" $O
    python tta_trt.py export L "$LN/checkpoint_best_total.pth" $O
    python tta_trt.py build M $O
    python tta_trt.py build L $O
    python tta_trt.py dets $O
    python tta_eval.py score $O fcs $M8
    mv $O/fcs_score_pmax0.55.json $O/fcs_score_pmax0.55_M8.json
    python tta_eval.py score $O fcs $M8+$L8
    python tta_trt.py time $O
    python param_count.py "$MN/checkpoint_best_total.pth" "$LN/checkpoint_best_total.pth" ;;

  bootstrap)
    for s in fcs acdc fcs3 rtts; do python bootstrap_ci.py $s 2000; done ;;

  *)
    echo "usage: bash run_experiments.sh data|cityscapes|cityscapes_eval|tta|indomain|rtts|speed|bootstrap"
    exit 2 ;;
esac
