"""Every hand-entered number of the figures, with its source. Numbers read from files are loaded in the
figure scripts and their file is named there. All values are VOC all-point AP50 in percent unless stated.

Sources (short names used below):
  RUN   = runs/detect/<run>/<file>, written by detection/run_experiments.sh (some copied to ../data/ by
          collect_data.py)
  TTA   = ~/tta_*/: per-pass detections and <set>_score*.json, written by tta_eval.py / tta_rtts.py
  LB    = literature values, checked against the cited papers
  LBA   = literature values added later, checked against the cited papers
  NOTES = console output of cs_fog_eval.py for the exploratory square test sizes, copied by hand
  BODY  = Table rttsdehaze of the dehazing study
"""

# ---------------------------------------------------------------- our rows (Cityscapes -> fog), VOC AP50
OURS = {
    # key: (clean CS val, Foggy Cityscapes b=0.02, ACDC fog val), source
    "M_576_last": ((58.09, 42.84, 62.94), "RUN rfdetr_cs_clean_src/cs_fog_eval.json, clean_val_last_576.json (last_model.pth of the 576 run, 576 square test)"),
    "M_576_best": ((60.09, 46.65, 65.28), "RUN rfdetr_cs_clean_src/cs_fog_eval_besttotal_576.json, clean_val_besttotal_576.json (checkpoint_best_total of the 576 run, 576 square test)"),
    "M_576_n2048": ((69.73, 53.10, 69.38), "RUN rfdetr_cs_clean_src/cs_fog_eval_besttotal_n2048.json, clean_val_besttotal_n2048.json (576 run best_total, tested at long side 2048)"),
    "M": ((75.99, 56.30, 72.32), "RUN rfdetr_cs_clean_native2048/cs_fog_eval_n2048.json, clean_val_n2048.json"),
    "L": ((74.00, 56.29, 78.82), "TTA tta_l/<set>_score_pmax0.55_n2048.json (single pass, long side 2048)"),
    "M_tta": ((79.30, 59.09, 79.82), "TTA tta_m score, 8 passes (pmax, cap 300)"),
    "L_tta": ((78.92, 59.96, 81.36), "TTA tta_l score, 8 passes (pmax, cap 300)"),
    "ML": ((79.98, 60.65, 81.71), "TTA tta_ml score, M 8 + L 8 passes (pmax 0.55)"),
    "M_tta_classic": ((76.90, 57.72, 72.78), "TTA tta_m, classic WBF average (cap 1000)"),
    "L_tta_classic": ((75.52, 58.35, 77.11), "TTA tta_l, classic WBF average (cap 1000)"),
}
# fog-label (in-domain) references of ours
OURS_INDOMAIN = {
    "fcs_ft_on_fcs": (67.49, "RUN rfdetr_fcs002_indomain/cs_fog_eval.json (last EMA), Foggy Cityscapes"),
    "fcs_ft_on_acdc": (70.27, "same file, ACDC fog val"),
    "acdc_ft_on_acdc": (76.37, "RUN rfdetr_acdcfog_ft/cs_fog_eval.json (last EMA), ACDC fog val VOC AP50"),
}
# RTTS (VOC-FOG training, all 4,322 RTTS images)
RTTS_OURS = {
    "M_576": (71.54, "RUN rfdetr_vocfog/rtts_voc_eval.json (checkpoint_best_total, picked on VOC-FOG test)"),
    "M_576_last": (59.66, "RUN rfdetr_vocfog/rtts_voc_eval_last.json (final epoch, regular weights)"),
    "M_576_lastema": (61.27, "RUN rfdetr_vocfog/rtts_voc_eval_lastema.json (final epoch, EMA weights)"),
    "M_tta": (75.65, "TTA tta_rtts score (8 passes s448-s832 + mirror, picked on VOC-FOG test)"),
    "L_704": (71.46, "TTA tta_rtts_L/rtts_score_s704.json (rfdetr_L_vocfog checkpoint_best_total, s704)"),
    "L_tta": (75.27, "TTA tta_rtts_L score (6 passes s576-s832 + mirror, picked on VOC-FOG test)"),
    "ML": (76.85, "TTA tta_rtts_ml score (M 8 picked passes + L 6 picked passes, fixed in advance)"),
}

# ---------------------------------------------------------------- literature rows (verified)
# (label, detector, protocol, value, year, source)
LIT_FCS = [
    ("DA-F2F", "Faster R-CNN, ResNet-50", "da", 60.5, 2026, "LBA: oh2026daf2f Tab. 1 (beta 0.02, 1024x2048)"),
    ("GCHQ", "YOLOv7", "da", 59.5, 2024, "LBA: zhao2024revisiting Tab. 1"),
    ("CLDA-YOLO", "YOLOv8-L", "da", 58.6, 2024, "LB: qiu2024cldayolo"),
    ("CLDA-YOLO", "YOLOv5-L", "da", 57.7, 2024, "LB: qiu2024cldayolo"),
    ("SSDA-YOLO (reported by GCHQ)", "YOLOv7", "da", 56.9, 2024, "LBA: zhao2024revisiting Tab. 1"),
    ("SSDA-YOLO", "YOLOv5-L", "da", 55.9, 2023, "LB: zhou2023ssdayolo"),
    ("DATR", "DINO, ResNet-50", "da", 52.8, 2025, "LB: chen2025datr"),
    # literature values (checked against the cited papers)
    ("FogTTA (test-time adaptation)", "RF-DETR, fog level n.s.", "da", 57.6, 2026, "abedi2026fogtta Tab. 1"),
    ("He et al. (diffusion-guided)", "Faster R-CNN, ResNet-101", "da", 56.6, 2025, "he2025diffusion Tab. 2 (0.02 split)"),
    ("Source only (reported by FogTTA)", "RF-DETR, fog level n.s.", "src", 56.1, 2026, "abedi2026fogtta Tab. 1"),
    ("He et al., clear images only", "Faster R-CNN, ResNet-101", "src", 54.1, 2025, "he2025diffusion Tab. 2 (DG row)"),
    ("Source only (reported by GCHQ)", "YOLOv7", "src", 47.5, 2024, "LBA: zhao2024revisiting Tab. 1"),
    ("Oracle (reported by GCHQ)", "YOLOv7, Foggy Cityscapes labels", "indomain", 61.6, 2024, "LBA: zhao2024revisiting Tab. 1"),
]
OURS_FCS_POOLED = {  # same models, other protocol (3 densities pooled, 1,500 images), VOC AP50
    "M": (63.94, "TTA tta_m/fcs3_score_pmax0.55_n2048.json (single pass, long side 2048)"),
    "M_tta": (66.56, "TTA tta_m score fcs3, 8 passes"),
    "ML": (67.94, "TTA tta_ml score fcs3, M 8 + L 8 passes (pmax 0.55)"),
}
LIT_FCS_POOLED = [  # other protocol: three densities pooled, 1,500 images
    ("ALDI++", "ViT-L", "da", 76.1, 2025, "kay2025aldi App. Tab. 6"),
    ("CO-DETR + frozen DINOv3 (reported by HieraJEPA)", "CO-DETR, ViT-H+", "src", 70.8, 2026, "LBA: du2026hierajepa Tab. 1"),
    ("ViT-L, clear images only (reported by ALDI)", "ViT-L", "src", 70.2, 2025, "kay2025aldi App. Tab. 6"),
    ("HieraJEPA", "Faster R-CNN, ResNet-50", "da", 59.8, 2026, "LBA: du2026hierajepa Tab. 1"),
]
LIT_ACDC = [
    ("CO-DETR + frozen DINOv3 (reported by HieraJEPA)", "CO-DETR, ViT-H+", "src", 73.7, 2026, "LB/LBA: du2026hierajepa Tab. 3"),
    ("SLE labeller (preprint)", "DINOv3-B, clear images only", "src", 73.3, 2026, "zhang2026slet Tab. 9"),
    ("HieraJEPA", "Faster R-CNN, ResNet-50", "da", 70.5, 2026, "LB/LBA: du2026hierajepa Tab. 3"),
    ("DINO Teacher (reported by HieraJEPA)", "student detector", "da", 68.6, 2025, "LBA: du2026hierajepa Tab. 3"),
    ("SLE-T (preprint)", "Faster R-CNN, ResNet-50 student", "da", 66.3, 2026, "zhang2026slet Tab. 3"),
    ("Source only (reported by HieraJEPA)", "Faster R-CNN, ResNet-50", "src", 64.9, 2026, "LB/LBA: du2026hierajepa Tab. 3"),
    ("Oracle (reported by HieraJEPA)", "Faster R-CNN, Cityscapes + ACDC fog labels", "indomain", 71.5, 2026,
     "LB/LBA: du2026hierajepa Tab. 3"),
]
LIT_RTTS = [
    ("TogetherNet", "YOLOX-s", "joint", 61.55, 2022, "LB: wang2022togethernet Tab. 4"),
    ("RDFNet", "own detector", "joint", 59.93, 2025, "LB: fang2025rdfnet repo README"),
    ("C2FXNet", "COCO with synthetic fog", "other", 63.70, 2026, "LB: fang2026c2fxnet, other protocol"),
    ("GCHQ", "DA from Cityscapes, YOLOv7", "other", 60.5, 2024, "zhao2024revisiting Tab. 3"),
    ("YOLOv7 (reported by GCHQ)", "Cityscapes only", "other", 49.1, 2024, "zhao2024revisiting Tab. 3"),
]
# Dehazing front-ends, three-seed means (BODY): six of eight published front-ends cost 1.4 to 2.7.
DEHAZE_3SEED_RANGE = (1.4, 2.7)
BEST_DA = {"fcs": 60.5, "acdc": 70.5, "rtts": 61.55}  # best DA / joint row per benchmark (same protocol)
BEST_ANY = {"fcs": 60.5, "acdc": 73.7, "rtts": 61.55}  # best published row of any kind (same protocol)

# ---------------------------------------------------------------- exploratory inference-size sweep (NOTES)
# RF-DETR-M trained at 576 px, square test sizes; the metric as recorded in the notes (the first number printed by
# cs_fog_eval.py is the COCO-style AP50; the 576 values 43.05 / 62.26 are that number). Test sets were used here, so
# these values are exploratory and never picked anything.
SWEEP_SQUARE = {  # test side: (FCS, ACDC)
    576: (43.05, 62.26),    # COCO AP50
    1024: (51.0, 67.2),     # NOTES
    1280: (51.8, 68.9),     # NOTES
    1536: (51.4, 70.4),     # NOTES
}
SWEEP_NATIVE_COCO = (53.27, 68.70)  # COCO AP50, best_total weights at long side 2048 (native aspect)

# ---------------------------------------------------------------- classic WBF pass-set selection (TTA)
# clean CS val, VOC AP50, classic weighted-box-fusion average score, IoU 0.55, cap 1000
COMBOS = ["n2048", "n2048+n2048f", "n2304", "n2304+n2304f", "n2560+n2560f", "n2048+n2048f+n2304+n2304f",
          "n2048+n2048f+n2560+n2560f", "n1792+n1792f+n2048+n2048f+n2304+n2304f",
          "n2048+n2048f+n2304+n2304f+n2560+n2560f", "n1792+n1792f+n2048+n2048f+n2304+n2304f+n2560+n2560f"]
CLASSIC_SELECT = {
    "M": [75.99, 72.83, 76.29, 74.03, 74.11, 75.84, 75.47, 76.19, 76.29, 76.90],  # clean val, tta_m
    "L": [74.00, 71.10, 74.21, 71.80, 70.83, 73.79, 73.69, 74.45, 74.75, 75.52],  # clean val, tta_l
}

# ---------------------------------------------------------------- dehazers in front of a fixed detector (BODY)
# YOLO26-m trained on raw RTTS, RTTS test split (649 images), Ultralytics mAP@0.5; delta vs raw, 95% CI, latency ms
DEHAZE_FRONT = [
    ("DEA-Net", 0.0, -0.5, 0.5, 174),
    ("DehazeFormer-T", -0.1, -0.6, 0.5, 170),
    ("Selective dehazing (ours)", -0.6, -1.2, 0.1, 3.3),
    ("Selective, gated by fog score (ours)", -0.5, -1.0, -0.1, 3.3),
    ("Selective, gated by fast proxy (ours)", -0.4, -0.9, -0.0, 3.3),
    ("CoA", -1.9, -3.2, -0.6, 70),
    ("Dark channel prior", -2.0, -3.3, -0.6, 1.5),
    ("Dark channel prior + gamma", -2.3, -3.2, -1.3, 1.5),
    ("CLAHE contrast enhancement", -2.5, -3.8, -1.3, 3.9),
    ("IPC-Dehaze", -2.9, -4.5, -1.4, 4595),
    ("AOD-Net", -3.2, -4.8, -1.7, 22),
]
