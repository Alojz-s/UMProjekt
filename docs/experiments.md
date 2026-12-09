# Experiment log - yolo26m_seg_negatives_colab

Training artifacts are in `runs/yolo26m_seg_negatives_colab/` (`results.csv` per-epoch metrics,
`args.yaml` / `resolved_config.yaml` the exact settings, `run_summary.json` environment and timing,
`weights/best.pt`, curves and sample batches). Test-split evaluation is in `runs/eval/`.

| model | imgsz | batch | epochs | seed | box mAP50-95 | mask mAP50-95 | min/epoch | peak VRAM | where trained |
|---|---|---|---|---|---|---|---|---|---|
| yolo26m-seg | 640 | 16 | 50 | 42 | 0.557 | 0.523 | 3.19 | 12.2 GB | Google Colab, Tesla T4 16 GB (free) |

Validation split, best epoch 50: box mAP50 0.741, mask mAP50 0.728, 159.5 min total
(torch 2.14.1+cu130, Ultralytics 8.4.212). Data: CarDD + 200 undamaged-car negatives (7% of training).

## Test split (374 images, `runs/eval/yolo26m_seg_negatives_colab_test`)

| | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| box | 0.754 | 0.695 | 0.747 | 0.553 |
| mask | 0.750 | 0.692 | 0.733 | 0.513 |

Per-class mask mAP50-95: dent 0.375, scratch 0.311, crack 0.215, glass_shatter 0.910,
lamp_broken 0.754. False detections on 100 held-out intact cars: 1 / 100 (conf 0.25 and 0.5).
Inference on an RTX 3050 laptop GPU: 26.6 ms per image. `..._test960` is the same model evaluated
at imgsz 960 (worse: mask mAP50-95 0.426), kept for comparison.
