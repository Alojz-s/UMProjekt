# Car damage detection & segmentation (YOLO26m-seg)

Instance segmentation of car body damage on [CarDD](https://cardd-ustc.github.io/) with
Ultralytics YOLO26m-seg. Classes: dent, scratch, crack, glass_shatter, lamp_broken.
This is a trimmed copy of the project containing only the final model.

## What is where

- `src/cardd/data/` - CarDD COCO -> YOLO-seg conversion (`convert.py`), undamaged-car negatives
  (`add_negatives.py`), dataset statistics (`stats.py`)
- `src/cardd/training/` - config-driven training (`train.py`) and test-split evaluation (`evaluate.py`)
- `src/cardd/viz/`, `notebooks/01_eda.ipynb` - exploratory data analysis
- `configs/` - dataset config, training config, list of excluded negatives
- `data_info/` - conversion stats, split image lists, list of the negatives that were used
- `runs/yolo26m_seg_negatives_colab/` - **the training run**: `results.csv` (every epoch),
  `args.yaml`, `resolved_config.yaml`, `run_summary.json`, curves, sample batches,
  `weights/best.pt`
- `runs/eval/` - evaluation on the test split (`evaluation.json`, per-class CSV, confusion matrix, PR curves)
- `docs/experiments.md` - results summary, `docs/decisions.md` - design decisions
- `tests/` - unit tests (`pytest`)

## Results (test split, imgsz 640)

| | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| box | 0.754 | 0.695 | 0.747 | 0.553 |
| mask | 0.750 | 0.692 | 0.733 | 0.513 |

Details in `docs/experiments.md`.

## Reproduce

The dataset is not included (CarDD licence forbids redistribution). Python 3.12, PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
pytest
```

Put the COCO part of CarDD in `data/raw/CarDD/` (`train2017/`, `val2017/`, `test2017/`, `annotations/`), then:

```powershell
python -m cardd.data.convert
python -m cardd.data.add_negatives
python -m cardd.training.train --config configs/train_yolo26m_seg_negatives.yaml
python -m cardd.training.evaluate --weights runs/yolo26m_seg_negatives_colab/weights/best.pt --split test --heldout data/processed/intact_heldout/images
```

`add_negatives` needs the `F_Normal`/`R_Normal` images of the Hugging Face dataset
[DrBimmer/comprehensive-car-damage](https://huggingface.co/datasets/DrBimmer/comprehensive-car-damage)
in `data/raw/comprehensive_car_damage_normal/`. The model was trained on a Google Colab T4 (batch 16
needs about 12 GB VRAM); override values with `--set key=value`.

## Demo (web interface)

```powershell
pip install -e ".[app]"
python demo.py                  # Gradio UI at http://127.0.0.1:7860, examples from samples/
python demo.py --cli samples    # no GUI, saves results to out/
```
