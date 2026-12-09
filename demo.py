"""Demo: segmentacja uszkodzen karoserii (YOLO26m-seg, 5 klas).

Uzycie:
    python demo.py                 # interfejs w przegladarce (Gradio)
    python demo.py --cli samples   # bez GUI: zapisuje wyniki do out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).parent
WEIGHTS = HERE / "runs" / "yolo26m_seg_negatives_colab" / "weights" / "best.pt"
model = YOLO(str(WEIGHTS))


def predict(image_bgr, conf: float = 0.25, imgsz: int = 640):
    result = model.predict(image_bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    annotated = result.plot()  # BGR
    counts: dict[str, int] = {}
    for c in result.boxes.cls.tolist():
        name = model.names[int(c)]
        counts[name] = counts.get(name, 0) + 1
    return annotated, counts


def run_gui() -> None:
    import gradio as gr

    def fn(img_rgb, conf):
        if img_rgb is None:
            return None, ""
        out, counts = predict(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), conf)
        text = "\n".join(f"{k}: {v}" for k, v in counts.items()) or "Nie wykryto uszkodzen"
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), text

    samples = sorted(str(p) for p in (HERE / "samples").glob("*.jpg"))
    gr.Interface(
        fn,
        [gr.Image(label="Zdjecie samochodu"), gr.Slider(0.05, 0.9, 0.25, label="Prog pewnosci")],
        [gr.Image(label="Wynik segmentacji"), gr.Textbox(label="Wykryte uszkodzenia")],
        examples=[[s, 0.25] for s in samples],
        title="Wykrywanie uszkodzen karoserii (YOLO26m-seg)",
        flagging_mode="never",
    ).launch()


def run_cli(src: Path, conf: float) -> None:
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for f in files:
        img = cv2.imread(str(f))
        out, counts = predict(img, conf)
        cv2.imwrite(str(out_dir / f.name), out)
        print(f"{f.name}: {counts or 'brak uszkodzen'}")
    print(f"Wyniki zapisano w {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", type=Path, help="plik lub folder ze zdjeciami (tryb bez GUI)")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    run_cli(a.cli, a.conf) if a.cli else run_gui()
