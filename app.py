"""Serwer HTTP (FastAPI) z modelem segmentacji uszkodzen karoserii (YOLO26m-seg, 5 klas).

Uzycie:
    python app.py                  # serwer na http://127.0.0.1:8000 + otwiera przegladarke
    python app.py --no-browser     # bez otwierania przegladarki
    python app.py --port 8080

Endpointy:
    GET  /            frontend (pliki statyczne z web/)
    POST /predict     zdjecie (multipart/form-data, pole "file") + opcjonalny prog "conf"
    GET  /samples     lista przykladowych zdjec z samples/
    GET  /samples/<nazwa>  pliki przykladowych zdjec
"""

from __future__ import annotations

import argparse
import io
import threading
import time
import urllib.request
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).parent
WEIGHTS = HERE / "runs" / "yolo26m_seg_negatives_colab" / "weights" / "best.pt"
SAMPLES_DIR = HERE / "samples"
WEB_DIR = HERE / "web"

IMGSZ = 640
DEFAULT_CONF = 0.25
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_PIXELS = 50_000_000  # ochrona przed "bombami dekompresyjnymi"
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
SAMPLE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

_model: Any = None
_model_lock = threading.Lock()  # model Ultralytics nie jest bezpieczny watkowo


def load_model() -> Any:
    from ultralytics import YOLO

    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Nie znaleziono wag modelu: {WEIGHTS}")
    model = YOLO(str(WEIGHTS))
    # rozgrzewka: pierwsze wywolanie jest wolne (inicjalizacja), wiec robimy je przy starcie
    model.predict(np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8), imgsz=IMGSZ, verbose=False)
    return model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model
    _model = load_model()
    yield
    _model = None


app = FastAPI(title="Segmentacja uszkodzen karoserii", lifespan=lifespan)


@app.middleware("http")
async def _no_cache_frontend(request: Request, call_next):
    response = await call_next(request)
    # pliki frontendu zawsze walidowane (ETag), zeby po zmianach nie trzeba bylo czyscic cache
    if request.method == "GET" and not request.url.path.startswith("/samples"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.exception_handler(HTTPException)
async def _http_error(_request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


def _read_image(data: bytes) -> np.ndarray:
    """Dekoduje bajty do obrazu BGR (z uwzglednieniem orientacji EXIF) albo rzuca HTTPException."""
    if not data:
        raise HTTPException(400, "Przesłany plik jest pusty.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
    except UnidentifiedImageError:
        raise HTTPException(
            415, "Nieobsługiwany format pliku. Dozwolone formaty: JPG, PNG, WEBP, BMP."
        ) from None
    except Image.DecompressionBombError:
        raise HTTPException(413, "Obraz ma zbyt dużą rozdzielczość.") from None
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(
            415, f"Nieobsługiwany format obrazu ({fmt}). Dozwolone formaty: JPG, PNG, WEBP, BMP."
        )
    try:
        img = ImageOps.exif_transpose(img)  # wspolrzedne zgodne z tym, co pokazuje przegladarka
        rgb = np.asarray(img.convert("RGB"))
    except Image.DecompressionBombError:
        raise HTTPException(413, "Obraz ma zbyt dużą rozdzielczość.") from None
    except (OSError, ValueError, SyntaxError):
        raise HTTPException(422, "Plik obrazu jest uszkodzony i nie daje się odczytać.") from None
    if rgb.ndim != 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
        raise HTTPException(422, "Obraz jest zbyt mały do analizy.")
    return np.ascontiguousarray(rgb[:, :, ::-1])  # RGB -> BGR (jak cv2)


def _polygon(points: np.ndarray, width: int, height: int) -> list[list[float]]:
    import cv2

    if points is None or len(points) < 3:
        return []
    pts = points.astype(np.float32).reshape(-1, 1, 2)
    # lekkie uproszczenie konturu (do ~1 px) - mniejszy JSON, ten sam wyglad
    simplified = cv2.approxPolyDP(pts, 1.0, True).reshape(-1, 2)
    if len(simplified) >= 3:
        pts = simplified
    else:
        pts = pts.reshape(-1, 2)
    pts[:, 0] = pts[:, 0].clip(0, width)
    pts[:, 1] = pts[:, 1].clip(0, height)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def run_inference(image_bgr: np.ndarray, conf: float) -> dict[str, Any]:
    height, width = image_bgr.shape[:2]
    with _model_lock:
        t0 = time.perf_counter()
        result = _model.predict(image_bgr, conf=conf, imgsz=IMGSZ, verbose=False)[0]
        inference_ms = (time.perf_counter() - t0) * 1000

    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is not None and len(boxes):
        polygons = result.masks.xy if result.masks is not None else [None] * len(boxes)
        for cls, score, xyxy, poly in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), polygons, strict=True
        ):
            class_id = int(cls)
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": _model.names[class_id],
                    "confidence": round(float(score), 4),
                    "bbox": [round(float(v), 1) for v in xyxy],
                    "polygon": _polygon(poly, width, height),
                }
            )
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return {
        "width": width,
        "height": height,
        "conf": conf,
        "inference_ms": round(inference_ms, 1),
        "detections": detections,
    }


@app.post("/predict")
def predict(
    file: Annotated[UploadFile, File(description="Zdjecie samochodu (JPG, PNG, WEBP, BMP)")],
    conf: Annotated[float, Form(description="Prog pewnosci (0-1)")] = DEFAULT_CONF,
) -> dict[str, Any]:
    if not 0.0 < conf <= 1.0:
        raise HTTPException(422, "Próg pewności 'conf' musi być z przedziału (0, 1].")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413, f"Plik jest zbyt duży (maksymalnie {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."
        )
    image = _read_image(data)
    return run_inference(image, conf)


@app.get("/samples")
def list_samples() -> list[dict[str, str]]:
    if not SAMPLES_DIR.is_dir():
        return []
    files = sorted(
        p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in SAMPLE_SUFFIXES
    )
    return [{"name": p.name, "url": f"/samples/{p.name}"} for p in files]


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": _model is not None}


# Kolejnosc ma znaczenie: GET /samples (lista) jest zarejestrowany wyzej niz statyczne /samples/*,
# a frontend pod "/" jest montowany na koncu, zeby nie przeslanial API.
if SAMPLES_DIR.is_dir():
    app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


def _open_browser_when_ready(url: str, timeout: float = 120.0) -> None:
    """Czeka, az serwer odpowie (model laduje sie przy starcie), i otwiera przegladarke."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.3)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serwer demo: segmentacja uszkodzen karoserii")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="nie otwieraj przegladarki")
    args = ap.parse_args()

    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    print(f"Uruchamiam serwer: {url} (ladowanie modelu moze chwile potrwac)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
