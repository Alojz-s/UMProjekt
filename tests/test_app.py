"""Testy API serwera (app.py). Wymagaja extra `app` i wag modelu."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs" / "yolo26m_seg_negatives_colab" / "weights" / "best.pt"
pytest.importorskip("fastapi")
pytest.importorskip("multipart")
if not WEIGHTS.is_file():
    pytest.skip("brak wag modelu", allow_module_level=True)

sys.path.insert(0, str(ROOT))
import app as server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SAMPLES = sorted((ROOT / "samples").glob("*.jpg"))


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:
        yield c


def _post(client, data: bytes, name: str = "x.jpg", conf: str | None = None):
    form = {"conf": conf} if conf is not None else {}
    return client.post("/predict", files={"file": (name, data, "image/jpeg")}, data=form)


def test_samples_list(client):
    res = client.get("/samples")
    assert res.status_code == 200
    names = [s["name"] for s in res.json()]
    assert names == [p.name for p in SAMPLES]
    assert client.get(res.json()[0]["url"]).status_code == 200


def test_frontend_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_predict_samples(client, path):
    res = _post(client, path.read_bytes(), path.name)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["conf"] == server.DEFAULT_CONF
    assert body["width"] > 0 and body["height"] > 0 and body["inference_ms"] > 0
    for d in body["detections"]:
        assert set(d) == {"class_id", "class_name", "confidence", "bbox", "polygon"}
        assert d["confidence"] >= server.DEFAULT_CONF
        x1, y1, x2, y2 = d["bbox"]
        assert 0 <= x1 <= x2 <= body["width"] and 0 <= y1 <= y2 <= body["height"]
        assert len(d["polygon"]) >= 3
    if path.name.startswith("intact"):
        assert body["detections"] == []
    else:
        assert body["detections"]


def test_conf_param(client):
    data = SAMPLES[0].read_bytes()
    low = _post(client, data, conf="0.05").json()
    assert low["conf"] == 0.05
    assert all(d["confidence"] >= 0.05 for d in low["detections"])
    assert _post(client, data, conf="1.5").status_code == 422


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"", 400),
        (b"to nie jest obraz", 415),
        (b"GIF89a" + b"\x00" * 64, 415),
    ],
)
def test_invalid_files(client, data, status):
    res = _post(client, data)
    assert res.status_code == status
    assert isinstance(res.json()["detail"], str)


def test_truncated_image(client):
    data = SAMPLES[0].read_bytes()
    res = _post(client, data[: len(data) // 3])
    assert res.status_code == 422
    assert "uszkodzony" in res.json()["detail"]


def test_too_large(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 1000)
    res = _post(client, SAMPLES[0].read_bytes())
    assert res.status_code == 413


def test_png_with_exif_orientation(client):
    from PIL import Image

    img = Image.open(SAMPLES[0])
    exif = Image.Exif()
    exif[0x0112] = 6  # obrot o 90 stopni
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    body = _post(client, buf.getvalue()).json()
    assert (body["width"], body["height"]) == (img.height, img.width)
