"""Thread-safe CNN inference helper with graceful fallback and latency tracking."""
import json
import os
import threading
import time

from PIL import Image

from ml import config as ml_cfg
from ml.pdf_render import pdf_bytes_to_image

_LOCK = threading.Lock()
_CACHE = {"loaded": False, "model": None, "meta": {}, "error": None, "transform": None}


def _cnn_enabled() -> bool:
    return os.environ.get("CNN_ENABLED", "true").strip().lower() not in ("0", "false", "no")


def get_model_status() -> dict:
    """Return readiness status for /health and dashboard display."""
    if not _cnn_enabled():
        return {"enabled": False, "loaded": False, "model_version": "disabled", "error": None}
    meta_path = os.environ.get("CNN_METADATA_PATH", ml_cfg.DEFAULT_METADATA_PATH)
    model_path = os.environ.get("CNN_MODEL_PATH", ml_cfg.DEFAULT_MODEL_PATH)
    exists = os.path.isfile(model_path)
    meta = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    return {
        "enabled": True,
        "loaded": bool(_CACHE["loaded"]),
        "checkpoint_present": exists,
        "model_version": meta.get("model_version", _CACHE["meta"].get("model_version", "unloaded")),
        "metrics": meta.get("metrics", {}),
        "mlflow_run_id": meta.get("mlflow_run_id"),
        "error": _CACHE["error"],
    }


def load_model(force: bool = False):
    """Load the exported PyTorch CNN checkpoint once (lazy, thread-safe)."""
    if not _cnn_enabled():
        return None, {}, "CNN inference disabled via CNN_ENABLED=false"

    with _LOCK:
        if _CACHE["loaded"] and not force:
            return _CACHE["model"], _CACHE["meta"], _CACHE["error"]

        model_path = os.environ.get("CNN_MODEL_PATH", ml_cfg.DEFAULT_MODEL_PATH)
        meta_path = os.environ.get("CNN_METADATA_PATH", ml_cfg.DEFAULT_METADATA_PATH)
        if not os.path.isfile(model_path):
            _CACHE.update(loaded=False, model=None, meta={},
                          error=f"Model checkpoint not found at {model_path}")
            return None, {}, _CACHE["error"]

        try:
            import torch
            from torchvision import transforms
            from ml.model import build_model

            ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
            model = build_model(
                ckpt.get("arch", "tamper_cnn"),
                dropout=float(ckpt.get("dropout", 0.3)),
                base_channels=int(ckpt.get("base_channels", 24)),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            img_size = tuple(ckpt.get("img_size", ml_cfg.IMG_SIZE))
            tf = transforms.Compose([
                transforms.Resize(img_size),
                transforms.ToTensor(),
                transforms.Normalize(ml_cfg.IMAGENET_MEAN, ml_cfg.IMAGENET_STD),
            ])

            meta = {"model_version": ckpt.get("arch", "tamper_cnn"), "threshold": ml_cfg.DEFAULT_THRESHOLD}
            if os.path.isfile(meta_path):
                with open(meta_path, encoding="utf-8") as f:
                    meta.update(json.load(f))

            _CACHE.update(loaded=True, model=model, meta=meta, error=None, transform=tf)
            return model, meta, None
        except Exception as exc:
            _CACHE.update(loaded=False, model=None, meta={}, error=str(exc))
            return None, {}, str(exc)


def predict_image(img: Image.Image) -> dict:
    """Run CNN visual tamper prediction on a PIL image."""
    t0 = time.perf_counter()
    model, meta, err = load_model()
    if model is None:
        return {
            "available": False,
            "label": "UNAVAILABLE",
            "tamper_prob": None,
            "confidence": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model_version": meta.get("model_version", "none"),
            "error": err,
        }

    import torch

    threshold = float(os.environ.get("CNN_THRESHOLD", meta.get("threshold", ml_cfg.DEFAULT_THRESHOLD)))
    tensor = _CACHE["transform"](img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    tamper_prob = float(probs[1].item())
    label = "TAMPERED" if tamper_prob >= threshold else "AUTHENTIC"
    confidence = tamper_prob if label == "TAMPERED" else (1.0 - tamper_prob)
    return {
        "available": True,
        "label": label,
        "tamper_prob": round(tamper_prob, 4),
        "confidence": round(confidence, 4),
        "threshold": threshold,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "model_version": meta.get("model_version", "tamper_cnn"),
        "error": None,
    }


def predict_pdf_bytes(pdf_bytes: bytes) -> dict:
    """Render PDF page 1 and run CNN visual tamper detection with fallback."""
    t0 = time.perf_counter()
    try:
        img = pdf_bytes_to_image(pdf_bytes, scale=0.6)
        return predict_image(img)
    except Exception as exc:
        return {
            "available": False,
            "label": "UNAVAILABLE",
            "tamper_prob": None,
            "confidence": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model_version": "none",
            "error": str(exc),
        }
