"""Shared constants for the CNN visual tamper detection pipeline."""
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

DEFAULT_MODEL_PATH = os.environ.get("CNN_MODEL_PATH", os.path.join(MODELS_DIR, "tamper_cnn.pt"))
DEFAULT_METADATA_PATH = os.environ.get("CNN_METADATA_PATH", os.path.join(MODELS_DIR, "metadata.json"))
DEFAULT_THRESHOLD = float(os.environ.get("CNN_THRESHOLD", "0.5"))

RANDOM_SEED = 42
IMG_SIZE = (128, 128)  # (width, height) square tensor input for fast CPU CNN
CLASS_NAMES = ["AUTHENTIC", "TAMPERED"]  # 0 = AUTHENTIC, 1 = TAMPERED
LABEL_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
