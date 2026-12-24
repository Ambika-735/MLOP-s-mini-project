"""Generate a reproducible synthetic certificate image dataset (>=1,000 instances).

Creates 1,200 labeled 128x128 RGB PNG images (600 AUTHENTIC, 600 TAMPERED) rendered
from ReportLab certificate PDFs via pypdfium2, with stratified 70/15/15 splits in
data/manifest.csv and tabular image features for EDA (ANOVA / PCA).

Run:
    python -m ml.generate_dataset --total 1200 --seed 42
"""
import argparse
import csv
import io
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas

from ml import config as ml_cfg
from ml.pdf_render import pdf_bytes_to_image, resize_for_cnn

FIRST_NAMES = [
    "Ananya", "Rohit", "Sneha", "Arjun", "Priya", "Karthik", "Divya", "Vikram",
    "Meera", "Siddharth", "Kavya", "Nikhil", "Pooja", "Rahul", "Ishita", "Aditya",
    "Neha", "Varun", "Riya", "Manish", "Tanvi", "Suresh", "Aarti", "Deepak",
]
LAST_NAMES = [
    "Rao", "Kumar", "Patil", "Mehta", "Sharma", "Nair", "Reddy", "Joshi",
    "Iyer", "Kulkarni", "Verma", "Singh", "Bhat", "Desai", "Menon", "Gupta",
]
COURSES = [
    "B.E. Artificial Intelligence and Machine Learning",
    "B.E. Computer Science and Engineering",
    "B.E. Information Science and Engineering",
    "B.E. Electronics and Communication",
    "B.E. Data Science",
    "B.E. Cyber Security",
]
GRADES = [
    "First Class with Distinction",
    "First Class",
    "Second Class",
    "Distinction with Honours",
]
TAMPER_TYPES = [
    "grade_override",
    "name_splice",
    "copy_paste_patch",
    "blur_smudge",
    "noise_injection",
    "border_or_stamp_alter",
]


def _render_certificate_pdf(cert_id: str, name: str, course: str, year: int, grade: str,
                            institution: str = "NHCE Institute of Technology",
                            header_hex: str = "#0a1930", border_hex: str = "#1e6fff") -> bytes:
    """Render a synthetic certificate PDF matching SecureDocVerify's layout."""
    buf = io.BytesIO()
    w, h = landscape(A4)
    c = canvas.Canvas(buf, pagesize=(w, h), invariant=1)
    c.setFillColor(colors.HexColor(header_hex))
    c.rect(0, h - 90, w, 90, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 26)
    c.drawCentredString(w / 2, h - 55, institution.upper())
    c.setStrokeColor(colors.HexColor(border_hex))
    c.setLineWidth(4)
    c.rect(25, 25, w - 50, h - 50)
    c.setFillColor(colors.HexColor("#0a1930"))
    c.setFont("Helvetica-Bold", 34)
    c.drawCentredString(w / 2, h - 160, "CERTIFICATE OF COMPLETION")
    c.setFont("Helvetica", 16)
    c.drawCentredString(w / 2, h - 210, "This is to certify that")
    c.setFillColor(colors.HexColor(border_hex))
    c.setFont("Helvetica-Bold", 30)
    c.drawCentredString(w / 2, h - 255, name)
    c.setFillColor(colors.HexColor("#0a1930"))
    c.setFont("Helvetica", 16)
    c.drawCentredString(w / 2, h - 295, "has successfully completed the degree of")
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(w / 2, h - 330, course)
    c.setFont("Helvetica", 16)
    c.drawCentredString(w / 2, h - 365, f"in the year {year} with {grade}")
    c.setFont("Helvetica", 12)
    c.setFillColor(colors.HexColor("#555555"))
    c.drawString(60, 60, f"Certificate ID: {cert_id}")
    c.drawRightString(w - 60, 60, "Principal / Registrar")
    c.save()
    return buf.getvalue()


def _apply_mild_scan_variation(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply mild natural brightness/contrast jitter so authentic docs aren't identical."""
    if rng.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.95, 1.04))
    if rng.random() < 0.6:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.95, 1.06))
    if rng.random() < 0.35:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(82, 95))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def _apply_tamper(img: Image.Image, tamper_type: str, rng: random.Random,
                  np_rng: np.random.Generator) -> Image.Image:
    """Inject realistic visual forgery artifacts onto a rendered certificate image."""
    out = img.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()

    if tamper_type == "grade_override":
        x1, y1 = int(w * rng.uniform(0.32, 0.48)), int(h * rng.uniform(0.57, 0.64))
        x2, y2 = int(w * rng.uniform(0.68, 0.80)), int(h * rng.uniform(0.66, 0.72))
        fill = rng.choice([(245, 245, 240), (255, 255, 255), (238, 240, 245)])
        draw.rectangle([x1, y1, x2, y2], fill=fill, outline=(210, 210, 210), width=1)
        draw.text((x1 + 6, y1 + 4), rng.choice(["Gold Medal", "99.8% DIST", "First Class*"]),
                  fill=rng.choice([(15, 25, 45), (0, 0, 0), (140, 15, 15)]), font=font)

    elif tamper_type == "name_splice":
        x1, y1 = int(w * rng.uniform(0.24, 0.34)), int(h * rng.uniform(0.36, 0.41))
        x2, y2 = int(w * rng.uniform(0.66, 0.78)), int(h * rng.uniform(0.45, 0.50))
        fill = rng.choice([(252, 252, 248), (242, 245, 250), (255, 255, 255)])
        draw.rectangle([x1, y1, x2, y2], fill=fill)
        draw.text((x1 + 8, y1 + 4), rng.choice(["FORGED NAME", "R. VERMA", "A. KUMAR"]),
                  fill=rng.choice([(20, 90, 210), (0, 40, 120), (30, 30, 30)]), font=font)

    elif tamper_type == "copy_paste_patch":
        pw, ph = int(w * rng.uniform(0.14, 0.28)), int(h * rng.uniform(0.08, 0.16))
        sx, sy = rng.randint(0, w - pw), rng.randint(int(h * 0.2), h - ph)
        dx, dy = rng.randint(0, w - pw), rng.randint(int(h * 0.2), h - ph)
        patch = out.crop((sx, sy, sx + pw, sy + ph)).filter(ImageFilter.GaussianBlur(0.6))
        out.paste(patch, (dx, dy))
        draw.rectangle([dx, dy, dx + pw, dy + ph], outline=(180, 180, 180), width=1)

    elif tamper_type == "blur_smudge":
        x1, y1 = int(w * rng.uniform(0.15, 0.50)), int(h * rng.uniform(0.28, 0.65))
        x2, y2 = min(w, x1 + int(w * rng.uniform(0.22, 0.40))), min(h, y1 + int(h * rng.uniform(0.10, 0.20)))
        region = out.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.0, 4.5)))
        out.paste(region, (x1, y1))

    elif tamper_type == "noise_injection":
        arr = np.array(out, dtype=np.int16)
        x1, y1 = int(w * rng.uniform(0.10, 0.55)), int(h * rng.uniform(0.25, 0.65))
        x2, y2 = min(w, x1 + int(w * rng.uniform(0.20, 0.38))), min(h, y1 + int(h * rng.uniform(0.12, 0.22)))
        noise = np_rng.integers(-55, 56, size=(y2 - y1, x2 - x1, 3))
        arr[y1:y2, x1:x2] = np.clip(arr[y1:y2, x1:x2] + noise, 0, 255)
        out = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    else:  # border_or_stamp_alter
        if rng.random() < 0.5:
            # Altered header tint strip or overwritten corner seal
            sx = rng.choice([8, w - int(w * 0.28)])
            sy = rng.choice([int(h * 0.72), int(h * 0.04)])
            draw.ellipse([sx, sy, sx + int(w * 0.20), sy + int(h * 0.16)],
                         fill=rng.choice([(190, 35, 35), (220, 140, 25), (30, 120, 80)]),
                         outline=(80, 10, 10), width=2)
        else:
            # Partial whiteout / broken border segment
            bx = rng.randint(int(w * 0.1), int(w * 0.6))
            draw.rectangle([bx, 0, bx + int(w * 0.28), int(h * 0.12)], fill=(235, 238, 244))

    # Re-compress tampered copy slightly harder (common post-edit artifact)
    if rng.random() < 0.7:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(55, 80))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


def extract_image_features(img: Image.Image) -> dict:
    """Compute lightweight tabular summary features for EDA (ANOVA / PCA)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    hist, _ = np.histogram(gray, bins=32, range=(0.0, 1.0), density=False)
    probs = hist / max(hist.sum(), 1)
    entropy = float(-sum(p * math.log2(p) for p in probs if p > 0))
    return {
        "mean_intensity": round(float(gray.mean()), 5),
        "std_intensity": round(float(gray.std()), 5),
        "red_mean": round(float(arr[:, :, 0].mean()), 5),
        "green_mean": round(float(arr[:, :, 1].mean()), 5),
        "blue_mean": round(float(arr[:, :, 2].mean()), 5),
        "edge_density": round(float((gx + gy) / 2.0), 5),
        "entropy": round(entropy, 5),
    }


def _assign_splits(n_per_class: int, rng: random.Random):
    """Deterministic 70 / 15 / 15 split indices."""
    n_train = int(round(n_per_class * 0.70))
    n_val = int(round(n_per_class * 0.15))
    n_test = n_per_class - n_train - n_val
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    rng.shuffle(labels)
    return labels


def generate_dataset(total: int = 1200, seed: int = ml_cfg.RANDOM_SEED,
                     save_sample_pdfs: int = 10) -> str:
    if total < 1000:
        raise ValueError("Dataset must contain at least 1,000 instances per MLOps rubric.")
    n_per_class = total // 2
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    os.makedirs(ml_cfg.IMAGES_DIR, exist_ok=True)
    os.makedirs(ml_cfg.PDF_DIR, exist_ok=True)

    auth_splits = _assign_splits(n_per_class, rng)
    tamp_splits = _assign_splits(n_per_class, rng)
    rows = []

    # Base pool of authentic certificates rendered via ReportLab + pypdfium2
    for i in range(n_per_class):
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        course = rng.choice(COURSES)
        year = rng.randint(2019, 2026)
        grade = rng.choice(GRADES)
        cert_id = f"SYN-{year}-{i + 1:04d}"

        pdf_bytes = _render_certificate_pdf(cert_id, name, course, year, grade)
        if i < save_sample_pdfs:
            with open(os.path.join(ml_cfg.PDF_DIR, f"{cert_id}.pdf"), "wb") as f:
                f.write(pdf_bytes)

        base_img = resize_for_cnn(pdf_bytes_to_image(pdf_bytes, scale=0.6))

        # Authentic sample
        auth_img = _apply_mild_scan_variation(base_img, rng)
        auth_name = f"auth_{i + 1:04d}.png"
        auth_path = os.path.join(ml_cfg.IMAGES_DIR, auth_name)
        auth_img.save(auth_path, format="PNG")
        feats = extract_image_features(auth_img)
        rows.append({
            "filename": auth_name,
            "cert_id": cert_id,
            "label": "AUTHENTIC",
            "label_idx": 0,
            "tamper_type": "none",
            "split": auth_splits[i],
            "file_size_bytes": os.path.getsize(auth_path),
            **feats,
        })

        # Tampered sample
        t_type = TAMPER_TYPES[i % len(TAMPER_TYPES)]
        tamp_img = _apply_tamper(base_img, t_type, rng, np_rng)
        tamp_name = f"tamp_{i + 1:04d}.png"
        tamp_path = os.path.join(ml_cfg.IMAGES_DIR, tamp_name)
        tamp_img.save(tamp_path, format="PNG")
        t_feats = extract_image_features(tamp_img)
        rows.append({
            "filename": tamp_name,
            "cert_id": cert_id,
            "label": "TAMPERED",
            "label_idx": 1,
            "tamper_type": t_type,
            "split": tamp_splits[i],
            "file_size_bytes": os.path.getsize(tamp_path),
            **t_feats,
        })

    rng.shuffle(rows)
    os.makedirs(ml_cfg.DATA_DIR, exist_ok=True)
    fieldnames = [
        "filename", "cert_id", "label", "label_idx", "tamper_type", "split",
        "file_size_bytes", "mean_intensity", "std_intensity",
        "red_mean", "green_mean", "blue_mean", "edge_density", "entropy",
    ]
    with open(ml_cfg.MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} images ({n_per_class} AUTHENTIC, {n_per_class} TAMPERED)")
    print(f"Manifest saved to: {ml_cfg.MANIFEST_PATH}")
    return ml_cfg.MANIFEST_PATH


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic certificate CNN dataset.")
    parser.add_argument("--total", type=int, default=1200, help="Total images (even, >=1000).")
    parser.add_argument("--seed", type=int, default=ml_cfg.RANDOM_SEED, help="Random seed.")
    args = parser.parse_args()
    generate_dataset(total=args.total, seed=args.seed)


if __name__ == "__main__":
    main()
