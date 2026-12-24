"""Render PDF certificate bytes/files into normalized RGB PIL images using pypdfium2."""
import io
from PIL import Image

from ml import config as ml_cfg


def pdf_bytes_to_image(pdf_bytes: bytes, scale: float = 1.0) -> Image.Image:
    """Render page 1 of a PDF into an RGB PIL Image.

    Uses pypdfium2 (no system Poppler dependency required on Windows or Linux).
    """
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(io.BytesIO(pdf_bytes))
    try:
        if len(doc) == 0:
            raise ValueError("PDF contains no pages.")
        page = doc[0]
        try:
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil().convert("RGB")
        finally:
            page.close()
        return pil_image
    finally:
        doc.close()


def pdf_file_to_image(path: str, scale: float = 1.0) -> Image.Image:
    with open(path, "rb") as f:
        return pdf_bytes_to_image(f.read(), scale=scale)


def resize_for_cnn(img: Image.Image, size=ml_cfg.IMG_SIZE) -> Image.Image:
    """Resize RGB image deterministically for CNN input."""
    return img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
