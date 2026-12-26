FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOST=0.0.0.0 \
    APP_PORT=5000

WORKDIR /app

# Install CPU-only PyTorch wheels first to keep the container smaller and faster to build.
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2" "torchvision>=0.17"

COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p instance keys uploads logs models && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

# Initialize DB and RSA keys once before spawning gunicorn workers to avoid startup races.
CMD ["sh", "-c", "python -c 'import database, crypto_utils; database.init_db(); crypto_utils.generate_keys_if_missing()' && exec gunicorn --bind 0.0.0.0:${APP_PORT:-5000} --workers 2 --threads 4 --timeout 120 app:app"]
