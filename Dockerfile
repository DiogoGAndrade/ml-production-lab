# Self-contained demo image: installs pinned versions, then downloads the dataset
# (SHA-256 pinned in configs/data.toml) and trains the first model at build time,
# so the artifact is always loaded by the same library versions that wrote it.
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLPL_ROOT=/app
WORKDIR /app

COPY requirements.lock ./
RUN pip install -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-deps . \
    && useradd --create-home app \
    && mkdir -p data artifacts \
    && chown app:app data artifacts

USER app
RUN python -m ml_production_lab bootstrap

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/ready', timeout=4)"]
# Listens on all interfaces inside the container only; publish it on 127.0.0.1.
CMD ["python", "-m", "ml_production_lab", "serve", "--host", "0.0.0.0", "--port", "8000"]
