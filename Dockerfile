# ============================================================
# Document Duplication Detector — Docker Image
# ============================================================
# Build:  docker build -t doc-dup-detector .
# Run:    docker run -p 8501:8501 doc-dup-detector
# ============================================================

# ── Stage 1: Builder ─────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ─────────────────────────────────────────
FROM python:3.12-slim

LABEL description="Document Duplication Detector"
LABEL version="1.0.0"

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r appuser && useradd -r -g appuser -m appuser

COPY --from=builder /install /usr/local

WORKDIR /app

COPY config.py app.py generate_samples.py ./
COPY modules/ ./modules/
COPY data/ ./data/

RUN python generate_samples.py && \
    mkdir -p /app/data/outputs && \
    chown -R appuser:appuser /app

USER appuser

RUN mkdir -p /home/appuser/.streamlit
RUN printf '[server]\nheadless = true\nport = 8501\naddress = "0.0.0.0"\nmaxUploadSize = 200\n\n[browser]\ngatherUsageStats = false\n' \
    > /home/appuser/.streamlit/config.toml

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py"]
