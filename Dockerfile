# ============================================================
# ZATCA X-Ray POC — Production Docker Image
# ============================================================
# Multi-stage build for a lean, secure deployment image.
#
# Build:  docker build -t zatca-xray-poc .
# Run:    docker run -p 8501:8501 zatca-xray-poc
# ============================================================

# ── Stage 1: Builder ─────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build-time OS deps for OpenCV / scikit-image
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ─────────────────────────────────────────
FROM python:3.12-slim

LABEL maintainer="ZATCA Engineering"
LABEL description="AI-powered X-ray scan comparison POC"
LABEL version="1.0.0-POC"

# Runtime OS deps (OpenCV needs libGL + libglib)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1-mesa-glx \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r zatca && useradd -r -g zatca -m zatca

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Set working directory
WORKDIR /app

# Copy application code
COPY config.py app.py generate_samples.py ./
COPY modules/ ./modules/
COPY data/ ./data/
COPY assets/ ./assets/

# Generate sample images so the demo works out of the box
RUN python generate_samples.py

# Create outputs directory and set permissions
RUN mkdir -p /app/data/outputs && \
    chown -R zatca:zatca /app

# Switch to non-root user
USER zatca

# Streamlit config — headless, no browser, disable telemetry
RUN mkdir -p /home/zatca/.streamlit
COPY --chown=zatca:zatca <<EOF /home/zatca/.streamlit/config.toml
[server]
headless = true
port = 8501
address = "0.0.0.0"
enableCORS = false
enableXsrfProtection = false
maxUploadSize = 200

[browser]
gatherUsageStats = false
serverAddress = "0.0.0.0"

[theme]
base = "dark"
EOF

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Launch
ENTRYPOINT ["streamlit", "run", "app.py"]
