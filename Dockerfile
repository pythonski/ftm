# Dockerfile
# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=on \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential tini \
 && rm -rf /var/lib/apt/lists/*

COPY ftm/api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY ftm /app/ftm

# Cloud Run listens on $PORT, default to 8080
ENV PORT=8080 \
    HOST=0.0.0.0 \
    FTM_OVERLAY_CSV=/app/ftm/overlay_plots/combined_overlay_data.csv \
    FTM_UPLOAD_DIR=/app/ftm/uploads

EXPOSE 8080

# Production server, points at ftm.api.server:app
# Use shell form so $PORT is expanded on Cloud Run
CMD ["tini", "--", "sh", "-c", "exec gunicorn -b :${PORT:-8080} -w 2 -k gthread --threads 8 --timeout 180 ftm.api.server:app"]
