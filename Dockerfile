# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=on \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps (if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY ftm/api/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# Copy application code and data
COPY ftm /app/ftm

# Ensure uploads dir exists
RUN mkdir -p /app/ftm/uploads

# Expose port
EXPOSE 5000

ENV HOST=0.0.0.0 \
    PORT=5000 \
    FTM_OVERLAY_CSV=/app/ftm/overlay_plots/combined_overlay_data.csv \
    FTM_UPLOAD_DIR=/app/ftm/uploads

CMD ["python", "/app/ftm/api/server.py"] 