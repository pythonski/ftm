# syntax=docker/dockerfile:1
FROM python:3.10-slim

# Avoid interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive

# System deps for scientific Python
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gfortran \
    libopenblas-dev \
    git \
  && rm -rf /var/lib/apt/lists/*

# Working directory
WORKDIR /app

# Copy the entire project first so pip can find the ftm package
COPY . /app

# Install Python deps and runtime
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir . \
 && pip install --no-cache-dir flask flask-cors gunicorn plotly

# Expose HTTP port
EXPOSE 8000

# Default command: Gunicorn serving the Flask app
CMD ["gunicorn", "-w", "2", "-k", "gthread", "-b", "0.0.0.0:8000", "ftm.api.app:app"] 