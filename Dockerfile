# -------------------------------------------------------------------
# Dockerfile for the Classically Punk Streamlit dashboard.
#
# Designed for Hugging Face Spaces (Docker SDK) but works anywhere.
# Uses a slim Python image and only installs dashboard dependencies
# (no torch, librosa, or audio processing libs needed).
#
# Build:  docker build -t classically-punk .
# Run:    docker run -p 7860:7860 classically-punk
# -------------------------------------------------------------------

FROM python:3.11-slim

# -- HF Spaces expects the app on port 7860 --------------------------
EXPOSE 7860

# -- OS-level deps (none needed for dashboard) -----------------------
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# -- Non-root user (HF Spaces requirement) ---------------------------
RUN useradd -m -u 1000 appuser

# -- Working directory ------------------------------------------------
WORKDIR /app

# -- Install Python deps first (cache-friendly layer) ----------------
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# -- Copy application code and data ----------------------------------
COPY app.py .
COPY .streamlit/ .streamlit/
COPY data_samples/ data_samples/
COPY outputs/ outputs/

# -- Switch to non-root user ------------------------------------------
USER appuser

# -- Health check (optional, nice for monitoring) ----------------------
HEALTHCHECK CMD python -c "import requests; requests.get('http://localhost:7860/_stcore/health')" || exit 1

# -- Launch Streamlit on the HF Spaces port ---------------------------
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
