# Recognize IDV reviewer dashboard.
#   docker build -t recognize-idv .                       (GPU build: CUDA 12.4 torch, about 8 GB)
#   docker build -t recognize-idv:cpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
# Run with docker compose (see docker-compose.yml) or:
#   docker run --gpus all -p 127.0.0.1:8501:8501 -e IDV_SECRET=<random> -v idv-data:/app/data -v idv-cache:/home/app/.cache recognize-idv
# Model weights are not in the image: they are downloaded on first use into the cache volume (the ArcFace weights are
# licensed for non-commercial use only, so they are not redistributed here).
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg/ffprobe: upload validation, audio decoding, re-packing browser recordings. libgomp1: onnxruntime and torch on CPU.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt docker/constraints.txt ./
# torch first from its own index (CUDA or CPU build); the rest pinned to the versions the project was tested with.
# facenet-pytorch goes in without its dependencies, which would replace torch with an old build.
RUN pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url "$TORCH_INDEX" \
 && pip install -r requirements.txt -c constraints.txt \
 && pip install --no-deps -c constraints.txt facenet-pytorch

# faster-whisper (CTranslate2) needs cuBLAS and cuDNN; the CUDA torch wheels install them as nvidia-* packages.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib

# Run as an unprivileged user; data and model caches live in volumes it owns.
RUN useradd --create-home --uid 1000 app && mkdir -p /app/data /app/models /home/app/.cache /home/app/.EasyOCR \
 && chown -R app:app /app /home/app
COPY --chown=app:app idv ./idv
COPY --chown=app:app eval ./eval
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app app.py live_recorder.py ./
USER app
VOLUME ["/app/data", "/app/models", "/home/app/.cache", "/home/app/.EasyOCR"]

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"
# Listens on all interfaces inside the container only; publish it on 127.0.0.1 (as docker-compose.yml does), because
# the dashboard has no TLS and reviewer login is the only access control.
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
