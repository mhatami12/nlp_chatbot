# --- 1. frontend: build the React app into static/ ------------------------------------------
FROM node:22-slim AS frontend
WORKDIR /build/rag-chat-ui
COPY rag-chat-ui/package.json rag-chat-ui/package-lock.json ./
RUN npm ci
COPY rag-chat-ui/ ./
# vite.config.js writes the build to ../static, i.e. /build/static
RUN npm run build

# --- 2. backend ------------------------------------------------------------------------------
FROM python:3.12-slim
# torch build: CPU-only by default; docker-compose.gpu.yml sets a CUDA build for the GPU server
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --index-url "$TORCH_INDEX" \
        "torch==$(grep -i '^torch==' requirements.txt | cut -d= -f3)" \
 && pip install -r requirements.txt \
 && python -c "import numpy, spacy; spacy.load('en_core_web_sm'); print('numpy', numpy.__version__, 'spacy', spacy.__version__)"

COPY main.py data_sources.yaml ./
COPY src ./src
COPY --from=frontend /build/static ./static

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
