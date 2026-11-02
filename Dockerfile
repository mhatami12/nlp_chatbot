# The chatbot app (FastAPI backend + React frontend) for a server WITHOUT a GPU.
# The answers are generated on the vLLM server (CHATBOT_LLM_BACKEND=vllm in .env); this
# image only runs the embedding model and the reranker, on CPU. See docker-compose.yml.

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
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt .
# torch first, from the CPU-only index: the default Linux wheel pulls in the CUDA libraries
# (several GB) that a server without a GPU never uses. requirements.txt then finds the same
# torch version already installed. en_core_web_sm is the spaCy model retrieval.py loads.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch==$(grep -i '^torch==' requirements.txt | cut -d= -f3)" \
 && pip install -r requirements.txt \
 && pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

COPY main.py data_sources.yaml ./
COPY src ./src
COPY --from=frontend /build/static ./static

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
