# MaintiDoc Astro — image applicative (Gradio + agents). Le modèle tourne dans le conteneur « ollama ».
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m maintidoc && chown -R maintidoc /app
USER maintidoc
ENV MAINTIDOC_WORK_DIR=/data/travail MAINTIDOC_QDRANT_PATH=/data/travail/index/qdrant_storage \
    MAINTIDOC_SECURITY_DB=/data/bases/security.db MAINTIDOC_MCP_DB=/data/bases/astro_services.db \
    MAINTIDOC_MCP_URL=http://mcp:8765/mcp OLLAMA_HOST=http://ollama:11434 GRADIO_SERVER_NAME=0.0.0.0
EXPOSE 7860
CMD ["python", "serve.py"]
