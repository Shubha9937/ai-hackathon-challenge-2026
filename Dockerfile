FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DESK_PRODUCTION_MODE=1 \
    HOME=/home/deskuser

WORKDIR /app

RUN useradd --create-home --home-dir /home/deskuser --shell /bin/bash deskuser \
    && mkdir -p /app/prod_store /app/eval_store/traces /app/eval_store/reports \
       /app/outbox /app/memory_store/artifacts /app/memory_store/customers /app/memory_store/sessions \
       /app/harness_store/sessions /app/harness_store/workdirs /app/workflow_store \
       /app/multi_agent_store /app/security_store /app/sessions /app/data/chroma_db_v2 \
    && chown -R deskuser:deskuser /app /home/deskuser

COPY --chown=deskuser:deskuser requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=deskuser:deskuser config /app/config
COPY --chown=deskuser:deskuser models /app/models
COPY --chown=deskuser:deskuser challenges /app/challenges
COPY --chown=deskuser:deskuser data /app/data
COPY --chown=deskuser:deskuser AGENTS.md /app/AGENTS.md

USER deskuser

# Pre-cache Chroma ONNX embedding weights inside the image for fast Azure startup
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction; DefaultEmbeddingFunction()(['meridian warmup'])"

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"

CMD ["python", "-m", "challenges.ch15_production.desk", "serve", "--host", "0.0.0.0", "--port", "8080"]
