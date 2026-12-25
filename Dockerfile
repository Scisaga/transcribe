ARG RUNTIME_IMAGE=python:3.12.12-slim-bookworm
FROM ${RUNTIME_IMAGE} AS runtime
ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/models HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
WORKDIR /app
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" --retries 5 --timeout 120 -r requirements.txt \
    && python -m pip check
FROM runtime
COPY *.py ./
COPY prompts /app/prompts
COPY static /app/static
EXPOSE 12301
CMD ["python", "server.py"]
