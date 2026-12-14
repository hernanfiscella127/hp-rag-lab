FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 CACHE_DIR=/cache

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY hp_rag hp_rag
COPY datos datos
COPY scripts scripts

RUN useradd --uid 1000 rag && mkdir /cache && chown rag /cache
USER rag
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/salud', timeout=4)"
CMD ["uvicorn", "hp_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
