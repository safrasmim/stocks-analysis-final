FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=Asia/Riyadh
WORKDIR /app/backend

RUN apt-get update && apt-get install -y --no-install-recommends tzdata git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-core.txt .
RUN pip install --no-cache-dir -r requirements-core.txt

COPY . .
RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/production/health').status==200 else 1)"
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
