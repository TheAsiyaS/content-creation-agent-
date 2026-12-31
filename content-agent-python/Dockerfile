# Small, reproducible image for the agent + API.
FROM python:3.12-slim

# Don't write .pyc files; flush logs immediately (so `docker logs` is live).
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Install dependencies first: Docker caches this layer, so code changes
# don't trigger a full reinstall.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY evals ./evals

# Run as a non-root user (basic container security).
RUN useradd -m agent && mkdir -p /app/data && chown -R agent /app
USER agent

# Memory (SQLite) and the outbox live here. Mount a volume so they survive restarts.
VOLUME ["/app/data"]
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# The API also starts the daily scheduler, so one container does everything.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
