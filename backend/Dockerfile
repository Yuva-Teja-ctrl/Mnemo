# Backend image for Mnemo.
# The embedding and re-ranker models download on first run and are cached in the
# HF_HOME volume; mount one in production to avoid re-downloading on each deploy.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Copy source and install. (The package build needs the source tree present.)
COPY pyproject.toml ./
COPY app ./app
COPY evals ./evals
RUN pip install --upgrade pip && pip install .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
