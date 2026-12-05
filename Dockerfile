# Reproducible image: pinned base image + fully pinned dependency closure.
FROM python:3.12.7-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1

WORKDIR /app

# Dependencies first so the layer is cached across code changes.
# --no-deps: install exactly the lockfile, nothing resolved at build time.
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock && pip check

COPY pyproject.toml pytest.ini ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY scripts ./scripts


CMD ["sh", "scripts/run_all.sh"]
