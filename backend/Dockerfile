FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

# The app finds its data folder relative to the code
# (backend/app/api/services.py -> ../../../data), so we keep that layout.
WORKDIR /srv
COPY backend/ /srv/backend/
COPY data/ /srv/data/

# Editable install keeps the code at /srv/backend, so that relative path still works.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e /srv/backend

# Run as a normal user, not root.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser /srv/data
USER appuser

WORKDIR /srv/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]