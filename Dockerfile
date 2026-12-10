FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install uv (fast resolver/installer).
RUN pip install --no-cache-dir uv

# Install dependencies from the lockfile first (better layer caching).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

# App code.
COPY . .

# Interactive chatbot REPL (reads questions from stdin, prints answers).
CMD ["python", "cli.py"]
