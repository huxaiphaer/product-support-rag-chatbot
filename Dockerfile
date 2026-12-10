FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install uv (fast installer), then dependencies.
RUN pip install --no-cache-dir uv

COPY requirements.txt ./
RUN uv pip install --system -r requirements.txt

# App code.
COPY . .

# Interactive chatbot REPL (reads questions from stdin, prints answers).
CMD ["python", "cli.py"]
