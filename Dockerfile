# PageCite REST API (api.py). Run with:
#   docker build -t pagecite-api .
#   docker run -p 8000:8000 -e GEMINI_API_KEY=your-key pagecite-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY rag.py providers.py api.py ./

# Don't run the server as root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
