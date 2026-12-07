FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KMLOPS_ROOT=/app \
    KMLOPS_SAMPLE_DIR=/app/sample_data/coco_mini

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY backend/app /app/app
COPY sample_data /app/sample_data

EXPOSE 47121
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "47121"]
