FROM python:3.11-slim

WORKDIR /app

# Install system deps for Faiss
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY . .

#预装embedding模型缓存（可选）
ENV SENTENCE_TRANSFORMERS_HOME=/app/models

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
