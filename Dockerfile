# Для деплоя на Hugging Face Spaces (Docker, бесплатный CPU) или любой другой хостинг.
# GEMINI_API_KEY задаётся как секрет в настройках Space, а не в коде.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/chunks.json ./data/chunks.json
COPY reports ./reports

# HF Spaces запускает контейнер не от root — даём права на папку логов
RUN mkdir -p logs && chmod 777 logs

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
