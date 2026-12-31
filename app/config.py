"""Настройки системы. Всё можно переопределить в файле .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

APP_VERSION = "1.0.0"

# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# Модель фиксируем точным именем (не "latest"), чтобы ответы были воспроизводимы.
# Flash Lite: у бесплатного ключа 500 запросов/день (у обычных Flash — 20/день)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
# Если основная модель недоступна для ключа — пробуем эти по очереди.
GEMINI_FALLBACK_MODELS = [
    m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS",
              "gemini-2.5-flash,gemini-3.5-flash,gemini-3.7-flash").split(",") if m.strip()
]
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))          # 0 = почти одинаковые ответы
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "2048"))
# не ждём зависшую модель дольше 10 с — лучше быстро перейти к следующей или к запасному режиму
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "10"))
CACHE_SIZE = int(os.getenv("CACHE_SIZE", "500"))  # кэш ответов на одинаковые вопросы

# --- Поиск (retrieval) ---
TOP_K = int(os.getenv("TOP_K", "4"))                 # сколько слайдов отдаём модели
# ниже — считаем, что в лекциях ничего нет (подобран scripts/score_threshold.py:
# все 40 вопросов по теме проходят, 70% вопросов не по теме отсекаются без вызова LLM)
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.09"))

# --- Файлы ---
CHUNKS_FILE = ROOT / "data" / "chunks.json"
LOG_FILE = ROOT / "logs" / "requests.jsonl"
CACHE_FILE = ROOT / "logs" / "answer_cache.json"  # кэш ответов переживает перезапуск сервера
STATIC_DIR = ROOT / "app" / "static"
LECTURES_DIR = ROOT / "data" / "lectures"
EXPERIMENTS_FILE = ROOT / "reports" / "retrieval_results.json"
