"""Проверка ключа Gemini: какие модели доступны и отвечает ли основная. Ключ не печатается."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from google import genai  # noqa: E402

from app import config  # noqa: E402

key = config.GEMINI_API_KEY
print("Ключ в .env:", "есть" if key else "НЕТ", f"(длина {len(key)})" if key else "")
if not key:
    sys.exit(1)
client = genai.Client(api_key=key)
try:
    names = [m.name.removeprefix("models/") for m in client.models.list()]
    flash = sorted(n for n in names if "flash" in n and "image" not in n and "tts" not in n and "audio" not in n)
    print("Доступно моделей:", len(names), "| flash:", ", ".join(flash[:20]))
except Exception as e:  # noqa: BLE001
    print("Список моделей недоступен:", str(e)[:300])
for model in [config.GEMINI_MODEL, *config.GEMINI_FALLBACK_MODELS]:
    try:
        r = client.models.generate_content(model=model, contents="Ответь одним словом: столица Казахстана?")
        print(f"{model}: OK -> {r.text.strip()[:60]}")
    except Exception as e:  # noqa: BLE001
        print(f"{model}: ОШИБКА -> {str(e)[:300]}")
