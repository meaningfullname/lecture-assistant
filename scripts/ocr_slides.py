"""Распознаёт слайды, где текст только на картинках, с помощью Gemini (он понимает изображения).

Результат сохраняется в data/slide_ocr.json и подхватывается scripts/build_index.py.
Нужен GEMINI_API_KEY в .env. Запускается один раз:

    python scripts/ocr_slides.py
    python scripts/build_index.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE_TYPE  # noqa: E402

from app.config import GEMINI_API_KEY, GEMINI_FALLBACK_MODELS, GEMINI_MODEL, LECTURES_DIR, ROOT  # noqa: E402
from scripts.build_index import MIN_CHARS, clean, extract_pptx  # noqa: E402

OUT = ROOT / "data" / "slide_ocr.json"

PROMPT = (
    "Это слайд из лекции по машинному обучению. Перепиши весь текст со слайда (заголовки, "
    "пункты, подписи, код, формулы) как обычный текст, сохраняя смысл и порядок. "
    "Если на слайде схема или диаграмма — кратко опиши её словами. "
    "В конце добавь строку 'Ключевые термины:' с 3–8 терминами на русском и английском. "
    "Не добавляй ничего, чего нет на слайде."
)


def pictures(shapes):
    """Картинки слайда: обычные, в группах и вставленные в заполнитель (placeholder)."""
    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from pictures(sh.shapes)
            continue
        try:
            sh.image  # есть у Picture и у PlaceholderPicture
        except (AttributeError, ValueError):
            continue
        yield sh


def main() -> None:
    if not GEMINI_API_KEY:
        sys.exit("Нет GEMINI_API_KEY в .env")
    client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=120_000))
    result = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    models = [GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]
    lock = threading.Lock()

    # Собираем задания: слайды без текста, но с картинками
    jobs = []
    for path in sorted(LECTURES_DIR.glob("*.pptx")):
        texts = {s["slide"]: s["text"] for s in extract_pptx(path)}
        prs = Presentation(str(path))
        for i, slide in enumerate(prs.slides, start=1):
            if len(texts.get(i, "")) >= MIN_CHARS or str(i) in result.get(path.name, {}):
                continue
            imgs = list(pictures(slide.shapes))
            if imgs:
                parts = [types.Part.from_bytes(data=im.image.blob, mime_type=im.image.content_type)
                         for im in imgs[:4]]
                jobs.append((path.name, i, parts))
    print(f"Слайдов для распознавания: {len(jobs)}", flush=True)

    def run(job):
        name, i, parts = job
        for model in models:
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=model, contents=[*parts, PROMPT],
                        config=types.GenerateContentConfig(temperature=0),
                    )
                    return name, i, clean(resp.text or ""), model
                except Exception as e:  # noqa: BLE001 — повтор/следующая модель
                    print(f"  {name} #{i} {model}: {str(e)[:120]}", flush=True)
                    time.sleep(3)
        return name, i, "", None

    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, (name, i, text, model) in enumerate(pool.map(run, jobs), start=1):
            if text:
                with lock:
                    result.setdefault(name, {})[str(i)] = text
                    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{n}/{len(jobs)}] {'OK ' if text else 'FAIL'} {name} #{i} ({model}): {text[:60]!r}", flush=True)
    print(f"Готово -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
