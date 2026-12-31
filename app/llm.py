"""Работа с Gemini: ответ на вопрос по найденным слайдам (RAG) и генерация вопросов-квизов.

Настройки, которые делают ответы короткими и стабильными:
  * system_instruction — правила: отвечать кратко и только по слайдам;
  * temperature = 0 — почти одинаковый ответ на один и тот же вопрос;
  * max_output_tokens — ограничение длины;
  * JSON-схема ответа — фиксированный формат {answer, found, sources}.
"""
from __future__ import annotations

import json
import logging
import time

from google import genai
from google.genai import types

from app import config

log = logging.getLogger("llm")

SYSTEM_INSTRUCTION = """Ты — дружелюбный помощник по курсу «AI Essentials». Представь, что ты
одногруппник, который хорошо разобрался в лекциях и объясняет тему другу перед экзаменом.

Как отвечать:
1. Опирайся ТОЛЬКО на переданные фрагменты слайдов. Ничего не добавляй от себя и из общих знаний.
2. Объясняй простыми словами, живым языком, без канцелярита. Сначала суть одной фразой,
   потом 1–3 предложения пояснения. Если помогает — короткий пример или сравнение из слайдов.
3. Сложный термин объясни при первом упоминании. Ключевые термины выделяй **жирным**, код — в `кавычках`.
4. Если просят сравнить — назови главное отличие первым, потом детали (можно списком до 4 пунктов).
5. Отвечай на языке вопроса (по умолчанию — на русском). Вопрос может быть написан с ошибками
   или разговорно — пойми, что имеется в виду, и отвечай по сути.
6. Если во фрагментах ответа нет — поставь found=false и ответь:
   «Хм, в лекциях курса об этом ничего нет. Попробуй спросить по-другому или про тему из курса.»
7. В sources укажи номера фрагментов, которые реально использовал.

Пример:
Вопрос: что такое лора
Ответ: **LoRA** — это способ дообучить большую модель, почти не трогая её саму. Исходные веса
замораживаются, а обучаются только две маленькие матрицы A и B, которые добавляют «поправку» к весам.
За счёт этого обучаемых параметров и нужной памяти становится в разы меньше."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Краткий ответ студенту"},
        "found": {"type": "boolean", "description": "Есть ли ответ во фрагментах"},
        "sources": {"type": "array", "items": {"type": "integer"},
                    "description": "Номера использованных фрагментов"},
    },
    "required": ["answer", "found", "sources"],
}

QUIZ_INSTRUCTION = """Ты помогаешь студенту подготовиться к экзамену: составь ОДИН вопрос
по слайдам лекции с 4 вариантами ответа, из которых ровно один верный.
Вопрос должен проверять понимание идеи, а не номера слайдов или мелкие детали. Формулируй его
просто и по-человечески, как спросил бы преподаватель на устном экзамене.
Неверные варианты делай правдоподобными. Опирайся только на текст слайдов. Пиши по-русски.
В объяснении (1–2 предложения) простыми словами скажи, почему верный вариант верный."""

QUIZ_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "options": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
        "correct_index": {"type": "integer", "description": "Индекс верного варианта, 0–3"},
        "explanation": {"type": "string"},
    },
    "required": ["question", "options", "correct_index", "explanation"],
}

NOT_FOUND = "Хм, в лекциях курса об этом ничего нет. Попробуй спросить по-другому или про тему из курса."


class LLMError(RuntimeError):
    pass


class GeminiLLM:
    def __init__(self, api_key: str = config.GEMINI_API_KEY):
        self.enabled = bool(api_key)
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(config.LLM_TIMEOUT_S * 1000)),
        ) if self.enabled else None
        self.candidates = [config.GEMINI_MODEL, *[m for m in config.GEMINI_FALLBACK_MODELS
                                                  if m != config.GEMINI_MODEL]]
        self.active_model: str | None = None  # модель, которая реально ответила

    # ---- низкоуровневый вызов с перебором моделей ----
    def _generate(self, contents: str, system: str, schema: dict, temperature: float) -> dict:
        if not self.enabled:
            raise LLMError("GEMINI_API_KEY не задан")
        # сначала модель, которая уже отвечала, затем остальные кандидаты
        models = ([self.active_model] if self.active_model else []) + \
                 [m for m in self.candidates if m != self.active_model]
        last_err: Exception | None = None
        for model in models:
            # перегруженную модель (503) пробуем ещё раз через секунду — это обычно временно
            for attempt in range(2):
                try:
                    resp = self.client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system,
                            temperature=temperature,
                            max_output_tokens=config.MAX_OUTPUT_TOKENS,
                            response_mime_type="application/json",
                            response_json_schema=schema,
                        ),
                    )
                    if self.active_model != model:
                        log.info("Gemini: отвечает модель %s", model)
                    self.active_model = model
                    return json.loads(resp.text)
                except json.JSONDecodeError as e:
                    raise LLMError(f"Модель вернула некорректный JSON: {e}") from e
                except Exception as e:  # noqa: BLE001 — сеть, лимиты, перегрузка, формат запроса
                    log.warning("Gemini %s: %s", model, str(e)[:200])
                    last_err = e
                    msg = str(e).lower()
                    if attempt == 0 and any(s in msg for s in ("503", "unavailable", "high demand", "overloaded")):
                        time.sleep(1)
                        continue
                    break  # любая другая ошибка — сразу к следующей модели
        raise LLMError(f"Gemini недоступен: {last_err}")

    # ---- RAG-ответ ----
    @staticmethod
    def build_context(hits) -> str:
        blocks = []
        for n, h in enumerate(hits, start=1):
            c = h.chunk
            blocks.append(f"[{n}] Лекция «{c['lecture']}», слайд {c['slide']} — {c['title']}\n{c['text']}")
        return "\n\n".join(blocks)

    def answer(self, question: str, hits) -> dict:
        prompt = (f"Фрагменты слайдов:\n\n{self.build_context(hits)}\n\n"
                  f"Вопрос студента: {question}")
        t0 = time.perf_counter()
        data = self._generate(prompt, SYSTEM_INSTRUCTION, ANSWER_SCHEMA, config.TEMPERATURE)
        data["llm_ms"] = round((time.perf_counter() - t0) * 1000)
        data["answer"] = str(data.get("answer", "")).strip() or NOT_FOUND
        data["found"] = bool(data.get("found", False))
        data["sources"] = [int(s) for s in data.get("sources", []) if str(s).lstrip("-").isdigit()]
        return data

    # ---- Квиз ----
    def quiz(self, chunks: list[dict]) -> dict:
        ctx = "\n\n".join(f"Слайд {c['slide']} — {c['title']}\n{c['text']}" for c in chunks)
        prompt = f"Лекция «{chunks[0]['lecture']}».\n\n{ctx}"
        # немного случайности, чтобы вопросы не повторялись
        data = self._generate(prompt, QUIZ_INSTRUCTION, QUIZ_SCHEMA, temperature=0.7)
        opts = [str(o) for o in data.get("options", [])][:4]
        idx = int(data.get("correct_index", -1))
        if len(opts) != 4 or not 0 <= idx < 4:
            raise LLMError("Модель вернула вопрос в неверном формате")
        return {"question": str(data["question"]), "options": opts, "correct_index": idx,
                "explanation": str(data.get("explanation", ""))}
