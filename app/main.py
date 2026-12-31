"""FastAPI-сервер ассистента по лекциям.

Запуск:  uvicorn app.main:app --reload    → http://localhost:8000
Документация API (Swagger): http://localhost:8000/docs
"""
from __future__ import annotations

import json
import logging
import random
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app import config
from app.llm import NOT_FOUND, GeminiLLM, LLMError
from app.monitoring import Monitor
from app.retriever import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модели и индекс загружаются один раз при старте сервера
    state["retriever"] = Retriever.from_file(config.CHUNKS_FILE)
    state["llm"] = GeminiLLM()
    state["monitor"] = Monitor(config.LOG_FILE)
    state["cache"] = load_cache()
    state["index_built"] = datetime.fromtimestamp(config.CHUNKS_FILE.stat().st_mtime, timezone.utc).isoformat()
    log.info("Индекс: %d слайдов. Gemini: %s", len(state["retriever"].chunks),
             "включён" if state["llm"].enabled else "НЕТ КЛЮЧА — режим без LLM")
    yield


app = FastAPI(
    title="Lecture Assistant API",
    description="RAG-ассистент по лекциям курса AI Essentials: поиск по слайдам (TF-IDF) + ответ Gemini.",
    version=config.APP_VERSION,
    lifespan=lifespan,
)


# ---------- схемы запросов и ответов ----------
class AskRequest(BaseModel):
    question: str = Field(..., max_length=1000, examples=["Чем LoRA отличается от QLoRA?"])
    top_k: int = Field(config.TOP_K, ge=1, le=8)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Вопрос не должен быть пустым")
        return v


class Source(BaseModel):
    n: int
    lecture: str
    slide: int
    title: str
    excerpt: str
    score: float


class AskResponse(BaseModel):
    answer: str
    found: bool
    mode: str            # "gemini" | "fallback" | "no_match"
    sources: list[Source]
    model: str | None
    latency_ms: int
    retrieval_ms: int
    llm_ms: int | None = None
    warning: str | None = None
    cached: bool = False


class QuizRequest(BaseModel):
    lecture: str | None = None


def load_cache() -> OrderedDict:
    """Кэш ответов с диска: прогретые перед защитой ответы переживают перезапуск."""
    cache: OrderedDict = OrderedDict()
    try:
        data = json.loads(config.CACHE_FILE.read_text(encoding="utf-8"))
        for key, value in data.items():
            cache[key] = AskResponse(**value)
    except (FileNotFoundError, ValueError, TypeError):
        pass
    return cache


def save_cache(cache: OrderedDict) -> None:
    try:
        config.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        config.CACHE_FILE.write_text(
            json.dumps({k: v.model_dump() for k, v in cache.items()}, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        log.warning("Не удалось сохранить кэш: %s", e)


def excerpt(text: str, n: int = 280) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def to_source(n: int, hit) -> Source:
    c = hit.chunk
    return Source(n=n, lecture=c["lecture"], slide=c["slide"], title=c["title"],
                  excerpt=excerpt(c["text"]), score=round(hit.score, 3))


# ---------- API ----------
@app.post("/api/ask", response_model=AskResponse, tags=["assistant"])
def ask(req: AskRequest):
    retriever: Retriever = state["retriever"]
    llm: GeminiLLM = state["llm"]
    t0 = time.perf_counter()
    hits = retriever.search(req.question, req.top_k)
    retrieval_ms = round((time.perf_counter() - t0) * 1000)
    top_lecture = hits[0].chunk["lecture"] if hits else None

    def done(resp: AskResponse) -> AskResponse:
        state["monitor"].record(endpoint="ask", question=req.question[:200], status="ok", found=resp.found,
                                mode=resp.mode, latency_ms=resp.latency_ms, retrieval_ms=retrieval_ms,
                                llm_ms=resp.llm_ms, top_lecture=top_lecture if resp.found else None,
                                top_score=round(hits[0].score, 3) if hits else None, cached=resp.cached)
        return resp

    elapsed = lambda: round((time.perf_counter() - t0) * 1000)  # noqa: E731

    # 0) Кэш: при temperature=0 ответ на тот же вопрос не меняется — не тратим квоту Gemini
    cache: OrderedDict = state.setdefault("cache", OrderedDict())
    key = f"{' '.join(req.question.lower().split())}||{req.top_k}"
    if key in cache:
        cache.move_to_end(key)
        hit = cache[key].model_copy(update={"cached": True, "latency_ms": elapsed(),
                                            "retrieval_ms": retrieval_ms, "llm_ms": None})
        return done(hit)

    # 1) Поиск ничего похожего не нашёл — не тратим запрос к LLM
    if not hits or hits[0].score < config.MIN_SCORE:
        return done(AskResponse(answer=NOT_FOUND, found=False, mode="no_match", sources=[],
                                model=None, latency_ms=elapsed(), retrieval_ms=retrieval_ms))

    # 2) Обычный путь: Gemini отвечает по найденным слайдам
    if llm.enabled:
        try:
            out = llm.answer(req.question, hits)
            used = [n for n in out["sources"] if 1 <= n <= len(hits)]
            if out["found"] and not used:
                used = [1]
            sources = [to_source(n, hits[n - 1]) for n in used] if out["found"] else []
            resp = AskResponse(answer=out["answer"], found=out["found"], mode="gemini",
                               sources=sources, model=llm.active_model, latency_ms=elapsed(),
                               retrieval_ms=retrieval_ms, llm_ms=out["llm_ms"])
            cache[key] = resp
            if len(cache) > config.CACHE_SIZE:
                cache.popitem(last=False)
            save_cache(cache)
            return done(resp)
        except LLMError as e:
            log.error("LLM error: %s", e)
            warning = "Gemini временно недоступен — показаны самые подходящие слайды."
            state["monitor"].record(endpoint="llm", status="error", error=str(e)[:300])
    else:
        warning = "Gemini не подключён (нет ключа) — показаны самые подходящие слайды."

    # 3) Запасной режим: показываем найденные слайды без генерации
    best = hits[0].chunk
    answer = f"**{best['title']}** (лекция «{best['lecture']}», слайд {best['slide']}):\n\n{excerpt(best['text'], 600)}"
    return done(AskResponse(answer=answer, found=True, mode="fallback",
                            sources=[to_source(i, h) for i, h in enumerate(hits, 1)],
                            model=None, latency_ms=elapsed(), retrieval_ms=retrieval_ms, warning=warning))


@app.post("/api/quiz", tags=["assistant"])
def quiz(req: QuizRequest):
    retriever: Retriever = state["retriever"]
    llm: GeminiLLM = state["llm"]
    if not llm.enabled:
        raise HTTPException(503, "Квиз работает только с подключённым Gemini (добавьте GEMINI_API_KEY в .env)")
    lectures = retriever.lectures
    if req.lecture and req.lecture not in lectures:
        raise HTTPException(404, f"Нет лекции «{req.lecture}»")
    lecture = req.lecture or random.choice(lectures)
    chunks = [c for c in retriever.chunks if c["lecture"] == lecture and len(c["text"]) > 80]
    if not chunks:
        raise HTTPException(404, "В этой лекции слишком мало текста для вопроса")
    start = random.randrange(len(chunks))
    window = chunks[start:start + 3] or chunks[-3:]
    t0 = time.perf_counter()
    try:
        q = llm.quiz(window)
    except LLMError as e:
        state["monitor"].record(endpoint="quiz", status="error", error=str(e)[:300])
        raise HTTPException(502, "Не удалось получить вопрос от Gemini, попробуйте ещё раз") from e
    ms = round((time.perf_counter() - t0) * 1000)
    state["monitor"].record(endpoint="quiz", status="ok", latency_ms=ms, top_lecture=lecture)
    return {**q, "lecture": lecture, "slides": [c["slide"] for c in window], "latency_ms": ms}


@app.get("/api/lectures", tags=["info"])
def lectures():
    r: Retriever = state["retriever"]
    return [{"lecture": lec, "slides": sum(1 for c in r.chunks if c["lecture"] == lec)} for lec in r.lectures]


@app.get("/api/health", tags=["monitoring"])
def health():
    r: Retriever | None = state.get("retriever")
    return {"status": "ok" if r else "starting", "index_slides": len(r.chunks) if r else 0,
            "gemini_configured": state["llm"].enabled, "active_model": state["llm"].active_model,
            "version": config.APP_VERSION}


@app.get("/api/metrics", tags=["monitoring"])
def metrics():
    return state["monitor"].summary()


@app.get("/api/model-info", tags=["info"])
def model_info():
    r: Retriever = state["retriever"]
    return {
        "system_version": config.APP_VERSION,
        "llm": {
            "provider": "Google Gemini API",
            "model": config.GEMINI_MODEL,
            "fallback_models": config.GEMINI_FALLBACK_MODELS,
            "active_model": state["llm"].active_model,
            "temperature": config.TEMPERATURE,
            "max_output_tokens": config.MAX_OUTPUT_TOKENS,
            "output_format": "JSON {answer, found, sources}",
        },
        "retriever": {
            "method": "TF-IDF: слова (1–2-граммы) + символьные 3–5-граммы, косинусная близость",
            "preprocessing": "нижний регистр, удаление стоп-слов, словарь терминов RU↔EN",
            "chunking": "1 слайд = 1 фрагмент + название лекции и заголовок слайда",
            "top_k": config.TOP_K,
            "min_score": config.MIN_SCORE,
            "index_slides": len(r.chunks),
            "lectures": len(r.lectures),
            "index_built": state["index_built"],
        },
        "input": {"question": "строка 1–1000 символов", "top_k": "1–8 (необязательно)"},
        "output": {"answer": "краткий ответ", "found": "есть ли ответ в лекциях",
                   "sources": "лекция, слайд, фрагмент, скор", "latency_ms": "время ответа"},
    }


@app.get("/api/experiments", tags=["info"])
def experiments():
    """Результаты scripts/evaluate.py: сравнение конфигураций поиска."""
    if not config.EXPERIMENTS_FILE.exists():
        raise HTTPException(404, "Запустите scripts/evaluate.py")
    return json.loads(config.EXPERIMENTS_FILE.read_text(encoding="utf-8"))


# ---------- сайт ----------
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(config.STATIC_DIR / "index.html")
