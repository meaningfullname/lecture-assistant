"""Тесты API и поиска. Gemini подменяется заглушкой — тесты не тратят квоту и работают без ключа.

Запуск:  python -m pytest -q
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import config, main
from app.llm import LLMError
from app.retriever import Retriever


class FakeLLM:
    """Заглушка Gemini: отвечает по первому найденному слайду."""

    def __init__(self, enabled=True, fail=False, found=True):
        self.enabled, self.fail, self.found = enabled, fail, found
        self.active_model = "fake-gemini" if enabled else None

    def answer(self, question, hits):
        if self.fail:
            raise LLMError("квота исчерпана")
        return {"answer": f"Ответ про {hits[0].chunk['title']}", "found": self.found,
                "sources": [1, 2] if self.found else [], "llm_ms": 5}

    def quiz(self, chunks):
        return {"question": "Вопрос?", "options": ["a", "b", "c", "d"], "correct_index": 2, "explanation": "..."}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "requests.jsonl")
    monkeypatch.setattr(config, "CACHE_FILE", tmp_path / "answer_cache.json")
    with TestClient(main.app) as c:
        main.state["llm"] = FakeLLM()
        main.state.pop("cache", None)
        yield c


@pytest.fixture(scope="module")
def retriever():
    return Retriever.from_file(config.CHUNKS_FILE)


# ---------- поиск ----------
@pytest.mark.parametrize("question, lecture", [
    ("Чем LoRA отличается от QLoRA?", "LoRA и QLoRA"),
    ("Зачем нужна дистилляция знаний?", "Дистилляция знаний в LLM"),
    ("Что такое параллелизм по данным?", "Распределённое обучение нейросетей"),
    ("Сколько памяти занимает 7B модель в FP16?", "Quantization и Pruning"),
    ("Как работает self-attention?", "Hugging Face Transformers"),
])
def test_retriever_finds_right_lecture(retriever, question, lecture):
    assert retriever.search(question, 1)[0].chunk["lecture"] == lecture


@pytest.mark.parametrize("question, lecture", [
    ("чем лора от кулоры отличается", "LoRA и QLoRA"),
    ("квантизация", "Quantization и Pruning"),
    ("как токенайзер работает", "Hugging Face Transformers"),
    ("обучение на нескольких видюхах", "Распределённое обучение нейросетей"),
    ("ф1 метрика это че", "Архитектура классификации текста"),
])
def test_retriever_handles_sloppy_questions(retriever, question, lecture):
    """Термины русскими буквами и разговорные формулировки — нужная лекция в top-3."""
    assert lecture in [h.chunk["lecture"] for h in retriever.search(question, 3)]


def test_retriever_gibberish_has_low_score(retriever):
    assert retriever.search("ъъъ щщщ zzqx", 1)[0].score < config.MIN_SCORE


# ---------- API ----------
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["index_slides"] > 100


def test_ask_returns_answer_with_sources(client):
    r = client.post("/api/ask", json={"question": "Что такое QLoRA?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "gemini" and body["found"] is True
    assert len(body["sources"]) == 2
    assert body["sources"][0]["lecture"] == "LoRA и QLoRA"
    assert body["latency_ms"] >= 0 and body["model"] == "fake-gemini"


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {}])
def test_ask_rejects_bad_input(client, payload):
    assert client.post("/api/ask", json=payload).status_code == 422


def test_ask_no_match_skips_llm(client):
    main.state["llm"] = FakeLLM(fail=True)  # если бы LLM вызвался — был бы fallback
    body = client.post("/api/ask", json={"question": "ъъъ щщщ zzqx"}).json()
    assert body["mode"] == "no_match" and body["found"] is False and body["sources"] == []


def test_ask_llm_says_not_found(client):
    main.state["llm"] = FakeLLM(found=False)
    body = client.post("/api/ask", json={"question": "Какая погода в Астане?"}).json()
    assert body["found"] is False and body["sources"] == []


def test_ask_fallback_when_llm_fails(client):
    main.state["llm"] = FakeLLM(fail=True)
    body = client.post("/api/ask", json={"question": "Что такое QLoRA?"}).json()
    assert body["mode"] == "fallback" and body["warning"]
    assert body["sources"]


def test_ask_fallback_without_key(client):
    main.state["llm"] = FakeLLM(enabled=False)
    body = client.post("/api/ask", json={"question": "Что такое QLoRA?"}).json()
    assert body["mode"] == "fallback" and "ключа" in body["warning"]


def test_repeated_question_served_from_cache(client):
    first = client.post("/api/ask", json={"question": "Что такое QLoRA?"}).json()
    main.state["llm"] = FakeLLM(fail=True)  # второй раз LLM не должен вызываться
    second = client.post("/api/ask", json={"question": "  что такое   QLoRA? "}).json()
    assert first["cached"] is False and second["cached"] is True
    assert second["answer"] == first["answer"] and second["mode"] == "gemini"


def test_cache_survives_restart(client):
    client.post("/api/ask", json={"question": "Что такое QLoRA?"})
    assert config.CACHE_FILE.exists()
    reloaded = main.load_cache()  # как при новом запуске сервера
    assert any(k.startswith("что такое qlora?") for k in reloaded)


def test_quiz(client):
    r = client.post("/api/quiz", json={"lecture": "LoRA и QLoRA"})
    assert r.status_code == 200
    q = r.json()
    assert len(q["options"]) == 4 and q["lecture"] == "LoRA и QLoRA"


def test_quiz_unknown_lecture(client):
    assert client.post("/api/quiz", json={"lecture": "Нет такой"}).status_code == 404


def test_quiz_without_key(client):
    main.state["llm"] = FakeLLM(enabled=False)
    assert client.post("/api/quiz", json={}).status_code == 503


def test_metrics_count_requests(client):
    client.post("/api/ask", json={"question": "Что такое QLoRA?"})
    client.post("/api/ask", json={"question": "ъъъ щщщ zzqx"})
    m = client.get("/api/metrics").json()
    assert m["questions"] == 2
    assert m["not_found_rate"] == 0.5
    assert m["latency_ms"]["avg"] is not None


def test_model_info_has_pinned_version(client):
    info = client.get("/api/model-info").json()
    assert info["llm"]["model"] == config.GEMINI_MODEL
    assert info["llm"]["temperature"] == config.TEMPERATURE
    assert info["retriever"]["index_slides"] > 100


def test_site_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Lecture Assistant" in r.text
