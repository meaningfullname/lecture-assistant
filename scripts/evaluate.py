"""Эксперименты с поиском (retrieval) — для слайда «Experimental results».

Сравниваем конфигурации поиска на 40 вопросах с известными правильными слайдами:
  Hit@1  — правильный слайд стоит первым;
  Hit@3  — правильный слайд в тройке лучших (столько примерно видит Gemini);
  MRR    — средний обратный ранг первого правильного слайда (1.0 = всегда первый);
  Lecture@1 — первый результат хотя бы из нужной лекции.

Запуск:  python scripts/evaluate.py      → reports/retrieval_results.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from app.config import CHUNKS_FILE  # noqa: E402
from app.retriever import Retriever  # noqa: E402

EVAL_FILE = ROOT / "data" / "eval_questions.json"
REPORT = ROOT / "reports" / "retrieval_results.md"

CONFIGS = [
    # (название, параметры Retriever)
    ("1. TF-IDF по словам (baseline)", dict(word_weight=1.0, use_context=False, preprocess=False)),
    ("2. TF-IDF по символьным n-граммам", dict(word_weight=0.0, use_context=False, preprocess=False)),
    ("3. Слова + символы (гибрид)", dict(word_weight=0.5, use_context=False, preprocess=False)),
    ("4. Гибрид + контекст слайда", dict(word_weight=0.5, use_context=True, preprocess=False)),
    ("5. Гибрид + контекст + стоп-слова/словарь (финал)", dict(word_weight=0.5, use_context=True, preprocess=True)),
]


def evaluate(retriever: Retriever, items: list[dict], k: int = 10) -> dict:
    hit1 = hit3 = lec1 = 0
    rr = 0.0
    t0 = time.perf_counter()
    for it in items:
        hits = retriever.search(it["q"], k)
        ranks = [i for i, h in enumerate(hits, 1)
                 if h.chunk["lecture"] == it["lecture"] and h.chunk["slide"] in it["slides"]]
        first = ranks[0] if ranks else None
        hit1 += first == 1
        hit3 += bool(first and first <= 3)
        rr += 1 / first if first else 0
        lec1 += hits[0].chunk["lecture"] == it["lecture"]
    n = len(items)
    return {"Hit@1": hit1 / n, "Hit@3": hit3 / n, "MRR": rr / n, "Lecture@1": lec1 / n,
            "ms_per_query": (time.perf_counter() - t0) * 1000 / n}


def main() -> None:
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    rows = []
    for name, params in CONFIGS:
        res = evaluate(Retriever(chunks, **params), items)
        rows.append((name, res))
        print(f"{name:52s} Hit@1={res['Hit@1']:.2f} Hit@3={res['Hit@3']:.2f} "
              f"MRR={res['MRR']:.3f} Lecture@1={res['Lecture@1']:.2f} {res['ms_per_query']:.1f} мс")

    best = max(rows, key=lambda r: (r[1]["MRR"], r[1]["Hit@3"]))
    lines = [
        "# Эксперименты: качество поиска слайдов",
        "",
        f"Оценочный набор: {len(items)} вопросов по {len({i['lecture'] for i in items})} лекциям "
        "с размеченными правильными слайдами "
        f"(`data/eval_questions.json`). Индекс: {len(chunks)} слайдов.",
        "",
        "| Конфигурация | Hit@1 | Hit@3 | MRR | Lecture@1 | мс/запрос |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in rows:
        mark = " **(выбрана)**" if name == best[0] else ""
        lines.append(f"| {name}{mark} | {r['Hit@1']:.2f} | {r['Hit@3']:.2f} | {r['MRR']:.3f} | "
                     f"{r['Lecture@1']:.2f} | {r['ms_per_query']:.1f} |")
    lines += [
        "",
        "**Метрики:** Hit@k — доля вопросов, где правильный слайд попал в top-k; MRR — средний "
        "обратный ранг первого правильного слайда; Lecture@1 — первый результат из нужной лекции.",
        "",
        f"**Вывод:** лучшая конфигурация — «{best[0]}». Gemini получает top-{4} слайдов, "
        "поэтому важнее всего Hit@3.",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # То же в JSON — показывается на сайте (вкладка «О проекте»)
    REPORT.with_suffix(".json").write_text(json.dumps({
        "questions": len(items), "slides": len(chunks),
        "rows": [{"name": n, "selected": n == best[0], **{k: round(v, 4) for k, v in r.items()}} for n, r in rows],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nОтчёт -> {REPORT}")


if __name__ == "__main__":
    main()
