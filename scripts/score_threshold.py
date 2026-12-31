"""Подбор порога MIN_SCORE: сравниваем скоры вопросов по теме и вопросов не по теме."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from app.config import CHUNKS_FILE  # noqa: E402
from app.retriever import Retriever  # noqa: E402

OFF_TOPIC = [
    "Какая погода в Астане?", "Кто выиграл чемпионат мира по футболу?", "Как приготовить плов?",
    "Сколько стоит iPhone?", "Какая столица Франции?", "Посоветуй фильм на вечер",
    "Как дела?", "Расскажи анекдот", "Когда начинается сессия?", "Сколько будет 2+2?",
]

r = Retriever.from_file(CHUNKS_FILE)
items = json.loads((ROOT / "data" / "eval_questions.json").read_text(encoding="utf-8"))
on = sorted(r.search(it["q"], 1)[0].score for it in items)
off = sorted((r.search(q, 1)[0].score, q) for q in OFF_TOPIC)
print("По теме:   min=%.3f  5%%=%.3f  median=%.3f" % (on[0], on[len(on) // 20], on[len(on) // 2]))
print("Не по теме:", ", ".join(f"{s:.3f}" for s, _ in off))
for t in (0.06, 0.08, 0.10, 0.12):
    kept = sum(s >= t for s in on) / len(on)
    rejected = sum(s < t for s, _ in off) / len(off)
    print(f"порог {t:.2f}: по теме проходит {kept:.0%}, не по теме отсекается {rejected:.0%}")
