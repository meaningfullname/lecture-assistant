"""Мониторинг: каждый запрос пишется в logs/requests.jsonl, статистика считается на лету."""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np


class Monitor:
    def __init__(self, log_file: Path, keep: int = 5000):
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.records: deque[dict] = deque(maxlen=keep)
        self.started = time.time()
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        """Восстанавливаем историю после перезапуска сервера."""
        if not self.log_file.exists():
            return
        with self.log_file.open(encoding="utf-8") as f:
            for line in f:
                try:
                    self.records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    def record(self, **event) -> None:
        event = {"ts": round(time.time(), 3), **event}
        with self._lock:
            self.records.append(event)
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def summary(self) -> dict:
        with self._lock:
            recs = list(self.records)
        asks = [r for r in recs if r.get("endpoint") == "ask"]
        ok = [r for r in asks if r.get("status") == "ok"]
        lat = np.array([r["latency_ms"] for r in ok]) if ok else np.array([])
        llm = np.array([r["llm_ms"] for r in ok if r.get("llm_ms") is not None])
        day_ago = time.time() - 86400
        lectures = Counter(r["top_lecture"] for r in ok if r.get("top_lecture"))
        timeline = Counter(time.strftime("%H:00", time.localtime(r["ts"])) for r in recs if r["ts"] >= day_ago)
        return {
            "uptime_s": round(time.time() - self.started),
            "total_requests": len(recs),
            "questions": len(asks),
            "quizzes": sum(1 for r in recs if r.get("endpoint") == "quiz"),
            "errors": sum(1 for r in recs if r.get("status") == "error"),
            "error_rate": round(sum(1 for r in asks if r.get("status") == "error") / len(asks), 3) if asks else 0,
            "not_found_rate": round(sum(1 for r in ok if not r.get("found")) / len(ok), 3) if ok else 0,
            "fallback_answers": sum(1 for r in ok if r.get("mode") == "fallback"),
            "cached_answers": sum(1 for r in ok if r.get("cached")),
            "latency_ms": {
                "avg": round(float(lat.mean())) if lat.size else None,
                "p50": round(float(np.percentile(lat, 50))) if lat.size else None,
                "p95": round(float(np.percentile(lat, 95))) if lat.size else None,
            },
            "llm_latency_avg_ms": round(float(llm.mean())) if llm.size else None,
            "top_lectures": lectures.most_common(10),
            "requests_last_24h_by_hour": sorted(timeline.items()),
            "recent": [
                {k: r.get(k) for k in ("ts", "endpoint", "question", "status", "found", "latency_ms", "mode", "top_lecture")}
                for r in recs[-15:][::-1]
            ],
        }
