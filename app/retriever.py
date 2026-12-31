"""Поиск по слайдам лекций на TF-IDF (лекция «Цифровое представление текста»).

Используем два векторизатора:
  * по словам (униграммы + биграммы) — точные термины («LoRA», «квантование»);
  * по символьным n-граммам (3–5) — устойчивость к падежам и опечаткам
    («квантованием» ~ «квантование»), что важно для русского языка без лемматизации.
Итоговый скор — взвешенная сумма косинусных близостей.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Стоп-слова (лекция «Задача классификации»: удаление стоп-слов).
STOPWORDS = set("""
что такое такой такая это этот эта эти как какой какая какие каким чем чём зачем почему
где когда кто ли же бы вот так там тут и а но или да нет не ни в во на с со к ко по о об
от до из у за для при про над под без между через после перед мне меня нам нас вы вас
ты тебя он она оно они его ее её их был была были быть есть может можно нужно надо очень
the a an is are was were be of to in on for and or what which how why does do with by
""".split())

# Небольшой словарь RU<->EN: лекции частично на английском, вопросы — на русском.
GLOSSARY = {
    "мешок слов": "bag of words bow", "bag of words": "мешок слов",
    "векторизац": "vectorization tf-idf", "vectoriz": "векторизация",
    "дистилляц": "distillation knowledge teacher student", "distill": "дистилляция",
    "квантов": "quantization int8 nf4", "quantiz": "квантование",
    "прорежив": "pruning", "pruning": "прореживание",
    "параллелизм по данным": "data parallelism", "data parallel": "параллелизм по данным",
    "параллелизм по модели": "model parallelism", "model parallel": "параллелизм по модели",
    "распределённ": "distributed training gpu", "распределенн": "distributed training gpu",
    "токениз": "tokenizer tokenization", "tokeniz": "токенизация токенизатор",
    "внимани": "attention self-attention", "attention": "внимание",
    "дообуч": "fine-tuning lora", "fine-tun": "дообучение",
    "классификац": "classification", "classif": "классификация",
    "стоп-слов": "stop words", "стоп слов": "stop words",
    "машинное обучение": "machine learning ml", "machine learning": "машинное обучение",
    "искусственный интеллект": "artificial intelligence ai",
    "учител": "teacher", "студент": "student",
    # Транслитерация и разговорные варианты: студенты пишут термины русскими буквами
    "лора": "lora", "кулор": "qlora", "ку-лор": "qlora", "qлор": "qlora",
    "квантизац": "quantization квантование", "квантайз": "quantization квантование",
    "токенайз": "tokenizer токенизатор", "токенизер": "tokenizer токенизатор",
    "ф1": "f1 f1-мера", "ф-1": "f1 f1-мера", "эф1": "f1 f1-мера",
    "прунинг": "pruning прореживание", "прюнинг": "pruning прореживание",
    "дистил": "distillation дистилляция",
    "файнтюн": "fine-tuning дообучение", "файн-тюн": "fine-tuning дообучение",
    "трансформер": "transformer transformers", "хаггинг": "hugging face", "хагинг": "hugging face",
    "трейнер": "trainer", "пайплайн": "pipeline", "эмбеддинг": "embedding вектор",
    "аттеншн": "attention self-attention", "аттеншен": "attention self-attention",
    "видюх": "gpu видеокарта", "видеокарт": "gpu", "гпу": "gpu",
    "сжат": "квантование прореживание дистилляция", "памят": "memory память",
    "датасет": "dataset данные", "бэг оф вордс": "bag of words мешок слов",
    "тф-идф": "tf-idf", "тфидф": "tf-idf", "тф идф": "tf-idf",
    "точность": "precision accuracy точность", "полнот": "recall полнота",
}

_TOKEN = re.compile(r"(?u)\b\w[\w\-]*\b")


def normalize(text: str, expand: bool = False) -> str:
    """Нижний регистр, удаление стоп-слов, (для запроса) добавление переводов терминов."""
    low = text.lower().replace("ё", "е")
    tokens = [t for t in _TOKEN.findall(low) if t not in STOPWORDS]
    out = " ".join(tokens)
    if expand:
        extra = [v for k, v in GLOSSARY.items() if k.replace("ё", "е") in low]
        if extra:
            out += " " + " ".join(extra)
    return out


@dataclass
class Hit:
    chunk: dict
    score: float


class Retriever:
    def __init__(self, chunks: list[dict], word_weight: float = 0.5, use_context: bool = True,
                 preprocess: bool = True):
        if not chunks:
            raise ValueError("Нет фрагментов для индекса. Запустите scripts/build_index.py")
        self.chunks = chunks
        self.word_weight = word_weight
        self.use_context = use_context
        self.preprocess = preprocess
        docs = [c["search_text"] if use_context else c["text"] for c in chunks]
        if preprocess:
            docs = [normalize(d) for d in docs]
        self.word_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
                                        token_pattern=r"(?u)\b\w[\w\-]*\b")
        self.char_vec = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5),
                                        sublinear_tf=True)
        self.word_m = self.word_vec.fit_transform(docs)
        self.char_m = self.char_vec.fit_transform(docs)

    @classmethod
    def from_file(cls, path: Path, **kw) -> "Retriever":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), **kw)

    @property
    def lectures(self) -> list[str]:
        seen: list[str] = []
        for c in self.chunks:
            if c["lecture"] not in seen:
                seen.append(c["lecture"])
        return seen

    def scores(self, query: str) -> np.ndarray:
        if self.preprocess:
            query = normalize(query, expand=True)
        w =(self.word_m @ self.word_vec.transform([query]).T).toarray().ravel()
        ch = (self.char_m @ self.char_vec.transform([query]).T).toarray().ravel()
        return self.word_weight * w + (1 - self.word_weight) * ch

    def search(self, query: str, k: int = 4) -> list[Hit]:
        s = self.scores(query)
        idx = np.argsort(-s)[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in idx]
