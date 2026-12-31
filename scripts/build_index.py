"""Извлекает текст из лекций (pptx/pdf) и сохраняет фрагменты в data/chunks.json.

Один слайд = один фрагмент. К каждому фрагменту добавляется название лекции
и заголовок слайда, чтобы поиск понимал контекст даже коротких слайдов.

Запуск:  python scripts/build_index.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
LECTURES_DIR = ROOT / "data" / "lectures"
OUT_FILE = ROOT / "data" / "chunks.json"
OCR_FILE = ROOT / "data" / "slide_ocr.json"

# Красивые названия лекций для сайта и ссылок на источники
LECTURE_TITLES = {
    "Key concepts and differences between AI and ML.pptx": "AI и ML: ключевые понятия",
    "Digital representation of text.pptx": "Цифровое представление текста",
    "Text_Vectorization.pdf": "Подготовка данных и векторизация текста",
    "Classification.pptx": "Задача классификации",
    "Text_Classification_Engineering.pptx": "Архитектура классификации текста",
    "Hugging_Face_Transformers.pptx": "Hugging Face Transformers",
    "LoRA_QLoRA_lecture.pptx": "LoRA и QLoRA",
    "Distillyatsiya_znaniy_LLM (1).pptx": "Дистилляция знаний в LLM",
    "Quantization_Pruning (1).pptx": "Quantization и Pruning",
    "raspredelennoe_obuchenie_neirosetei.pptx": "Распределённое обучение нейросетей",
}

MIN_CHARS = 15  # слайды короче этого (без заголовка) считаем пустыми


def clean(text: str) -> str:
    text = text.replace(" ", " ").replace("\u000b", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def strip_markdown(text: str) -> str:
    """Распознанный Gemini текст приходит с markdown-разметкой — убираем её."""
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*(-{3,}|\*{3,})\s*$", "", text, flags=re.M)
    text = re.sub(r"^\s*\*\s+", "- ", text, flags=re.M)
    text = re.sub(r"^(Заголовок|Описание схемы|Описание)\s*:\s*", "", text, flags=re.M | re.I)
    return text


def shape_texts(shape) -> list[str]:
    """Текст фигуры, включая таблицы и сгруппированные фигуры."""
    out: list[str] = []
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for sub in shape.shapes:
            out.extend(shape_texts(sub))
        return out
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        t = shape.text_frame.text
        if t.strip():
            out.append(t)
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                out.append(" | ".join(cells))
    return out


def extract_pptx(path: Path) -> list[dict]:
    prs = Presentation(str(path))
    slides = []
    for i, slide in enumerate(prs.slides, start=1):
        title = ""
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title = clean(slide.shapes.title.text_frame.text)
        parts: list[str] = []
        for shape in slide.shapes:
            if slide.shapes.title is not None and shape.shape_id == slide.shapes.title.shape_id:
                continue
            parts.extend(shape_texts(shape))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text if slide.notes_slide.notes_text_frame else ""
            if notes.strip():
                parts.append(notes)
        body = clean("\n".join(parts))
        if not title and body:
            title = body.split("\n", 1)[0][:80]
        slides.append({"slide": i, "title": title, "text": body})
    return slides


def extract_pdf(path: Path) -> list[dict]:
    reader = PdfReader(str(path))
    slides = []
    for i, page in enumerate(reader.pages, start=1):
        body = clean(page.extract_text() or "")
        title = body.split("\n", 1)[0][:80] if body else ""
        slides.append({"slide": i, "title": title, "text": body})
    return slides


def build() -> list[dict]:
    chunks: list[dict] = []
    skipped: dict[str, int] = {}
    # Текст слайдов-картинок, распознанный через Gemini (scripts/ocr_slides.py)
    ocr = json.loads(OCR_FILE.read_text(encoding="utf-8")) if OCR_FILE.exists() else {}
    for path in sorted(LECTURES_DIR.iterdir()):
        if path.suffix.lower() == ".pptx":
            slides = extract_pptx(path)
        elif path.suffix.lower() == ".pdf":
            slides = extract_pdf(path)
        else:
            continue
        lecture = LECTURE_TITLES.get(path.name, path.stem)
        for s in slides:
            content = s["text"]
            ocr_text = ocr.get(path.name, {}).get(str(s["slide"]))
            if len(content) < MIN_CHARS and ocr_text:
                content = clean(f"{content}\n{strip_markdown(ocr_text)}")
                if not s["title"]:
                    s["title"] = content.split("\n", 1)[0][:80]
            if len(content) < MIN_CHARS:
                skipped[lecture] = skipped.get(lecture, 0) + 1
                continue
            chunks.append({
                "id": f"{len(chunks):04d}",
                "lecture": lecture,
                "file": path.name,
                "slide": s["slide"],
                "title": s["title"],
                "text": content,
                # Текст для поиска: контекст лекции + заголовок + содержимое
                "search_text": f"{lecture}. {s['title']}. {content}",
            })
    return chunks, skipped


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    chunks, skipped = build()
    OUT_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    lectures = sorted({c["lecture"] for c in chunks})
    print(f"Сохранено фрагментов: {len(chunks)} из {len(lectures)} лекций -> {OUT_FILE}")
    for lec in lectures:
        n = sum(1 for c in chunks if c["lecture"] == lec)
        print(f"  {lec}: {n} слайдов" + (f" (пропущено пустых: {skipped[lec]})" if lec in skipped else ""))
    for lec, n in skipped.items():
        if lec not in lectures:
            print(f"  {lec}: 0 слайдов (пропущено пустых: {n}) — текст только на картинках")


if __name__ == "__main__":
    main()
