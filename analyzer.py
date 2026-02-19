from typing import List, Dict, Any, Optional

import pandas as pd
import emoji
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from googletrans import Translator
except ImportError:
    Translator = None  # type: ignore


if Translator is not None:
    _translator: Optional[Any] = Translator()
else:
    _translator = None
_vader = SentimentIntensityAnalyzer()


def _label_from_score(score: float) -> str:
    if score > 0.1:
        return "Pozitif"
    if score < -0.1:
        return "Negatif"
    return "Nötr"


def _demojize_text(text: str) -> str:
    demojized = emoji.demojize(text)
    demojized = demojized.replace(":", " ")
    demojized = demojized.replace("_", " ")
    return demojized


def _safe_translate_to_english(text: str) -> str:
    if not text.strip():
        return text
    if _translator is None:
        return text
    try:
        translated = _translator.translate(text, dest="en")
        return translated.text
    except Exception:
        return text


def _analyze_single(text: str) -> float:
    base_text = _demojize_text(text)
    translated_text = _safe_translate_to_english(base_text)

    try:
        tb = TextBlob(translated_text)
        tb_polarity = float(tb.sentiment.polarity)
        pos_tags = tb.tags
    except Exception:
        tb_polarity = 0.0
        pos_tags = []

    vader_scores = _vader.polarity_scores(translated_text)
    base_score = float(vader_scores.get("compound", 0.0))

    exclamations = base_text.count("!")
    emojis_count = emoji.emoji_count(text)
    adjectives = sum(1 for _, tag in pos_tags if tag in ("JJ", "JJR", "JJS"))

    exclam_weight = min(exclamations, 5) * 0.02
    emoji_weight = min(emojis_count, 5) * 0.02
    adj_weight = min(adjectives, 10) * 0.01

    direction = 0.0
    if base_score > 0.05:
        direction = 1.0
    elif base_score < -0.05:
        direction = -1.0
    else:
        if tb_polarity > 0.05:
            direction = 1.0
        elif tb_polarity < -0.05:
            direction = -1.0

    adjustment = (exclam_weight + emoji_weight + adj_weight) * direction
    final_score = base_score + adjustment
    if final_score > 1.0:
        final_score = 1.0
    if final_score < -1.0:
        final_score = -1.0
    return final_score


def analyze_documents(
    documents: List[Dict[str, Any]]
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for doc in documents:
        text = doc.get("text") or ""
        if not text.strip():
            continue

        score = _analyze_single(text)
        label = _label_from_score(score)

        rows.append(
            {
                "kaynak_tipi": doc.get("source") or "",
                "sağlayıcı": doc.get("provider") or "",
                "metin": text,
                "polarity": score,
                "duygu": label,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["kaynak_tipi", "sağlayıcı", "metin", "polarity", "duygu"]
        )

    return pd.DataFrame(rows)