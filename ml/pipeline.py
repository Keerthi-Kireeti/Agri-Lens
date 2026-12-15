from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, Iterable

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


LABELS = {0: "Other topic", 1: "Wheat relevant"}

# Small, reviewable vocabularies give the keyword stream a clear meaning.  The
# contextual stream learns its own multilingual terms from the training split.
KEYWORD_GROUPS: dict[str, tuple[str, ...]] = {
    "wheat_and_grains": (
        "wheat", "wheats", "grain", "grains", "cereal", "cereals", "flour", "durum",
        "قمح", "القمح", "قمحاً", "قمحا", "قمح", "trigo", "blé", "ble", "froment",
        "weizen", "пшеница", "пшеницы", "пшеницу", "пшеницей", "trigo", "grano", "小麦", "小麦粉", "粮食",
    ),
    "farming_and_crops": (
        "farm", "farmer", "farmers", "farming", "agriculture", "agricultural", "crop", "crops",
        "مزرعة", "مزارع", "زراعة", "الفلاحة", "cultivo", "agricultura", "agriculture",
        "landwirtschaft", "сельское", "agricultura", "农业", "农场", "农民", "种植",
    ),
    "production_and_harvest": (
        "harvest", "yield", "sowing", "planting", "production", "cultivation", "seed", "seeds",
        "حصاد", "محصول", "الإنتاج", "زراعة", "cosecha", "rendimiento", "récolte", "ertrag", "收获", "产量",
    ),
    "markets_and_trade": (
        "price", "prices", "market", "markets", "export", "exports", "import", "imports", "trade",
        "سعر", "أسعار", "تصدير", "صادرات", "السوق", "precio", "precios", "exportación", "marché", "价格", "市场", "出口", "贸易",
    ),
    "weather_and_water": (
        "weather", "rain", "rainfall", "drought", "climate", "irrigation", "water", "temperature",
        "مطر", "الجفاف", "المناخ", "المياه", "lluvia", "sequía", "climat", "pluie", "wasser", "气候", "降雨", "灌溉",
    ),
    "farm_inputs": (
        "fertilizer", "fertiliser", "pesticide", "seed", "soil", "tractors", "machinery", "input",
        "أسمدة", "سماد", "تربة", "fertilizante", "fertiliser", "engrais", "dünger", "化肥", "土壤",
    ),
    "livestock": (
        "livestock", "cattle", "dairy", "poultry", "sheep", "goat", "animal", "animals",
        "ماشية", "أبقار", "أغنام", "ganado", "bétail", "vieh", "畜牧", "牲畜",
    ),
    "food_and_processing": (
        "food", "bread", "bakery", "mill", "milling", "wheat flour", "nutrition", "food security",
        "غذاء", "الخبز", "مطاحن", "alimento", "pan", "farine", "pain", "lebensmittel", "面粉", "食品",
    ),
}

_WORD_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)
_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_SENTENCE_RE = re.compile(r"[.!?؟。؛]+")
_STOPWORDS = frozenset((
    "the", "and", "for", "with", "from", "that", "this", "was", "were", "are", "has", "have", "had", "not", "but", "its", "into", "than", "then", "their", "they", "them", "will", "would", "could", "about", "after", "before", "over", "under", "between", "while", "also", "said", "one", "two", "new", "per", "according", "de", "la", "el", "los", "las", "del", "una", "uno", "por", "para", "con", "que", "como", "mais", "mais", "des", "les", "une", "dans", "pour", "sur", "est", "sont", "avec", "qui", "من", "في", "على", "عن", "إلى", "الى", "مع", "هذا", "هذه", "التي", "الذي", "كان", "كانت", "كما", "أن", "ان", "وهو", "وهي", "и", "в", "на", "с", "по", "для", "что", "это", "как", "его", "ее", "они", "к", "из", "не", "农", "的", "了", "在", "和", "是", "为", "与", "将", "对", "中", "也", "及", "等", "后", "年",
))
_STAT_NAMES = (
    "char_count", "word_count", "unique_word_ratio", "mean_word_length", "sentence_count",
    "digit_ratio", "punctuation_ratio", "uppercase_ratio", "line_count", "question_marks",
    "exclamation_marks", "numeric_token_ratio", "wheat_and_grains_count",
    "farming_and_crops_count", "production_and_harvest_count", "markets_and_trade_count",
    "weather_and_water_count", "farm_inputs_count", "livestock_count", "food_and_processing_count",
)


def clean_text(text: str) -> str:
    """Normalize whitespace and compatibility forms while preserving script."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> list[str]:
    normalized = clean_text(text)
    # Chinese text in the source is not space-delimited. Overlapping bigrams keep
    # the statistics and visible keyword list useful without an external tokenizer.
    normalized = _CJK_RE.sub(
        lambda match: " " + " ".join(
            match.group(0)[index:index + 2]
            for index in range(max(1, len(match.group(0)) - 1))
        ) + " ",
        normalized,
    )
    return [token.casefold() for token in _WORD_RE.findall(normalized)]


def keyword_matrix(texts: Iterable[str]) -> np.ndarray:
    """Counts and normalized presence values for the reviewed agricultural lexicon."""
    out: list[list[float]] = []
    lexicons = [(name, tuple(term.casefold() for term in terms)) for name, terms in KEYWORD_GROUPS.items()]
    for text in texts:
        tokens = _tokens(text)
        folded = clean_text(text).casefold()
        token_set = set(tokens)
        row: list[float] = []
        for _, terms in lexicons:
            hits = sum(
                1 for term in terms
                if (term in folded if " " in term or not term.isascii() else term in token_set)
            )
            row.extend((float(hits), float(hits > 0)))
        out.append(row)
    return np.asarray(out, dtype=np.float32)


def statistic_matrix(texts: Iterable[str]) -> np.ndarray:
    """Transparent length, structure, and lexicon-density features."""
    out: list[list[float]] = []
    names = list(KEYWORD_GROUPS)
    for original in texts:
        text = clean_text(original)
        tokens = _tokens(text)
        words = max(len(tokens), 1)
        unique = len(set(tokens))
        chars = max(len(text), 1)
        groups = keyword_matrix([text])[0]
        raw_counts = groups[0::2]
        row = [
            float(len(text)), float(len(tokens)), unique / words,
            float(np.mean([len(token) for token in tokens])) if tokens else 0.0,
            float(max(1, len(_SENTENCE_RE.findall(text)))),
            sum(ch.isdigit() for ch in text) / chars,
            sum(unicodedata.category(ch).startswith("P") for ch in text) / chars,
            sum(ch.isupper() for ch in text) / chars,
            float(max(1, len(original.splitlines()))),
            float(text.count("?") + text.count("؟")), float(text.count("!")),
            sum(token.isdigit() for token in tokens) / words,
        ]
        row.extend(float(value) for value in raw_counts[:len(names)])
        out.append(row)
    return np.asarray(out, dtype=np.float32)


def contextual_features() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, max_features=35_000,
        sublinear_tf=True, strip_accents="unicode", lowercase=True,
        token_pattern=r"(?u)\b\w+\b", dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=2, max_features=35_000,
        sublinear_tf=True, lowercase=True, dtype=np.float32,
    )
    return word, char


def fit_contextual(texts: list[str], labels: Iterable[int]) -> tuple[TfidfVectorizer, TfidfVectorizer, Any, Any, Any]:
    word, char = contextual_features()
    word_matrix = word.fit_transform(texts)
    char_matrix = char.fit_transform(texts)
    matrix = hstack((word_matrix, char_matrix), format="csr", dtype=np.float32)
    model = LogisticRegression(alpha=1.0 / 3.0, max_iter=700, class_weight="balanced", solver="newton-cg", random_state=42)
    model.fit(matrix, np.asarray(list(labels), dtype=np.int64))
    return word, char, model, word_matrix, matrix


def softmax_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature scale already normalized class probabilities."""
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-9, 1.0)
    logits = np.log(p) / max(float(temperature), 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def entropy_confidence(probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    if p.shape[1] <= 1:
        return np.ones(p.shape[0], dtype=np.float64)
    entropy = -(p * np.log(p)).sum(axis=1)
    return np.clip(1.0 - entropy / math.log(p.shape[1]), 0.0, 1.0)


def fuse_probabilities(
    component_probabilities: dict[str, np.ndarray],
    reliabilities: dict[str, float],
    confidence_strength: float = 0.85,
    reliability_power: float = 1.0,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Fuse streams with per-record confidence-adjusted component weights."""
    names = list(component_probabilities)
    confidences = np.column_stack([entropy_confidence(component_probabilities[name]) for name in names])
    base = np.asarray([max(float(reliabilities[name]), 1e-6) ** reliability_power for name in names], dtype=np.float64)
    strength = float(np.clip(confidence_strength, 0.0, 1.0))
    # The confidence floor prevents an uncertain sample from deleting a feature stream.
    weights = confidences * strength + (1.0 - strength)
    weights *= base[None, :]
    weights /= weights.sum(axis=1, keepdims=True)
    combined = sum(weights[:, i, None] * component_probabilities[name] for i, name in enumerate(names))
    result = {name: weights[:, i].round(6).tolist() for i, name in enumerate(names)}
    return combined, result


def top_keywords(text: str, limit: int = 8) -> list[dict[str, Any]]:
    tokens = _tokens(text)
    token_counts = Counter(token for token in tokens if len(token) > 2 and token not in _STOPWORDS)
    known = {term.casefold() for terms in KEYWORD_GROUPS.values() for term in terms}
    folded = clean_text(text).casefold()
    for term in known:
        if (" " in term or not term.isascii()) and term in folded:
            token_counts[term] += folded.count(term)
    ranked = sorted(token_counts.items(), key=lambda item: (item[0] not in known, -item[1], item[0]))
    return [{"term": term, "count": count, "agricultural": term in known} for term, count in ranked[:limit]]


def public_statistics(text: str) -> dict[str, float | int]:
    values = statistic_matrix([text])[0].tolist()
    return {name: (round(float(value), 4) if name not in {"char_count", "word_count", "sentence_count", "line_count", "question_marks", "exclamation_marks"} else int(value)) for name, value in zip(_STAT_NAMES, values)}
