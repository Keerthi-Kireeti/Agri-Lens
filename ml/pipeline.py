from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, Iterable

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


TOPIC_KEYS = (
    "crops",
    "livestock",
    "soil_water",
    "weather",
    "pests_disease",
    "farm_inputs",
    "markets_policy",
)
LABELS = dict(enumerate((
    "Crops",
    "Livestock",
    "Soil & water",
    "Weather",
    "Pests & disease",
    "Farm inputs",
    "Markets & policy",
)))

# These terms are visible evidence features, not training labels. The supervised
# estimators learn from the source corpus' topic metadata and use this lexicon as
# one of three independent prediction streams.
KEYWORD_GROUPS: dict[str, tuple[str, ...]] = {
    "crops": (
        "crop", "crops", "cultivar", "cultivars", "planting", "seedling", "harvest", "yield",
        "crop production", "crop rotation", "plant breeding", "agronomy", "maize", "rice", "wheat",
        "cassava", "sorghum", "legume", "horticulture", "orchard", "vegetable",
    ),
    "livestock": (
        "livestock", "cattle", "dairy", "poultry", "sheep", "goat", "swine", "pig", "chicken",
        "animal husbandry", "animal production", "animal health", "ruminant", "aquaculture", "fish farming",
    ),
    "soil_water": (
        "soil", "soils", "soil health", "soil fertility", "soil moisture", "water", "irrigation",
        "water management", "groundwater", "watershed", "drainage", "erosion", "water quality",
    ),
    "weather": (
        "weather", "climate", "climate change", "rainfall", "precipitation", "drought", "flood",
        "temperature", "heatwave", "frost", "meteorological", "extreme weather", "el nino",
    ),
    "pests_disease": (
        "pest", "pests", "disease", "diseases", "pathogen", "virus", "insect", "weed", "fungus",
        "fungal", "plant pathology", "animal disease", "plant protection", "crop protection", "epidemic",
    ),
    "farm_inputs": (
        "fertilizer", "fertiliser", "fertilizers", "fertilisers", "pesticide", "pesticides", "seed",
        "seeds", "manure", "nutrient", "agrochemical", "machinery", "tractor", "farm input", "feed",
    ),
    "markets_policy": (
        "market", "markets", "price", "prices", "trade", "export", "import", "value chain", "supply",
        "demand", "policy", "policies", "government", "subsidy", "subsidies", "agricultural finance",
        "agricultural economics", "livelihood", "food security",
    ),
}

# Labels are derived only from controlled crop/livestock tags and existing
# dataset keywords. Keeping this mapping here makes the weak-label rules
# reviewable and allows the report to identify their provenance.
METADATA_KEYWORDS: dict[str, tuple[str, ...]] = {
    "crops": (
        "crop", "crops", "cropping", "cultivation", "planting", "plant breeding", "horticulture",
        "agronomy", "crop production", "crop improvement", "seedling", "harvest",
    ),
    "livestock": (
        "livestock", "animal production", "animal husbandry", "animal health", "cattle", "dairy",
        "poultry", "sheep", "goat", "ruminant", "swine", "pig", "chicken", "aquaculture",
    ),
    "soil_water": (
        "soil", "water", "irrigation", "soil health", "soil fertility", "soil moisture", "water management",
        "groundwater", "watershed", "drainage", "erosion", "water quality", "water resources",
    ),
    "weather": (
        "weather", "climate", "climate change", "rainfall", "precipitation", "drought", "flood",
        "temperature", "heatwave", "frost", "meteorological", "extreme weather", "el nino",
    ),
    "pests_disease": (
        "pest", "pests", "disease", "diseases", "pathogen", "virus", "insect", "weed", "fungus",
        "fungal", "plant pathology", "animal disease", "plant protection", "crop protection", "epidemic",
    ),
    "farm_inputs": (
        "fertilizer", "fertiliser", "pesticide", "pesticides", "seed", "seeds", "manure", "nutrient",
        "agrochemical", "machinery", "tractor", "farm input", "feed",
    ),
    "markets_policy": (
        "market", "markets", "price", "prices", "trade", "export", "import", "value chain", "supply",
        "demand", "policy", "policies", "government", "subsidy", "subsidies", "agricultural finance",
        "agricultural economics", "livelihood", "food security",
    ),
}

_WORD_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)
_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_SENTENCE_RE = re.compile(r"[.!?؟。؛]+")
_STOPWORDS = frozenset((
    "the", "and", "for", "with", "from", "that", "this", "was", "were", "are", "has", "have", "had",
    "not", "but", "its", "into", "than", "then", "their", "they", "them", "will", "would", "could",
    "about", "after", "before", "over", "under", "between", "while", "also", "said", "one", "two",
    "new", "per", "according", "de", "la", "el", "los", "las", "del", "una", "uno", "por", "para",
    "con", "que", "como", "mais", "des", "les", "une", "dans", "pour", "sur", "est", "sont", "avec",
    "qui", "من", "في", "على", "عن", "إلى", "الى", "مع", "هذا", "هذه", "التي", "الذي", "كان", "كانت",
    "как", "это", "农", "的", "了", "在", "和", "是", "为", "与", "将", "对", "中", "也", "及", "等", "后", "年",
))
_STAT_NAMES = (
    "char_count", "word_count", "unique_word_ratio", "mean_word_length", "sentence_count", "digit_ratio",
    "punctuation_ratio", "uppercase_ratio", "line_count", "question_marks", "exclamation_marks",
    "numeric_token_ratio", *[f"{name}_count" for name in KEYWORD_GROUPS],
)


def clean_text(text: str) -> str:
    """Normalize whitespace and compatibility forms while preserving script."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> list[str]:
    normalized = clean_text(text)
    normalized = _CJK_RE.sub(
        lambda match: " " + " ".join(
            match.group(0)[index:index + 2]
            for index in range(max(1, len(match.group(0)) - 1))
        ) + " ",
        normalized,
    )
    return [token.casefold() for token in _WORD_RE.findall(normalized)]


def _contains_term(folded: str, token_set: set[str], term: str) -> bool:
    term = term.casefold()
    if " " in term or not term.isascii():
        return term in folded
    return term in token_set


def keyword_matrix(texts: Iterable[str]) -> np.ndarray:
    """Counts and presence values for the seven reviewed topic vocabularies."""
    out: list[list[float]] = []
    lexicons = [tuple(term.casefold() for term in terms) for terms in KEYWORD_GROUPS.values()]
    for text in texts:
        tokens = _tokens(text)
        token_set = set(tokens)
        folded = clean_text(text).casefold()
        row: list[float] = []
        for terms in lexicons:
            hits = sum(_contains_term(folded, token_set, term) for term in terms)
            row.extend((float(hits), float(hits > 0)))
        out.append(row)
    return np.asarray(out, dtype=np.float32)


def statistic_matrix(texts: Iterable[str]) -> np.ndarray:
    """Transparent length, structure, and topic-term density features."""
    out: list[list[float]] = []
    for original in texts:
        text = clean_text(original)
        tokens = _tokens(text)
        words = max(len(tokens), 1)
        chars = max(len(text), 1)
        groups = keyword_matrix([text])[0]
        row = [
            float(len(text)), float(len(tokens)), len(set(tokens)) / words,
            float(np.mean([len(token) for token in tokens])) if tokens else 0.0,
            float(max(1, len(_SENTENCE_RE.findall(text)))),
            sum(ch.isdigit() for ch in text) / chars,
            sum(unicodedata.category(ch).startswith("P") for ch in text) / chars,
            sum(ch.isupper() for ch in text) / chars,
            float(max(1, len(original.splitlines()))),
            float(text.count("?") + text.count("؟")), float(text.count("!")),
            sum(token.isdigit() for token in tokens) / words,
        ]
        row.extend(float(value) for value in groups[0::2])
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


def fit_contextual(texts: list[str], labels: np.ndarray) -> tuple[TfidfVectorizer, TfidfVectorizer, Any, Any, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import MultiOutputClassifier

    word, char = contextual_features()
    word_matrix = word.fit_transform(texts)
    char_matrix = char.fit_transform(texts)
    matrix = hstack((word_matrix, char_matrix), format="csr", dtype=np.float32)
    estimator = LogisticRegression(
        max_iter=700, class_weight="balanced", solver="liblinear", random_state=42,
    )
    model = MultiOutputClassifier(estimator, n_jobs=1)
    model.fit(matrix, labels.astype(np.int32))
    return word, char, model, word_matrix, matrix


def positive_probabilities(model: Any, matrix: Any) -> np.ndarray:
    """Return a dense (records, topics) matrix from sklearn multioutput models."""
    probabilities = model.predict_proba(matrix)
    columns = []
    for estimator, values in zip(model.estimators_, probabilities):
        classes = list(estimator.classes_)
        positive_index = classes.index(1) if 1 in classes else None
        columns.append(values[:, positive_index] if positive_index is not None else np.zeros(values.shape[0]))
    return np.column_stack(columns).astype(np.float64)


def scale_binary_probabilities(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature scaling for independent Bernoulli topic scores."""
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-8, 1.0 - 1e-8)
    logits = np.log(p / (1.0 - p)) / max(float(temperature), 1e-6)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def topic_uncertainty_confidence(probabilities: np.ndarray) -> np.ndarray:
    """Mean certainty across independent topic scores for each input record."""
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / math.log(2.0)
    return np.clip(1.0 - entropy.mean(axis=1), 0.0, 1.0)


def fuse_probabilities(
    component_probabilities: dict[str, np.ndarray],
    reliabilities: dict[str, float],
    confidence_strength: float = 0.85,
    reliability_power: float = 1.0,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Fuse independent topic scores with sample-dependent component weights."""
    names = list(component_probabilities)
    confidence = np.column_stack([topic_uncertainty_confidence(component_probabilities[name]) for name in names])
    base = np.asarray([max(float(reliabilities[name]), 1e-6) ** reliability_power for name in names])
    strength = float(np.clip(confidence_strength, 0.0, 1.0))
    weights = ((1.0 - strength) + strength * confidence) * base[None, :]
    weights /= weights.sum(axis=1, keepdims=True)
    combined = sum(weights[:, i, None] * component_probabilities[name] for i, name in enumerate(names))
    return combined, {name: weights[:, i].round(6).tolist() for i, name in enumerate(names)}


def top_keywords(text: str, limit: int = 10) -> list[dict[str, Any]]:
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
    integer_names = {"char_count", "word_count", "sentence_count", "line_count", "question_marks", "exclamation_marks"}
    return {
        name: (round(float(value), 4) if name not in integer_names else int(value))
        for name, value in zip(_STAT_NAMES, values)
    }
