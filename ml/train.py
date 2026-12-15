from __future__ import annotations

import json
import platform
import re
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import joblib
import numpy as np
import pyarrow
import pyarrow.parquet as pq
import scipy
import sklearn
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from ml.pipeline import (
    KEYWORD_GROUPS,
    LABELS,
    METADATA_KEYWORDS,
    TOPIC_KEYS,
    clean_text,
    fit_contextual,
    fuse_probabilities,
    keyword_matrix,
    positive_probabilities,
    public_statistics,
    scale_binary_probabilities,
    statistic_matrix,
    top_keywords,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "cgiar-permissive"
MODEL_PATH = ROOT / "models" / "agri_fusion.joblib"
REPORT_PATH = ROOT / "reports" / "model_evaluation.json"
MARKDOWN_PATH = ROOT / "reports" / "model_evaluation.md"
SVG_PATH = ROOT / "reports" / "model_evaluation.svg"
DATASET_URL = "https://huggingface.co/datasets/CGIAR/agrifood-research-corpus"

DATA_FILES = (
    "cgiar/abstract-only/permissive/train-00000-of-00001.parquet",
    *(f"cgiar/full-text/permissive/train-{index:05d}-of-00005.parquet" for index in range(5)),
)
MAX_SOURCE_CHARS = 4_000
MIN_SOURCE_CHARS = 40
RANDOM_SEED = 42
_TERM_PATTERNS = {
    key: tuple(re.compile(r"(?<![a-z0-9])" + re.escape(term).replace(r"\ ", r"\s+") + r"(?![a-z0-9])", re.I) for term in terms)
    for key, terms in METADATA_KEYWORDS.items()
}


def ensure_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for relative_path in DATA_FILES:
        path = DATA_DIR / relative_path.replace("/", "__")
        if path.exists() and path.stat().st_size > 0:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = DATASET_URL + "/resolve/main/" + relative_path
        temporary = path.with_suffix(path.suffix + ".tmp")
        print(f"Downloading permissively licensed source partition {path.name}…", flush=True)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "AgriLens/2.0 dataset preparation"})
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            temporary.replace(path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise


def _values(value: Any) -> list[str]:
    if isinstance(value, dict):
        value = value.get("values", [])
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item]


def metadata_labels(row: dict[str, Any]) -> np.ndarray:
    """Map existing source metadata to weak multi-label topic targets."""
    keyword_text = " ".join(str(item) for item in (row.get("keywords") or [])).casefold()
    crop_tags = _values(row.get("crops"))
    livestock_tags = _values(row.get("livestock"))
    positives: dict[str, bool] = {
        "crops": bool(crop_tags),
        "livestock": bool(livestock_tags),
    }
    for key, patterns in _TERM_PATTERNS.items():
        keyword_match = any(pattern.search(keyword_text) for pattern in patterns)
        if key in {"crops", "livestock"}:
            positives[key] = positives[key] or keyword_match
        else:
            positives[key] = keyword_match
    # Explicit crop/livestock tags are authoritative positives; source keyword
    # metadata can assign additional overlapping themes to the same document.
    return np.asarray([int(positives[key]) for key in TOPIC_KEYS], dtype=np.uint8)


def _row_text(row: dict[str, Any]) -> str:
    title = str(row.get("title") or "").strip()
    description = str(row.get("description") or "").strip()
    content = str(row.get("content") or "").strip()
    pieces = [piece for piece in (title, description, content[:MAX_SOURCE_CHARS]) if piece]
    text = clean_text("\n".join(pieces))[:MAX_SOURCE_CHARS]
    return text


def load_records() -> tuple[list[str], np.ndarray, list[str], Counter[str]]:
    texts: list[str] = []
    labels: list[np.ndarray] = []
    ids: list[str] = []
    rights: Counter[str] = Counter()
    seen_ids: set[str] = set()
    for relative_path in DATA_FILES:
        path = DATA_DIR / relative_path.replace("/", "__")
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            columns=["gardian_id", "language", "title", "description", "keywords", "crops", "livestock", "content", "rights"],
            batch_size=128,
        ):
            for row in batch.to_pylist():
                if row.get("language") != "en":
                    continue
                row_id = str(row.get("gardian_id") or "")
                if not row_id or row_id in seen_ids:
                    continue
                text = _row_text(row)
                if len(text) < MIN_SOURCE_CHARS:
                    continue
                seen_ids.add(row_id)
                texts.append(text)
                labels.append(metadata_labels(row))
                ids.append(row_id)
                rights[str(row.get("rights") or "unspecified")] += 1
    if not texts:
        raise ValueError("No English source records were loaded from the permissive corpus partitions.")
    y = np.vstack(labels)
    for index, key in enumerate(TOPIC_KEYS):
        if y[:, index].sum() < 50 or y[:, index].sum() == len(y):
            raise ValueError(f"The source metadata does not provide enough examples for topic '{LABELS[index]}'.")
    return texts, y, ids, rights


def choose_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Tune an independent topic threshold on validation records only."""
    candidates = np.arange(0.2, 0.801, 0.025)
    thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float64)
    for index in range(y_true.shape[1]):
        scores = []
        for threshold in candidates:
            predicted = probabilities[:, index] >= threshold
            value = f1_score(y_true[:, index], predicted, zero_division=0)
            scores.append((float(value), -abs(float(threshold) - 0.5), float(threshold)))
        thresholds[index] = max(scores)[2]
    return thresholds


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    per_topic: dict[str, Any] = {}
    for index, label in LABELS.items():
        truth = y_true[:, index]
        predicted = y_pred[:, index]
        per_topic[label] = {
            "precision": round(float(precision_score(truth, predicted, zero_division=0)), 6),
            "recall": round(float(recall_score(truth, predicted, zero_division=0)), 6),
            "f1": round(float(f1_score(truth, predicted, zero_division=0)), 6),
            "support": int(truth.sum()),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
        }
    return {
        # In a multilabel task accuracy is exact-set (all seven labels match).
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision_macro": round(float(np.mean([entry["precision"] for entry in per_topic.values()])), 6),
        "recall_macro": round(float(np.mean([entry["recall"] for entry in per_topic.values()])), 6),
        "f1_macro": round(float(np.mean([entry["f1"] for entry in per_topic.values()])), 6),
        "f1_micro": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 6),
        "per_topic": per_topic,
    }


def _temperature(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = (0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5)
    flattened_truth = y_true.ravel()
    return min(
        candidates,
        key=lambda value: log_loss(flattened_truth, scale_binary_probabilities(probabilities, value).ravel(), labels=[0, 1]),
    )


def _prediction_matrix(probabilities: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return (probabilities >= thresholds.reshape(1, -1)).astype(np.uint8)


def _svg_report(test_metrics: dict[str, Any]) -> str:
    entries = sorted(test_metrics.items(), key=lambda item: item[1]["f1_macro"], reverse=True)
    width, left, top, row_height, plot_width = 1120, 300, 108, 58, 630
    height = top + len(entries) * row_height + 48
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f6f8f4"/>',
        '<text x="44" y="48" font-family="Arial,sans-serif" font-size="27" font-weight="700" fill="#173e32">Held-out multilabel comparison</text>',
        '<text x="44" y="76" font-family="Arial,sans-serif" font-size="14" fill="#5d7167">Exact-match accuracy and macro F1 against source metadata</text>',
    ]
    for tick in range(0, 101, 20):
        x = left + plot_width * tick / 100
        parts.append(f'<line x1="{x:.1f}" y1="92" x2="{x:.1f}" y2="{height-34}" stroke="#dce5dd"/>')
        parts.append(f'<text x="{x:.1f}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="12" fill="#64786e">{tick}%</text>')
    for index, (name, values) in enumerate(entries):
        y = top + index * row_height
        label = escape(name.replace("_", " ").title())
        parts.append(f'<text x="{left-16}" y="{y+24}" text-anchor="end" font-family="Arial" font-size="14" fill="#193a31">{label}</text>')
        for offset, key, color in ((0, "accuracy", "#93b681"), (22, "f1_macro", "#14775b")):
            value = values[key]
            bar_width = max(1, plot_width * value)
            parts.append(f'<rect x="{left}" y="{y+offset}" width="{bar_width:.2f}" height="15" rx="7" fill="{color}"/>')
            parts.append(f'<text x="{left+bar_width+8:.1f}" y="{y+offset+12}" font-family="Arial" font-size="12" fill="#38564a">{value:.1%}</text>')
    parts.extend(['</svg>'])
    return "\n".join(parts)


def _write_markdown(report: dict[str, Any]) -> None:
    dataset = report["dataset"]
    counts = report["split_counts"]
    lines = [
        "# AgriLens model evaluation", "",
        f"Generated: {report['generated_at']}", "",
        "## Dataset and target", "",
        f"Dataset: [{dataset['name']}]({dataset['url']}). Training text is limited to the corpus partitions labeled permissive (CC0 and CC BY); records are filtered to English.",
        "Target topics: " + ", ".join(LABELS.values()) + ".",
        "Crop/livestock positives combine structured tags and existing corpus keywords. The remaining topic positives come from existing corpus keywords matched by the versioned topic rules in `ml/pipeline.py`. Missing tags are treated as negative for training, so these are weak labels. Metrics measure agreement with these metadata-derived labels, not expert review or real-world correctness.",
        "Documents are separated into deterministic train, validation, and test partitions by source record ID. The test split is untouched during fitting, threshold selection, and fusion selection.", "",
        "## Source label counts", "",
        "| Topic | Train positives | Validation positives | Test positives |", "|---|---:|---:|---:|",
    ]
    for index, label in LABELS.items():
        values = report["label_counts"]
        lines.append(f"| {label} | {values['train'][label]} | {values['validation'][label]} | {values['test'][label]} |")
    lines.extend([
        "", "## Held-out test results", "",
        "Multilabel accuracy is exact-match accuracy: all seven predicted labels must match for a record to count as correct. Macro precision, recall, and F1 are averaged across the seven positive topic labels.",
        "", "| Model | Exact match | Macro precision | Macro recall | Macro F1 | Micro F1 |", "|---|---:|---:|---:|---:|---:|",
    ])
    for name, result in sorted(report["test_metrics"].items(), key=lambda item: item[1]["f1_macro"], reverse=True):
        lines.append(
            f"| {name.replace('_', ' ').title()} | {result['accuracy']:.3f} | {result['precision_macro']:.3f} | "
            f"{result['recall_macro']:.3f} | {result['f1_macro']:.3f} | {result['f1_micro']:.3f} |"
        )
    lines.extend(["", "## Per-topic results for dynamic fusion", "", "| Topic | Precision | Recall | F1 | Test positives | Confusion matrix (actual rows, predicted columns) |", "|---|---:|---:|---:|---:|---:|"])
    for label, result in report["test_metrics"]["dynamic_fusion"]["per_topic"].items():
        lines.append(f"| {label} | {result['precision']:.3f} | {result['recall']:.3f} | {result['f1']:.3f} | {result['support']} | `{result['confusion_matrix']}` |")
    lines.extend([
        "", "## Dynamic feature fusion", "",
        "Keyword, statistical, and contextual models each return seven independent Bernoulli scores. For each record, normalized binary entropy averaged across the seven topics estimates each stream's confidence. Validation macro F1 supplies a reliability prior. The learned per-record weights are normalized and fused independently for each topic. Validation data selects probability temperatures, topic thresholds, confidence strength, and reliability power.",
        "", "Mean held-out fusion weights:", "",
    ])
    for name, value in report["fusion_weight_summary"].items():
        lines.append(f"- {name.title()}: mean {value['mean']:.3f}, range {value['min']:.3f}–{value['max']:.3f}")
    lines.extend([
        "", "## Limits and safe interpretation", "",
        "The source corpus is research-heavy, multilingual, and its crop/livestock tags are automatically assigned. Keyword tags may be incomplete. This is a weakly supervised English topic router, not a human-validated benchmark or an agronomic advice system. Topic scores are independent and do not sum to 100%; no selected topics means the text needs review. The application should be evaluated on a manually labeled, representative sample before operational use.",
        "", "## Artifacts", "",
        "- `model_evaluation.json`: split details, source-label counts, thresholds, per-topic metrics, confusion matrices, and fusion weights.",
        "- `model_evaluation.svg`: comparison chart.",
        "- `../models/agri_fusion.joblib`: trained feature extractors and models.", "",
    ])
    MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8")


def train() -> dict[str, Any]:
    ensure_data()
    texts, y, row_ids, rights = load_records()
    indices = np.random.default_rng(RANDOM_SEED).permutation(len(texts))
    test_size = max(1, int(round(len(texts) * 0.15)))
    val_size = max(1, int(round(len(texts) * 0.15)))
    test_indices = indices[:test_size]
    val_indices = indices[test_size:test_size + val_size]
    train_indices = indices[test_size + val_size:]
    train_x = [texts[index] for index in train_indices]
    val_x = [texts[index] for index in val_indices]
    test_x = [texts[index] for index in test_indices]
    train_y, val_y, test_y = y[train_indices], y[val_indices], y[test_indices]
    train_ids = {row_ids[index] for index in train_indices}
    val_ids = {row_ids[index] for index in val_indices}
    test_ids = {row_ids[index] for index in test_indices}
    overlap = {
        "train_validation": len(train_ids & val_ids),
        "train_test": len(train_ids & test_ids),
        "validation_test": len(val_ids & test_ids),
    }
    if any(overlap.values()):
        raise ValueError("Source record IDs overlap across train, validation, and test partitions.")
    for index, label in LABELS.items():
        if any(split[:, index].min() == split[:, index].max() for split in (train_y, val_y, test_y)):
            raise ValueError(f"The random split did not preserve both source-label values for '{label}'.")

    print(f"Loaded {len(texts):,} English documents; fitting seven independent topic labels…", flush=True)
    word_vectorizer, char_vectorizer, contextual_model, train_word, train_context = fit_contextual(train_x, train_y)
    val_word = word_vectorizer.transform(val_x)
    val_context = hstack((val_word, char_vectorizer.transform(val_x)), format="csr", dtype=np.float32)
    test_word = word_vectorizer.transform(test_x)
    test_context = hstack((test_word, char_vectorizer.transform(test_x)), format="csr", dtype=np.float32)

    keyword_model = MultiOutputClassifier(
        LogisticRegression(max_iter=600, class_weight="balanced", solver="liblinear", random_state=RANDOM_SEED),
        n_jobs=1,
    )
    keyword_model.fit(keyword_matrix(train_x), train_y.astype(np.int32))
    statistical_model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=130, min_samples_leaf=2, max_features=0.8,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_SEED,
        ),
        n_jobs=1,
    )
    statistical_model.fit(statistic_matrix(train_x), train_y.astype(np.int32))

    val_raw = {
        "keyword": positive_probabilities(keyword_model, keyword_matrix(val_x)),
        "statistical": positive_probabilities(statistical_model, statistic_matrix(val_x)),
        "contextual": positive_probabilities(contextual_model, val_context),
    }
    temperatures = {name: _temperature(val_y, values) for name, values in val_raw.items()}
    val_components = {name: scale_binary_probabilities(values, temperatures[name]) for name, values in val_raw.items()}
    thresholds_by_component = {name: choose_thresholds(val_y, values) for name, values in val_components.items()}
    component_metrics = {
        name: metrics(val_y, _prediction_matrix(values, thresholds_by_component[name]))
        for name, values in val_components.items()
    }
    reliabilities = {name: max(values["f1_macro"], 0.05) for name, values in component_metrics.items()}

    fusion_candidates = []
    for strength in (0.25, 0.5, 0.75, 1.0):
        for power in (1.0, 2.0, 4.0):
            candidate, _ = fuse_probabilities(val_components, reliabilities, strength, power)
            thresholds = choose_thresholds(val_y, candidate)
            candidate_metrics = metrics(val_y, _prediction_matrix(candidate, thresholds))
            fusion_candidates.append((candidate_metrics["f1_macro"], -power, -strength, strength, power, thresholds))
    _, _, _, confidence_strength, reliability_power, thresholds = max(fusion_candidates, key=lambda item: item[:3])
    fusion_parameters = {"confidence_strength": confidence_strength, "reliability_power": reliability_power}
    val_fused, _ = fuse_probabilities(val_components, reliabilities, **fusion_parameters)
    val_metrics = {
        **component_metrics,
        "dynamic_fusion": metrics(val_y, _prediction_matrix(val_fused, thresholds)),
    }

    # Comparison algorithms share the same untouched test split. Per-model
    # decision thresholds are selected on validation, never on test records.
    nb_model = MultiOutputClassifier(ComplementNB(alpha=0.35), n_jobs=1)
    nb_model.fit(train_word, train_y.astype(np.int32))
    svm_model = MultiOutputClassifier(
        LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_SEED, max_iter=5000),
        n_jobs=1,
    )
    svm_model.fit(train_context, train_y.astype(np.int32))

    test_raw = {
        "keyword": positive_probabilities(keyword_model, keyword_matrix(test_x)),
        "statistical": positive_probabilities(statistical_model, statistic_matrix(test_x)),
        "contextual": positive_probabilities(contextual_model, test_context),
    }
    test_components = {name: scale_binary_probabilities(values, temperatures[name]) for name, values in test_raw.items()}
    test_fused, test_weights = fuse_probabilities(test_components, reliabilities, **fusion_parameters)
    nb_val_probabilities = positive_probabilities(nb_model, val_word)
    nb_test_probabilities = positive_probabilities(nb_model, test_word)
    nb_thresholds = choose_thresholds(val_y, nb_val_probabilities)
    svm_test_predictions = np.asarray(svm_model.predict(test_context), dtype=np.uint8)
    test_predictions = {
        "contextual_logistic": _prediction_matrix(test_components["contextual"], thresholds_by_component["contextual"]),
        "contextual_complement_nb": _prediction_matrix(nb_test_probabilities, nb_thresholds),
        "contextual_linear_svm": svm_test_predictions,
        "keyword_logistic": _prediction_matrix(test_components["keyword"], thresholds_by_component["keyword"]),
        "statistical_random_forest": _prediction_matrix(test_components["statistical"], thresholds_by_component["statistical"]),
        "dynamic_fusion": _prediction_matrix(test_fused, thresholds),
    }
    test_metrics = {name: metrics(test_y, predicted) for name, predicted in test_predictions.items()}
    weight_matrix = np.column_stack([test_weights[name] for name in reliabilities])
    fusion_summary = {
        name: {
            "mean": round(float(np.mean(weight_matrix[:, index])), 6),
            "min": round(float(np.min(weight_matrix[:, index])), 6),
            "max": round(float(np.max(weight_matrix[:, index])), 6),
        }
        for index, name in enumerate(reliabilities)
    }
    split_labels = {name: array for name, array in (("train", train_y), ("validation", val_y), ("test", test_y))}
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": "2.0.0",
        "training_environment": {
            "python": platform.python_version(), "scikit_learn": sklearn.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "pyarrow": pyarrow.__version__,
        },
        "dataset": {
            "name": "CGIAR Agrifood Research Corpus (permissive CC0 / CC BY partitions)",
            "url": DATASET_URL,
            "license": "Per-record; this run uses only CC0 and CC BY records from the permissive partitions",
            "language_scope": "English records only",
            "target": "Seven overlapping agricultural topics: " + ", ".join(LABELS.values()),
            "annotation_note": "Weak labels: crop/livestock structured tags plus existing corpus keywords; other topics use existing corpus keywords. Missing tags are treated as negative. The dataset card states some tags are automatically assigned and the corpus is not an evaluation benchmark.",
            "source_license_counts": dict(rights),
        },
        "labels": LABELS,
        "topic_keys": list(TOPIC_KEYS),
        "split_counts": {name: int(len(array)) for name, array in split_labels.items()},
        "label_counts": {
            name: {LABELS[index]: int(array[:, index].sum()) for index in range(len(LABELS))}
            for name, array in split_labels.items()
        },
        "source_record_id_overlap": overlap,
        "validation_component_metrics": component_metrics,
        "validation_metrics": val_metrics,
        "thresholds": {LABELS[index]: round(float(thresholds[index]), 6) for index in range(len(LABELS))},
        "fusion_parameters": fusion_parameters,
        "test_metrics": test_metrics,
        "fusion_weight_summary": fusion_summary,
        "algorithm_details": {
            "contextual_logistic": "Seven independent Logistic Regression classifiers over word and character TF-IDF features",
            "contextual_complement_nb": "Seven Complement Naive Bayes classifiers over word TF-IDF features",
            "contextual_linear_svm": "Seven Linear SVM classifiers over word and character TF-IDF features",
            "keyword_logistic": "Seven Logistic Regression classifiers over reviewed topic keyword counts and presence indicators",
            "statistical_random_forest": "Seven Random Forest classifiers over document shape, lexical diversity, and topic-term density",
            "dynamic_fusion": "Sample-dependent reliability and binary-entropy weights over keyword, statistical, and contextual streams; each topic is scored independently",
        },
    }
    model = {
        "model_version": "2.0.0",
        "labels": LABELS,
        "topic_keys": list(TOPIC_KEYS),
        "keyword_names": list(KEYWORD_GROUPS),
        "keyword_model": keyword_model,
        "statistical_model": statistical_model,
        "contextual_model": contextual_model,
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
        "temperatures": temperatures,
        "thresholds": thresholds,
        "reliabilities": reliabilities,
        "fusion_parameters": fusion_parameters,
        "evaluation": report,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(report)
    SVG_PATH.write_text(_svg_report(test_metrics), encoding="utf-8")
    print(f"Saved multi-label model: {MODEL_PATH.relative_to(ROOT)}", flush=True)
    print(f"Saved source-metadata agreement report: {REPORT_PATH.relative_to(ROOT)}", flush=True)
    for name, result in sorted(test_metrics.items(), key=lambda item: item[1]["f1_macro"], reverse=True):
        print(f"{name:28s} exact_match={result['accuracy']:.4f} macro_f1={result['f1_macro']:.4f}", flush=True)
    return report


def predict_components(model: dict[str, Any], texts: list[str]) -> dict[str, np.ndarray]:
    clean = [clean_text(text) for text in texts]
    word = model["word_vectorizer"].transform(clean)
    contextual = hstack((word, model["char_vectorizer"].transform(clean)), format="csr", dtype=np.float32)
    return {
        "keyword": positive_probabilities(model["keyword_model"], keyword_matrix(clean)),
        "statistical": positive_probabilities(model["statistical_model"], statistic_matrix(clean)),
        "contextual": positive_probabilities(model["contextual_model"], contextual),
    }


def classify_text(model: dict[str, Any], text: str) -> dict[str, Any]:
    clean = clean_text(text)
    if not clean:
        raise ValueError("Enter some text to classify.")
    components = predict_components(model, [clean])
    calibrated = {
        name: scale_binary_probabilities(probabilities, model["temperatures"][name])
        for name, probabilities in components.items()
    }
    fused, weights = fuse_probabilities(calibrated, model["reliabilities"], **model.get("fusion_parameters", {}))
    scores = fused[0]
    thresholds = np.asarray(model["thresholds"], dtype=np.float64)
    selected = [index for index, value in enumerate(scores) if value >= thresholds[index]]
    primary = max(selected, key=lambda index: scores[index]) if selected else int(np.argmax(scores))
    label = ", ".join(LABELS[index] for index in selected) if selected else "Needs review"
    raw_features = keyword_matrix([clean])[0]
    keyword_groups = {
        name: int(raw_features[index * 2])
        for index, name in enumerate(model["keyword_names"])
        if raw_features[index * 2]
    }
    return {
        "label_id": primary,
        "label": label,
        "primary_label": LABELS[primary] if selected else None,
        "topics": [LABELS[index] for index in selected],
        "confidence": round(float(max(scores[index] for index in selected)) if selected else float(scores[primary]), 6),
        "probabilities": {LABELS[index]: round(float(scores[index]), 6) for index in range(len(LABELS))},
        "thresholds": {LABELS[index]: round(float(thresholds[index]), 6) for index in range(len(LABELS))},
        "component_probabilities": {
            name: {LABELS[index]: round(float(value), 6) for index, value in enumerate(probabilities[0])}
            for name, probabilities in calibrated.items()
        },
        "fusion_weights": {name: values[0] for name, values in weights.items()},
        "keywords": top_keywords(clean),
        "keyword_groups": keyword_groups,
        "statistics": public_statistics(clean),
        "text_length": len(clean),
        "interpretation_note": "Topic scores are independent weakly supervised signals; they do not sum to 100%. Review low-signal or high-impact classifications.",
    }


if __name__ == "__main__":
    try:
        train()
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        raise
