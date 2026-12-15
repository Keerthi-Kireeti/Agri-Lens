from __future__ import annotations

import json
import platform
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import joblib
import numpy as np
import pyarrow.parquet as pq
import pyarrow
import scipy
import sklearn
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss, precision_score, recall_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from ml.pipeline import (
    KEYWORD_GROUPS,
    LABELS,
    clean_text,
    fit_contextual,
    fuse_probabilities,
    keyword_matrix,
    public_statistics,
    softmax_temperature,
    statistic_matrix,
    top_keywords,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "agri_fusion.joblib"
REPORT_PATH = ROOT / "reports" / "model_evaluation.json"
MARKDOWN_PATH = ROOT / "reports" / "model_evaluation.md"
SVG_PATH = ROOT / "reports" / "model_evaluation.svg"
DATASET_URL = "https://huggingface.co/datasets/faodl/amis-agri-wheat"
SPLIT_URL = DATASET_URL + "/resolve/main/data/"

SPLITS = {
    name: f"{name}-00000-of-00001.parquet"
    for name in ("train", "validation", "test")
}


def ensure_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in SPLITS.values():
        path = DATA_DIR / filename
        if path.exists() and path.stat().st_size > 0:
            continue
        url = SPLIT_URL + filename
        print(f"Downloading {filename} from the public FAO Data Lab dataset…", flush=True)
        urllib.request.urlretrieve(url, path)


def read_split(name: str) -> tuple[list[str], np.ndarray, list[str]]:
    path = DATA_DIR / SPLITS[name]
    table = pq.read_table(path, columns=["id", "chunk_text", "label"])
    rows = table.to_pylist()
    text = [clean_text(row["chunk_text"] or "") for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    ids = [str(row["id"]) for row in rows]
    keep = np.asarray([bool(value.strip()) for value in text])
    return [value for value, valid in zip(text, keep) if valid], labels[keep], [value for value, valid in zip(ids, keep) if valid]


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "per_class": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=[LABELS[0], LABELS[1]],
            output_dict=True, zero_division=0,
        ),
    }


def predict_components(model: dict[str, Any], texts: list[str]) -> dict[str, np.ndarray]:
    clean = [clean_text(text) for text in texts]
    word = model["word_vectorizer"].transform(clean)
    char = model["char_vectorizer"].transform(clean)
    contextual = hstack((word, char), format="csr", dtype=np.float32)
    return {
        "keyword": model["keyword_model"].predict_proba(keyword_matrix(clean)),
        "statistical": model["statistical_model"].predict_proba(statistic_matrix(clean)),
        "contextual": model["contextual_model"].predict_proba(contextual),
    }


def classify_text(model: dict[str, Any], text: str) -> dict[str, Any]:
    clean = clean_text(text)
    if not clean:
        raise ValueError("Enter some text to classify.")
    components = predict_components(model, [clean])
    calibrated = {
        name: softmax_temperature(probs, model["temperatures"][name])
        for name, probs in components.items()
    }
    fused, weights = fuse_probabilities(calibrated, model["reliabilities"], **model.get("fusion_parameters", {}))
    probabilities = fused[0]
    predicted = int(np.argmax(probabilities))
    raw_features = keyword_matrix([clean])[0]
    keyword_names = list(model["keyword_names"])
    keyword_groups = {}
    for index, name in enumerate(keyword_names):
        count = int(raw_features[index * 2])
        if count:
            keyword_groups[name] = count
    return {
        "label_id": predicted,
        "label": LABELS[predicted],
        "confidence": round(float(probabilities[predicted]), 6),
        "probabilities": {LABELS[index]: round(float(probabilities[index]), 6) for index in range(len(LABELS))},
        "component_probabilities": {
            name: {LABELS[index]: round(float(value), 6) for index, value in enumerate(probs[0])}
            for name, probs in calibrated.items()
        },
        "fusion_weights": {name: values[0] for name, values in weights.items()},
        "keywords": top_keywords(clean),
        "keyword_groups": keyword_groups,
        "statistics": public_statistics(clean),
        "text_length": len(clean),
    }


def _svg_report(metrics: dict[str, Any]) -> str:
    entries = sorted(metrics["test_metrics"].items(), key=lambda item: item[1]["f1_macro"], reverse=True)
    width, left, top, row_height, plot_width = 1120, 260, 108, 58, 680
    height = top + len(entries) * row_height + 48
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f6f8f4"/>',
        '<text x="44" y="48" font-family="Arial,sans-serif" font-size="27" font-weight="700" fill="#173e32">Held-out model comparison</text>',
        '<text x="44" y="76" font-family="Arial,sans-serif" font-size="14" fill="#5d7167">Accuracy and macro F1 on the untouched test split</text>',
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
    parts.append(f'<text x="{left}" y="{height-4}" font-family="Arial" font-size="12" fill="#64786e">Light green: accuracy   Dark green: macro F1</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def _write_markdown(report: dict[str, Any]) -> None:
    lines = [
        "# AgriLens model evaluation", "",
        f"Generated: {report['generated_at']}", "",
        "## Data and task", "",
        f"Dataset: [{report['dataset']['name']}]({report['dataset']['url']}) (license: {report['dataset']['license']}).",
        "Target: distinguish wheat relevant text (label 1) from other topics (label 0).",
        "The dataset card says the wheat relevance annotations were generated automatically with GPT-5 nano; treat them as weak labels, not human adjudication.",
        "Training uses the published train/validation/test partitions. Source article IDs do not overlap across the three partitions.", "",
        "## Test split results", "",
        "All values below are calculated from the held-out test split; no scores are filled in by hand.", "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |", "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in sorted(report["test_metrics"].items(), key=lambda item: item[1]["f1_macro"], reverse=True):
        lines.append(
            f"| {name.replace('_', ' ').title()} | {result['accuracy']:.3f} | {result['precision_macro']:.3f} | "
            f"{result['recall_macro']:.3f} | {result['f1_macro']:.3f} | {result['f1_weighted']:.3f} |"
        )
    lines.extend(["", "## Confusion matrix", "", "Rows are actual labels, columns are predicted labels. Label order: `Other topic`, `Wheat relevant`.", ""])
    for name, result in sorted(report["test_metrics"].items(), key=lambda item: item[1]["f1_macro"], reverse=True):
        lines.append(f"- **{name.replace('_', ' ').title()}:** `{result['confusion_matrix']}`")
    lines.extend([
        "", "## Dynamic feature fusion", "",
        "Keyword, statistical, and contextual classifiers produce separate class probability distributions. Each distribution is temperature-scaled on validation data. For each record, its normalized entropy sets a sample-specific confidence factor; validation macro F1 provides the component reliability prior. Confidence strength and reliability exponent are selected on the validation split. The resulting weights are normalized per sample and applied to the three probability distributions.",
        "", "Mean held-out fusion weights:", "",
    ])
    for name, value in report["fusion_weight_summary"].items():
        lines.append(f"- {name.title()}: mean {value['mean']:.3f}, range {value['min']:.3f}–{value['max']:.3f}")
    lines.extend([
        "", "## Limitations", "",
        "The source is a multilingual, chunk-level commodity relevance dataset. Labels are automated and the task only distinguishes wheat relevance from other topics. Aggregate metrics are not evidence of equal quality for every language or agricultural topic. This is not a general-purpose classifier for arbitrary crop, livestock, soil, or plant-disease categories.",
        "", "## Files", "",
        "- `model_evaluation.json`: full metrics, per-class reports, split sizes, and confusion matrices.",
        "- `model_evaluation.svg`: accuracy and macro-F1 comparison chart.",
        "- `../models/agri_fusion.joblib`: trained feature extractors and models.", "",
    ])
    MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8")


def train() -> dict[str, Any]:
    ensure_data()
    train_x, train_y, train_ids = read_split("train")
    val_x, val_y, val_ids = read_split("validation")
    test_x, test_y, test_ids = read_split("test")
    for split, labels in (("train", train_y), ("validation", val_y), ("test", test_y)):
        if set(np.unique(labels).tolist()) != {0, 1}:
            raise ValueError(f"The {split} split does not contain both expected labels 0 and 1.")
    overlap_counts = {
        "train_validation": len(set(train_ids) & set(val_ids)),
        "train_test": len(set(train_ids) & set(test_ids)),
        "validation_test": len(set(val_ids) & set(test_ids)),
    }
    if any(overlap_counts.values()):
        raise ValueError("Source article IDs overlap across train, validation, and test splits.")

    print(f"Fitting feature streams on {len(train_x):,} training records…", flush=True)
    word_vectorizer, char_vectorizer, contextual_model, train_word, train_context = fit_contextual(train_x, train_y)
    val_word = word_vectorizer.transform(val_x)
    val_context = hstack((val_word, char_vectorizer.transform(val_x)), format="csr", dtype=np.float32)
    test_word = word_vectorizer.transform(test_x)
    test_context = hstack((test_word, char_vectorizer.transform(test_x)), format="csr", dtype=np.float32)

    keyword_model = LogisticRegression(alpha=1.0 / 1.5, max_iter=600, class_weight="balanced", solver="lbfgs", random_state=42)
    keyword_model.fit(keyword_matrix(train_x), train_y)
    statistical_model = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, max_features=0.8, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42,
    )
    statistical_model.fit(statistic_matrix(train_x), train_y)

    # The validation set selects calibration and the sample-dependent ensemble prior.
    val_component_raw = {
        "keyword": keyword_model.predict_proba(keyword_matrix(val_x)),
        "statistical": statistical_model.predict_proba(statistic_matrix(val_x)),
        "contextual": contextual_model.predict_proba(val_context),
    }
    temperatures: dict[str, float] = {}
    reliabilities: dict[str, float] = {}
    val_components: dict[str, dict[str, Any]] = {}
    for name, probabilities in val_component_raw.items():
        candidates = (0.65, 0.8, 1.0, 1.25, 1.5, 1.8)
        temperature = min(candidates, key=lambda candidate: log_loss(val_y, softmax_temperature(probabilities, candidate), labels=[0, 1]))
        calibrated = softmax_temperature(probabilities, temperature)
        val_f1 = float(f1_score(val_y, calibrated.argmax(axis=1), average="macro", zero_division=0))
        temperatures[name] = float(temperature)
        reliabilities[name] = max(val_f1, 0.05)
        val_components[name] = {
            "macro_f1": round(val_f1, 6),
            "temperature": float(temperature),
            "reliability_prior": round(reliabilities[name], 6),
        }
    val_calibrated = {
        name: softmax_temperature(probs, temperatures[name])
        for name, probs in val_component_raw.items()
    }
    val_metrics = {name: score(val_y, probabilities.argmax(axis=1)) for name, probabilities in val_calibrated.items()}
    fusion_candidates = []
    for strength in (0.25, 0.5, 0.75, 1.0):
        for power in (1.0, 2.0, 4.0, 8.0):
            candidate, _ = fuse_probabilities(val_calibrated, reliabilities, strength, power)
            candidate_f1 = float(f1_score(val_y, candidate.argmax(axis=1), average="macro", zero_division=0))
            fusion_candidates.append((candidate_f1, strength, power))
    # Select fusion behavior on validation data only. Positive strength keeps the
    # weights sample-dependent after the untouched test set is evaluated.
    _, confidence_strength, reliability_power = max(fusion_candidates, key=lambda item: (item[0], -item[2], -item[1]))
    fusion_parameters = {"confidence_strength": confidence_strength, "reliability_power": reliability_power}
    val_fused, _ = fuse_probabilities(val_calibrated, reliabilities, **fusion_parameters)
    val_metrics["dynamic_fusion"] = score(val_y, val_fused.argmax(axis=1))

    # Independent comparison algorithms use the same train data and untouched test set.
    nb_model = ComplementNB(alpha=0.35)
    nb_model.fit(train_word, train_y)
    svm_model = LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=5000)
    svm_model.fit(train_context, train_y)
    test_component_raw = {
        "keyword": keyword_model.predict_proba(keyword_matrix(test_x)),
        "statistical": statistical_model.predict_proba(statistic_matrix(test_x)),
        "contextual": contextual_model.predict_proba(test_context),
    }
    test_calibrated = {
        name: softmax_temperature(probs, temperatures[name])
        for name, probs in test_component_raw.items()
    }
    test_fused, test_weights = fuse_probabilities(test_calibrated, reliabilities, **fusion_parameters)
    test_predictions = {
        "contextual_logistic": test_calibrated["contextual"].argmax(axis=1),
        "contextual_complement_nb": nb_model.predict(test_word),
        "contextual_linear_svm": svm_model.predict(test_context),
        "keyword_logistic": test_calibrated["keyword"].argmax(axis=1),
        "statistical_random_forest": test_calibrated["statistical"].argmax(axis=1),
        "dynamic_fusion": test_fused.argmax(axis=1),
    }
    test_metrics = {name: score(test_y, predictions) for name, predictions in test_predictions.items()}
    names = list(reliabilities)
    weight_matrix = np.column_stack([test_weights[name] for name in names])
    fusion_summary = {
        name: {
            "mean": round(float(np.mean(weight_matrix[:, index])), 6),
            "min": round(float(np.min(weight_matrix[:, index])), 6),
            "max": round(float(np.max(weight_matrix[:, index])), 6),
        }
        for index, name in enumerate(names)
    }

    model = {
        "model_version": "1.0.0",
        "labels": LABELS,
        "keyword_names": list(KEYWORD_GROUPS),
        "keyword_model": keyword_model,
        "statistical_model": statistical_model,
        "contextual_model": contextual_model,
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
        "temperatures": temperatures,
        "reliabilities": reliabilities,
        "fusion_parameters": fusion_parameters,
        "evaluation": None,
    }
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": "1.0.0",
        "training_environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "dataset": {
            "name": "FAO Data Lab AMIS Wheat Commodity Media Dataset",
            "url": DATASET_URL,
            "license": "MIT",
            "annotation_note": "Dataset card describes GPT-5 nano automated annotations.",
            "target": "wheat commodity relevance (0 = other topic, 1 = wheat relevant)",
            "language_scope": "Multilingual; language-specific scores are not reported by the source splits.",
        },
        "split_counts": {"train": len(train_x), "validation": len(val_x), "test": len(test_x)},
        "class_counts": {
            name: {LABELS[int(label)]: int(np.sum(labels == label)) for label in (0, 1)}
            for name, labels in (("train", train_y), ("validation", val_y), ("test", test_y))
        },
        "source_article_id_overlap": overlap_counts,
        "validation_component_metrics": val_components,
        "validation_metrics": val_metrics,
        "fusion_parameters": fusion_parameters,
        "test_metrics": test_metrics,
        "fusion_weight_summary": fusion_summary,
        "algorithm_details": {
            "contextual_logistic": "word and character TF-IDF features with Logistic Regression",
            "contextual_complement_nb": "word TF-IDF features with Complement Naive Bayes",
            "contextual_linear_svm": "word and character TF-IDF features with Linear SVM",
            "keyword_logistic": "reviewed multilingual agricultural keyword counts and presence indicators with Logistic Regression",
            "statistical_random_forest": "document length, lexical diversity, punctuation, digit, and keyword density features with Random Forest",
            "dynamic_fusion": "per-record entropy confidence weights over keyword, statistical, and contextual streams",
        },
    }
    model["evaluation"] = report
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(report)
    SVG_PATH.write_text(_svg_report(report), encoding="utf-8")
    print(f"Saved model: {MODEL_PATH.relative_to(ROOT)}", flush=True)
    print(f"Saved measured test report: {REPORT_PATH.relative_to(ROOT)}", flush=True)
    for name, result in sorted(test_metrics.items(), key=lambda item: item[1]["f1_macro"], reverse=True):
        print(f"{name:28s} accuracy={result['accuracy']:.4f} macro_f1={result['f1_macro']:.4f}", flush=True)
    return report


if __name__ == "__main__":
    try:
        train()
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        raise
