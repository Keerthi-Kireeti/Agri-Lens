# AgriLens model evaluation

Generated: 2026-12-15T05:22:06.394665+00:00

## Dataset and target

Dataset: [CGIAR Agrifood Research Corpus (permissive CC0 / CC BY partitions)](https://huggingface.co/datasets/CGIAR/agrifood-research-corpus). Training text is limited to the corpus partitions labeled permissive (CC0 and CC BY); records are filtered to English.
Target topics: Crops, Livestock, Soil & water, Weather, Pests & disease, Farm inputs, Markets & policy.
Crop/livestock positives combine structured tags with existing corpus keywords. The remaining topic positives come from existing corpus keywords matched by the versioned topic rules in `ml/pipeline.py`. Missing tags are treated as negative for training, so these are weak labels. Metrics measure agreement with these metadata-derived labels, not expert review or real-world correctness.
Documents are separated into deterministic train, validation, and test partitions by source record ID. The test split is untouched during fitting, threshold selection, and fusion selection.

## Source label counts

| Topic | Train positives | Validation positives | Test positives |
|---|---:|---:|---:|
| Crops | 7074 | 1566 | 1485 |
| Livestock | 4886 | 1070 | 1053 |
| Soil & water | 2810 | 648 | 631 |
| Weather | 5133 | 1152 | 1105 |
| Pests & disease | 2041 | 431 | 426 |
| Farm inputs | 1733 | 373 | 387 |
| Markets & policy | 7665 | 1601 | 1612 |

## Held-out test results

Multilabel accuracy is exact-match accuracy: all seven predicted labels must match for a record to count as correct. Macro precision, recall, and F1 are averaged across the seven positive topic labels.

| Model | Exact match | Macro precision | Macro recall | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|---:|
| Contextual Logistic | 0.413 | 0.702 | 0.796 | 0.745 | 0.762 |
| Contextual Linear Svm | 0.433 | 0.746 | 0.738 | 0.742 | 0.759 |
| Dynamic Fusion | 0.395 | 0.695 | 0.798 | 0.741 | 0.758 |
| Statistical Random Forest | 0.284 | 0.589 | 0.768 | 0.664 | 0.688 |
| Contextual Complement Nb | 0.278 | 0.597 | 0.734 | 0.654 | 0.684 |
| Keyword Logistic | 0.244 | 0.572 | 0.744 | 0.646 | 0.676 |

## Per-topic results for dynamic fusion

| Topic | Precision | Recall | F1 | Test positives | Confusion matrix (actual rows, predicted columns) |
|---|---:|---:|---:|---:|---:|
| Crops | 0.793 | 0.896 | 0.841 | 1485 | `[[2129, 347], [155, 1330]]` |
| Livestock | 0.819 | 0.883 | 0.850 | 1053 | `[[2703, 205], [123, 930]]` |
| Soil & water | 0.665 | 0.758 | 0.708 | 631 | `[[3089, 241], [153, 478]]` |
| Weather | 0.700 | 0.794 | 0.744 | 1105 | `[[2481, 375], [228, 877]]` |
| Pests & disease | 0.719 | 0.721 | 0.720 | 426 | `[[3415, 120], [119, 307]]` |
| Farm inputs | 0.557 | 0.705 | 0.623 | 387 | `[[3357, 217], [114, 273]]` |
| Markets & policy | 0.608 | 0.831 | 0.702 | 1612 | `[[1486, 863], [272, 1340]]` |

## Dynamic feature fusion

Keyword, statistical, and contextual models each return seven independent Bernoulli scores. For each record, normalized binary entropy averaged across the seven topics estimates each stream's confidence. Validation macro F1 supplies a reliability prior. The learned per-record weights are normalized and fused independently for each topic. Validation data selects probability temperatures, topic thresholds, confidence strength, and reliability power.

Mean held-out fusion weights:

- Keyword: mean 0.200, range 0.057–0.408
- Statistical: mean 0.297, range 0.063–0.537
- Contextual: mean 0.504, range 0.234–0.823

## Limits and safe interpretation

The source corpus is research-heavy, multilingual, and its crop/livestock tags are automatically assigned. Keyword tags may be incomplete. This is a weakly supervised English topic router, not a human-validated benchmark or an agronomic advice system. Topic scores are independent and do not sum to 100%; no selected topics means the text needs review. The application should be evaluated on a manually labeled, representative sample before operational use.

## Artifacts

- `model_evaluation.json`: split details, source-label counts, thresholds, per-topic metrics, confusion matrices, and fusion weights.
- `model_evaluation.svg`: comparison chart.
- `../models/agri_fusion.joblib`: trained feature extractors and models.
