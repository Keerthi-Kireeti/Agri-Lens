# AgriLens model evaluation

Generated: 2026-12-15T04:14:07.408065+00:00

## Data and task

Dataset: [FAO Data Lab AMIS Wheat Commodity Media Dataset](https://huggingface.co/datasets/faodl/amis-agri-wheat) (license: MIT).
Target: distinguish wheat relevant text (label 1) from other topics (label 0).
The dataset card says the wheat relevance annotations were generated automatically with GPT-5 nano; treat them as weak labels, not human adjudication.
Training uses the published train/validation/test partitions. Source article IDs do not overlap across the three partitions.

## Test split results

All values below are calculated from the held-out test split; no scores are filled in by hand.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Dynamic Fusion | 0.835 | 0.825 | 0.839 | 0.829 | 0.836 |
| Contextual Logistic | 0.833 | 0.823 | 0.830 | 0.826 | 0.834 |
| Contextual Linear Svm | 0.833 | 0.823 | 0.829 | 0.825 | 0.834 |
| Statistical Random Forest | 0.752 | 0.748 | 0.762 | 0.747 | 0.755 |
| Keyword Logistic | 0.701 | 0.779 | 0.757 | 0.700 | 0.695 |
| Contextual Complement Nb | 0.661 | 0.671 | 0.680 | 0.659 | 0.666 |

## Confusion matrix

Rows are actual labels, columns are predicted labels. Label order: `Other topic`, `Wheat relevant`.

- **Dynamic Fusion:** `[[385, 85], [41, 251]]`
- **Contextual Logistic:** `[[397, 73], [54, 238]]`
- **Contextual Linear Svm:** `[[399, 71], [56, 236]]`
- **Statistical Random Forest:** `[[338, 132], [57, 235]]`
- **Keyword Logistic:** `[[243, 227], [1, 291]]`
- **Contextual Complement Nb:** `[[282, 188], [70, 222]]`

## Dynamic feature fusion

Keyword, statistical, and contextual classifiers produce separate class probability distributions. Each distribution is temperature-scaled on validation data. For each record, its normalized entropy sets a sample-specific confidence factor; validation macro F1 provides the component reliability prior. Confidence strength and reliability exponent are selected on the validation split. The resulting weights are normalized per sample and applied to the three probability distributions.

Mean held-out fusion weights:

- Keyword: mean 0.155, range 0.134–0.189
- Statistical: mean 0.275, range 0.236–0.333
- Contextual: mean 0.570, range 0.491–0.623

## Limitations

The source is a multilingual, chunk-level commodity relevance dataset. Labels are automated and the task only distinguishes wheat relevance from other topics. Aggregate metrics are not evidence of equal quality for every language or agricultural topic. This is not a general-purpose classifier for arbitrary crop, livestock, soil, or plant-disease categories.

## Files

- `model_evaluation.json`: full metrics, per-class reports, split sizes, and confusion matrices.
- `model_evaluation.svg`: accuracy and macro-F1 comparison chart.
- `../models/agri_fusion.joblib`: trained feature extractors and models.
