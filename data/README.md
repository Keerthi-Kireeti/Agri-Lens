# Dataset provenance

The three parquet files in this directory are the published train, validation, and test partitions of the [FAO Data Lab AMIS Wheat Commodity Media Dataset](https://huggingface.co/datasets/faodl/amis-agri-wheat). They contain agricultural news text chunks and one binary target label:

- `0` — not primarily wheat relevant (other topic)
- `1` — primarily wheat relevant

| Split | Records | Other topic | Wheat relevant |
|---|---:|---:|---:|
| Train | 3,622 | 2,163 | 1,459 |
| Validation | 759 | 486 | 273 |
| Test | 762 | 470 | 292 |

The source article identifier is used to verify that the published partitions are disjoint. It is excluded from model input. The classifier is trained on multilingual text; the source splits do not provide language-specific performance measurements.

The dataset card states that wheat-relevance labels were produced automatically with GPT-5 nano. They should be treated as weak labels rather than manually verified ground truth. The dataset card identifies the dataset license as MIT. The underlying news text may retain rights held by the original publishers; review the dataset card and original source terms before redistribution beyond this project.

Citation and source: [FAO Data Lab dataset card](https://huggingface.co/datasets/faodl/amis-agri-wheat). The project includes the published parquet files for reproducibility. `python -m ml.train` downloads them again from the card's public repository if any are missing.
