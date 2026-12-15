# Architecture and workflow

## System architecture

```mermaid
flowchart LR
    Browser[Responsive dashboard]
    API[FastAPI routes]
    Fusion[Sample-dependent probability fusion]
    K[Keyword Logistic Regression]
    S[Statistical Random Forest]
    C[Contextual word and character TF-IDF Logistic Regression]
    DB[(SQLite history and document metadata)]
    FS[(Local uploaded documents)]
    R[Measured model report and charts]

    Browser -->|text, TXT, PDF, DOCX| API
    API --> K
    API --> S
    API --> C
    K --> Fusion
    S --> Fusion
    C --> Fusion
    Fusion -->|label, probabilities, features, weights| API
    API --> DB
    API --> FS
    API --> Browser
    API --> R
```

## Classification and fusion workflow

```mermaid
flowchart TD
    Input[Text or extracted document text]
    Clean[Unicode normalization, URL and markup removal, whitespace cleanup]
    Split[Published train, validation, and test partitions]
    Streams[Keyword, statistical, and contextual feature streams]
    Validate[Validation calibration and reliability]
    Dynamic[Per-record entropy confidence and normalized weights]
    Prediction[Fused wheat relevance probabilities]
    Persist[Prediction history and uploaded document storage]
    Evaluate[Held-out metrics, confusion matrices, comparison chart]

    Input --> Clean --> Streams --> Dynamic --> Prediction --> Persist
    Split --> Streams
    Streams --> Validate --> Dynamic
    Split --> Evaluate
```

The contextual stream is learned from word unigrams/bigrams and character 2–5 grams. It is a local n-gram model rather than a hosted or pretrained embedding service. The keyword lexicon is explicit and multilingual; the statistical stream uses document length, lexical diversity, text structure, and agricultural term counts.

For component `j` and record `i`, the current weight is proportional to:

`validation_macro_f1(j) ^ selected_power × ((1 − selected_strength) + selected_strength × entropy_confidence(i, j))`

Weights are normalized across the three component models for each record. Temperature scaling and the power/strength pair are selected using validation records. The test split is reserved for the reported final comparison.

## Consolidated phase checklist

| Phase | Status | Evidence |
|---|---|---|
| 1. Complete ML pipeline | Complete | Three feature streams, four comparison algorithms, validation-calibrated fusion, saved model, held-out report |
| 2. Backend and database | Complete | FastAPI routes, SQLite history/documents, validated upload and search paths |
| 3. Frontend | Complete | Responsive overview, text analysis, feature weights, document library, history, and model evaluation |
| 4. Integration and testing | Complete | API, model, storage, retrieval, history, static assets, and validation tests |
| 5. Finalization and deployment | Complete | README, data provenance, diagrams, Docker files, measured report, clean-environment install check |

## Known scope limits

The roadmap did not include a separate abstract or class taxonomy. The model therefore uses the source dataset's wheat relevance binary labels. The source labels are automated, the corpus is multilingual, and the evaluation report gives aggregate metrics only. This build should not be presented as validated for other agricultural subject categories or for each language independently.
