# Architecture and workflow

## System architecture

```mermaid
flowchart LR
    Browser[Responsive dashboard]
    API[FastAPI routes]
    Fusion[Per-input topic score fusion]
    K[Keyword multi-label models]
    S[Statistical multi-label models]
    C[Contextual word and character TF-IDF models]
    DB[(SQLite analysis and document metadata)]
    FS[(Local uploaded documents)]
    R[Measured evaluation report]

    Browser -->|text, TXT, PDF, DOCX| API
    API --> K
    API --> S
    API --> C
    K --> Fusion
    S --> Fusion
    C --> Fusion
    Fusion -->|seven independent scores and selected topics| API
    API --> DB
    API --> FS
    API --> Browser
    R --> Browser
```

## Classification flow

```mermaid
flowchart TD
    Input[Text or extracted document text]
    Clean[Unicode normalization and cleanup]
    Labels[Seven overlapping weak-label targets from source metadata]
    Fit[Keyword, statistical, and contextual multi-label estimators]
    Validate[Validation calibration, thresholds, and reliability]
    Dynamic[Per-record confidence-adjusted component weights]
    Scores[Independent score for each agricultural topic]
    Review[Selected topics or Needs review]
    Persist[Prediction history and uploaded document storage]
    Test[Untouched test metrics against source-derived labels]

    Input --> Clean --> Fit --> Dynamic --> Scores --> Review --> Persist
    Labels --> Fit
    Fit --> Validate --> Dynamic
    Labels --> Test
```

The topics are crops, livestock, soil and water, weather, pests and disease, farm inputs, and markets and policy. Each topic has its own binary classifier in each feature stream. A document may receive multiple topics. Probabilities are independent and do not sum to one; if no score clears its validation-selected topic threshold, the application returns `Needs review`.

The contextual stream uses word unigrams/bigrams and character 2–5 grams. The keyword stream uses seven reviewable topic lexicons. The statistical stream uses document length, lexical diversity, punctuation, numeric content, and topic-term density.

For each input and component, binary entropy is averaged over the seven topic scores to estimate component certainty. A validation macro-F1 reliability prior is combined with that certainty, then normalized over the keyword, statistical, and contextual streams. The same input-specific component weights are applied to each topic's independent score. Validation records select temperature scaling, thresholds, confidence strength, and reliability power. The test records are reserved for final evaluation.

## Scope and limitations

The current training corpus is the English subset of permissive (CC0 and CC BY) records from the CGIAR Agrifood Research Corpus. Crop/livestock labels combine structured tags with existing keywords; the other topic labels use the existing keyword metadata and a versioned, explicit term map in `ml/pipeline.py`. Missing metadata is treated as negative. The corpus card says some tags are automatically assigned and that the corpus is not an evaluation benchmark. Model metrics therefore describe agreement with these weak source labels, not expert-reviewed or field-validated accuracy. See [data/README.md](../data/README.md) and the generated report for counts and the exact run.

## Five-phase project checklist

| Phase | Status | Evidence |
|---|---|---|
| 1. Complete ML pipeline | Complete | Seven-output estimators, dynamic fusion, validation thresholds, model artifact, held-out report |
| 2. Backend and database | Complete | FastAPI classification/upload APIs, migrated multi-topic history, document search and retrieval |
| 3. Frontend | Complete | Responsive seven-topic dashboard, feature scores, dynamic weights, document library, history, evaluation |
| 4. Integration and testing | Complete | API tests cover multi-topic scoring, fusion, validation, upload, storage, search, and history |
| 5. Finalization and deployment | Complete | README, data provenance, architecture diagram, reports, Docker configuration, local run instructions |
