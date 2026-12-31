# Hybrid ABSA Pipeline

Branch: `feat/hybrid-absa-pipeline`

## Architecture

- Entity extraction: CRF primary; use PhoBERT Entity for the whole comment if no span is found or the minimum predicted-token marginal confidence is below `ABSA_ENTITY_CRF_THRESHOLD`.
- Opinion extraction: CRF primary; use PhoBERT Opinion for the whole comment if no span is found or minimum span confidence is below `ABSA_OPINION_CRF_THRESHOLD`.
- Relation: existing PhoBERT relation classifier.
- Aspect: TF-IDF + SVM and TF-IDF + LightGBM, equal-weight probability voting.
- Sentiment: TF-IDF + SVM and TF-IDF + LightGBM, equal-weight probability voting.

The two voting models are loaded from existing joblib artifacts. Aspect and sentiment weights are initially fixed at 0.5/0.5; tune/select weights on validation before final test evaluation. This branch does not retrain models or modify datasets.

## Required artifacts

- `models/baselines/entity_crf_v5/model.joblib`
- `models/baselines/opinion_crf_v5/model.joblib`
- `models/baselines_v5/aspect_tfidf_svm/model.joblib`
- `models/baselines_v5/aspect_tfidf_lightgbm/model.joblib`
- `models/baselines_v5/sentiment_tfidf_svm/model.joblib`
- `models/baselines_v5/sentiment_tfidf_lightgbm/model.joblib`
- V5 PhoBERT Entity, Opinion and Relation directories/tokenizers (`models/{entity,opinion,relation}_phobert_v5`). Pure PhoBERT also uses `models/{aspect,sentiment}_phobert_v5`.

Train all artifacts on the same adjudicated dataset version and split before reporting results. Do not mix V4 models with V5 datasets without retraining.

## Install / run

```powershell
python -m pip install sklearn-crfsuite joblib pandas lightgbm
$env:ABSA_PIPELINE_MODE = "hybrid"
$env:ABSA_ENTITY_CRF_THRESHOLD = "0.80"
$env:ABSA_OPINION_CRF_THRESHOLD = "0.80"
$env:ABSA_STRICT_MODELS = "1"
python -X utf8 -m uvicorn serving.app:app --host 127.0.0.1 --port 8001
```

Set `ABSA_PIPELINE_MODE=phobert` (or remove it) to keep the existing pipeline. Hybrid mode is strict and does not silently fall back to the rule-based engine if artifacts are missing.

Optional model path overrides: `ABSA_ENTITY_CRF_MODEL`, `ABSA_OPINION_CRF_MODEL`, `ABSA_ASPECT_SVM_MODEL`, `ABSA_ASPECT_LIGHTGBM_MODEL`, `ABSA_SENTIMENT_SVM_MODEL`, `ABSA_SENTIMENT_LIGHTGBM_MODEL`.

## Important evaluation notes

- Thresholds must be selected using validation data only, then frozen before evaluating test.
- Current fallback policy replaces the whole comment's CRF span set with PhoBERT when CRF confidence is low. This avoids unsafe span merging/duplicates. Span-level fallback can be evaluated later as a separate experiment.
- CRF confidence is the minimum token marginal among tokens in the decoded span; the comment-level decision uses the minimum span confidence.
- Soft voting averages probability vectors after aligning class labels. For LinearSVC, softmax is applied to decision scores as a practical score normalization, not calibrated probability. Consider calibration on validation before claiming calibrated confidence.
- Aspect/sentiment baseline training scripts use gold upstream spans (and sentiment uses gold aspect). In production Hybrid inference, they receive predicted upstream spans/aspects. End-to-end evaluation is required to measure this distribution shift.
- The current aspect training script's label list includes legacy `EDITING`; the serving ensemble only supports the current 11-label schema. Retrain/normalize artifacts consistently on the adjudicated 11-aspect dataset before enabling Hybrid.
- This is the model-serving hybrid pipeline; Kafka/Spark streaming topology is unchanged.

## End-to-end evaluation

See [End-to-End Quadruple Evaluation](../evaluation/README_quadruple.md) for data validation, separate-process comparison of PhoBERT and Hybrid V5, and final test instructions.
