# Aspect Weighted Soft Voting Ensemble

Combines the existing PhoBERT, TF-IDF + LinearSVC, and TF-IDF + LightGBM artifacts.

## Branch
`feat/aspect-weighted-ensemble`

## Required local artifacts

The repository ignores `models/`; provision these trained artifacts locally:

- `models/aspect_phobert_v4/`
- `models/baselines/aspect_tfidf_svm/model.joblib`
- `models/baselines/aspect_tfidf_lightgbm/model.joblib`

Dataset:
`data/repaired_v4/aspect/{train,val,test}.jsonl`

## Run

```powershell
git fetch origin
git switch feat/aspect-weighted-ensemble
python -m pip install torch transformers underthesea scikit-learn joblib lightgbm pandas
python -X utf8 training/ensemble_aspect.py
```

Optional paths:
```powershell
python -X utf8 training/ensemble_aspect.py --phobert-dir models/aspect_phobert_v4 --svm models/baselines/aspect_tfidf_svm/model.joblib --lightgbm models/baselines/aspect_tfidf_lightgbm/model.joblib
```

## Method

- PhoBERT: softmax probabilities from the sequence classifier.
- LightGBM: `predict_proba`.
- LinearSVC: decision scores transformed with temperature-scaled softmax. This is a score normalization, not a calibrated probability; tune/check the temperature on a held-out calibration split before making strong probability claims.
- Search weight combinations on validation Macro-F1 only, with `w_phobert + w_svm + w_lightgbm = 1`.
- Evaluate the selected weights once on test.

Default grid step is 0.1. Use `--step 0.05` for a finer validation search. The output is written to `data/analysis/aspect_ensemble/metrics.json`; the script refuses to overwrite an existing output directory.

## Important

This is an offline evaluation script, not yet wired into the FastAPI serving pipeline. It assumes the three base artifacts were trained using the same 11-label schema and compatible Aspect input convention. Do not compare with earlier baseline numbers unless dataset split hashes, preprocessing and label order match. Test data is never used to select weights.
