 # Opinion cascade

PhoBERT first; minimum first-subword predicted BIO softmax probability across extracted spans is compared to the threshold. If no span or any span is below threshold, replace all opinions with CRF predictions. No confidence calibration or merging. Other tasks unchanged.

```powershell
python -m pip install sklearn-crfsuite joblib seqeval
$env:ABSA_OPINION_CASCADE = "1"
$env:ABSA_OPINION_CASCADE_THRESHOLD = "0.80"
$env:ABSA_STRICT_MODELS = "1"
$env:ABSA_LAZY_LOAD = "0"
python -X utf8 -m uvicorn serving.app:app --host 127.0.0.1 --port 8001
```

Requires models/opinion_phobert_v4 and models/baselines/opinion_crf/model.joblib (override CRF path with ABSA_OPINION_CRF_MODEL). Disabled by default. Cascade metadata is internal to predictor; API schema unchanged. Tune threshold on validation, compare span F1 and end-to-end latency on held-out test. PhoBERT always runs, so fallback adds computation. High-confidence omissions may go undetected. CRF can worsen predictions. Runtime not yet tested.
