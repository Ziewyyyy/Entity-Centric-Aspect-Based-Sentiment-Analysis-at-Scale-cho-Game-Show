# End-to-End Quadruple Evaluation (V5)

Run from the project root with the trained V5 artifacts and the exact split used
for training (defaults: `data/repaired_v4`).

## 1. Check gold data (no model inference)

```powershell
.\.venv\Scripts\Activate.ps1
python -X utf8 evaluation/evaluate_quadruple.py --split val --check-data-only
```

The script checks comment IDs and normalized-text leakage across all five
datasets and train/val/test splits. It checks agreement between entity,
opinion and relation data, then joins aspect/sentiment by comment ID and
character offsets. Only outer whitespace is trimmed when joining label
rows to exporter-cleaned opinion spans. No span of a prediction is adjusted.
A positive gold relation without both class labels, or a label at an unknown
opinion offset, is an incomplete comment. The default strict policy stops
and writes `gold_audit.json` for such comments. Correct annotations first
(or explicitly use `--gold-policy exclude-comment` for **both** pipelines;
report the excluded count/IDs and the resulting evaluation subset). Duplicate
IDs across splits, contradictory labels, offset/text mismatches, and
inconsistent comment sets stop evaluation; they are never silently discarded.

### When comments have duplicate text across splits

The default `--leakage-policy strict` detects every normalized-text duplicate
group across train/val/test and writes `cross_split_duplicates.csv` and
`split_overlap.json` before stopping. The CSV lists original text, split,
comment ID, and task names in each group. For example:

```powershell
python -X utf8 evaluation/evaluate_quadruple.py --split val --check-data-only --run-id duplicate-audit
```

For a clean **filtered evaluation subset of already-trained V5 models**:

```powershell
python -X utf8 evaluation/evaluate_quadruple.py --split val --check-data-only --leakage-policy exclude-eval --run-id val-filter-audit
python -X utf8 evaluation/evaluate_quadruple.py --mode both --split val --leakage-policy exclude-eval --run-id val-filtered-v5
python -X utf8 evaluation/evaluate_quadruple.py --mode both --split test --leakage-policy exclude-eval --run-id test-filtered-v5
```

The option excludes all comments in the selected split whose normalized text
appears in any other split across any of the five tasks. The same comment IDs
are excluded from all selected task files in memory, for both models. No
annotation, JSONL split, model or weight is modified. Duplicate IDs and other
data integrity errors still stop evaluation. Use validation for configuration
selection and run test only after freezing configuration.

Report these scores as a filtered subset (or full split if none was removed);
include original and evaluated counts, exclusion counts, and overlap status.
This does not undo the potential effect of duplicate validation examples
on earlier model selection, nor make the original trained dataset clean.
For a fully clean experiment, deduplicate and re-split the merged labeled
dataset before retraining all models on the same new splits.

## 2. Run baseline on validation

```powershell
python -X utf8 evaluation/evaluate_quadruple.py --mode both --split val --run-id baseline-v5
```

Both modes run sequentially in separate processes to release GPU memory.
Stop active Uvicorn/model processes before running on a 4 GB GPU. No
Kafka, database, Spark, or API service is required. All serving paths point
to V5; the evaluator refuses old model paths or rule-based fallback.
The hybrid uses its current CRF confidence thresholds (defaults: 0.80)
and equal weights for SVM/LightGBM. The SVM's normalized decision scores
are not calibrated probabilities. The relation threshold is read from
the trained V5 config. Pure PhoBERT disables the optional opinion cascade.

## 3. Final test

Freeze thresholds, ensemble weights, annotation policy and model artifacts
using validation before evaluating the test split. Do not tune on test.

```powershell
python -X utf8 evaluation/evaluate_quadruple.py --mode both --split test --run-id final-v5
```

To run a single pipeline, use `--mode phobert` or `--mode hybrid` and a new
run ID. Existing output directories are never overwritten.

## Metric and output

A quadruple is correct iff (within the same comment) the Entity's exact
character span and type, Aspect, Opinion's exact character span, and
Sentiment are equal to gold and the Entity-Opinion link is positive.
Each distinct link is one tuple; multiple entities linked to the same
opinion count separately. Comments without gold links still count:
any predicted link is a false positive. Precision, recall and F1 are
micro-averaged using total TP, FP, FN, not averages of stage scores.
One wrong label/offset/link produces an unmatched predicted tuple and an
unmatched gold tuple. Inference sees raw text only.

`data/analysis/quadruple_v5/<split>/<run-id>/` includes:

- `gold_audit.json`: source SHA-256, coverage, leakage exclusions and any incomplete comments.
- `cross_split_duplicates.csv`, `split_overlap.json`: all normalized-text duplicate groups across splits.
- `phobert/metrics.json`, `hybrid/metrics.json`: exact micro metrics for
  entity, opinion, relation and quadruple, model file metadata, timing and
  threshold/configuration information.
- Per-mode `predictions.jsonl` and `errors.csv`: gold and predicted
  tuples, missing/spurious tuples and inference errors; the CSV uses
  UTF-8 BOM for Excel.
- `comparison.csv`, `comparison.json` for `--mode both`.

If serving raises on a comment, the evaluator counts it as an empty
prediction (not a skipped comment), records the exception, marks the run
as having inference errors, and returns a nonzero exit code. Resolve those
errors before reporting a successful final evaluation. A comparison with
an incomplete model run is not a valid final comparison.

Unit tests (synthetic data, no model weights):

```powershell
python -m unittest discover -s tests -p test_evaluate_quadruple.py -v
```
