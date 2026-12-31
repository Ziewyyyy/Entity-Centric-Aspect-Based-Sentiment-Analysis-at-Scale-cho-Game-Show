# Random Oversampling — ABSA V5 classification study

This is a paired **Aspect/Sentiment classification** experiment, not an
end-to-end augmentation of the entity/opinion/relation dataset. It keeps
the user's V5 files/models unchanged.

## 1. Prepare paired datasets

From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -X utf8 training/augmentation/oversampling.py
```

All five tasks under `data/repaired_v4` are scanned for split overlap.
Validation/test must not overlap each other. Both experiment arms remove
train comments whose ID or NFC/case/whitespace-normalized text occurs in
either held-out split, and keep one ID per repeated train text (most
available classifier rows, then deterministic ID order). Identical
duplicate opinion spans are removed; conflicting labels stop preparation.
Only Aspect/Sentiment train files are produced; the original val/test
files are copied byte-for-byte. This is a controlled classifier study;
it does not retroactively fix the original five trained models.

Default minority targets: Aspect floor 30% of majority count; Sentiment
35%; no class gets more than 3x its initial count; no majority rows are
removed for balancing. These are predeclared starting parameters, not
proven optimums. Same random seed (42). Each sampled row is identical to
its source except `augmentation` metadata; original comment ID and
character offsets are preserved. No paraphrases or new annotations.

Output:

- `data/augmented/oversampling_v5/control/{aspect,sentiment}/`
- `data/augmented/oversampling_v5/oversampled/{aspect,sentiment}/`
- `data/augmented/oversampling_v5/manifest.json`: original/filtered/augmented counts, per-class counts, excluded IDs, seed, SHA-256 hashes.

No overwrite. To try other parameters, specify a new `--output-root` and
use the same root for subsequent training. Select any parameters using
validation only. Do not choose based on test results.

## 2. PhoBERT controlled comparison (start with Sentiment)

```powershell
python -X utf8 training/augmentation/train_phobert.py --task sentiment --variant control
python -X utf8 training/augmentation/train_phobert.py --task sentiment --variant oversampled
python -X utf8 training/augmentation/compare_phobert.py --task sentiment

python -X utf8 training/augmentation/train_phobert.py --task aspect --variant control
python -X utf8 training/augmentation/train_phobert.py --task aspect --variant oversampled
python -X utf8 training/augmentation/compare_phobert.py --task aspect
```

Train sequentially on the 4GB GPU. The wrapper uses the same local
training implementation/hyperparameters for each pair (including any
local compatibility fixes), with unweighted loss **in both arms** to
isolate oversampling instead of simultaneously changing class weights.
Thus do not compare against the old weighted V5 scores as the controlled
baseline. Training runs have different numbers of rows/optimization
steps because the oversampling arm is larger, but use the same epochs
and other training settings. The existing trainers report test metrics
after training; run both fixed configurations and do not tune on test.

Model artifacts: `models/oversampling_v5/<variant>/<task>_phobert/`.
Analysis: `data/analysis/oversampling_v5/<variant>/<task>/`.
Comparison CSV verifies both test prediction sets cover the same original
test rows, then gives macro F1, accuracy, and per-label F1 differences.

## 3. Optional SVM/LightGBM experiments

Both variants use the same parameter search grid without class_weight
and select a model on validation. Aspect loader permits only explicitly
marked, identical train replicas with real source IDs when the option
is supplied (otherwise existing strict behaviour is preserved).

```powershell
python training/baselines/train_sentiment_baseline.py --model both --class-weight-mode none --data-dir data/augmented/oversampling_v5/control/sentiment --output-dir models/oversampling_v5/control/baselines
python training/baselines/train_sentiment_baseline.py --model both --class-weight-mode none --data-dir data/augmented/oversampling_v5/oversampled/sentiment --output-dir models/oversampling_v5/oversampled/baselines

python training/baselines/train_aspect_baseline.py --model both --class-weight-mode none --data-dir data/augmented/oversampling_v5/control/aspect --output-root models/oversampling_v5/control/baselines
python training/baselines/train_aspect_baseline.py --model both --class-weight-mode none --allow-oversampling --data-dir data/augmented/oversampling_v5/oversampled/aspect --output-root models/oversampling_v5/oversampled/baselines
```

Keep V5 serving paths unchanged until a separate validated deployment.
These augmented files must not be fed to the end-to-end gold evaluator:
intentional same-train replicas are classification training samples,
not additional independent comments.

## Tests (no trained models required)

```powershell
python -m unittest discover -s tests -p test_random_oversampling.py -v
```
