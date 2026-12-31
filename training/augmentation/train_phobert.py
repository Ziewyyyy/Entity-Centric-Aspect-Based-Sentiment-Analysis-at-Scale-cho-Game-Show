"""Run a paired PhoBERT classification experiment without overwriting V5."""
import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("aspect", "sentiment"), required=True)
    p.add_argument("--variant", choices=("control", "oversampled"), required=True)
    p.add_argument("--data-root", type=Path, default=ROOT / "data/augmented/oversampling_v5")
    p.add_argument("--output-root", type=Path, default=ROOT / "models/oversampling_v5")
    p.add_argument("--analysis-root", type=Path, default=ROOT / "data/analysis/oversampling_v5")
    a = p.parse_args()
    data_root = a.data_root.resolve()
    dataset = data_root / a.variant / a.task
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["tasks"][a.task]["files"][a.variant]
    for split, sha in expected.items():
        if hashlib.sha256((dataset / f"{split}.jsonl").read_bytes()).hexdigest() != sha:
            raise ValueError(f"Dataset changed since preparation: {dataset}/{split}.jsonl")
    output = a.output_root.resolve() / a.variant / f"{a.task}_phobert"
    analysis = a.analysis_root.resolve() / a.variant / a.task
    for folder in (output, analysis):
        if folder.exists():
            raise FileExistsError(f"Refusing to overwrite {folder}")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    mod = importlib.import_module(f"training.train_{a.task}_v4")
    mod.DATA_DIR = dataset
    mod.OUTPUT_DIR = output
    mod.ANALYSIS_DIR = analysis
    # Same unweighted loss for both arms: do not accidentally count ROS plus
    # a different class-weighting policy as the isolated treatment.
    if a.task == "sentiment":
        mod.WEIGHT_MODE = "none"
    else:
        def unit_weights(rows):
            from collections import Counter
            counts = Counter(row["aspect"] for row in rows)
            if set(counts) != set(mod.LABELS):
                raise ValueError("Train must contain all aspect classes.")
            print("TRAIN CLASS DISTRIBUTION:", dict(counts))
            print("CLASS WEIGHTS: all 1.0 (paired experiment)")
            return mod.torch.ones(len(mod.LABELS), dtype=mod.torch.float32)
        mod.make_weights = unit_weights
    print(f"Random oversampling study: {a.task}/{a.variant}; unweighted loss")
    print(f"Data: {dataset}\nModel: {output}\nAnalysis: {analysis}")
    mod.main()


if __name__ == "__main__":
    main()
