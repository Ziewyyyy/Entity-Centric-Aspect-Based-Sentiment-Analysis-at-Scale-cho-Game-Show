"""Prepare paired classification datasets: clean control vs random oversampling.

Only train is changed. Validation/test are copied byte-for-byte. Repeated rows
retain the real comment ID and offsets and carry explicit replica provenance.
"""
import argparse
import hashlib
import json
import random
import shutil
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
TASKS = ("entity", "opinion", "relation", "aspect", "sentiment")
CLASS_TASKS = ("aspect", "sentiment")
ASPECTS = {"VOCAL", "DANCE", "PERFORMANCE", "VISUAL", "PERSONALITY", "INTERACTION",
           "CONTENT", "PRODUCTION", "GENERAL", "POPULARITY", "AWARD_RESULT"}
LABELS = {"aspect": ASPECTS, "sentiment": {"NEG", "NEU", "POS"}}


def norm(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    raw = path.read_bytes()
    return raw, [json.loads(line) for line in raw.decode("utf-8-sig").split("\n") if line.strip()]


def cid(row):
    if row.get("comment_id") is None or not str(row["comment_id"]).strip():
        raise ValueError("Empty comment_id")
    return str(row["comment_id"])


def validate_classifier(row, task):
    text, start, end = row["text"], row["start"], row["end"]
    if (type(start) is not int or type(end) is not int or
            not 0 <= start < end <= len(text) or text[start:end] != row["opinion"]
            or not row["opinion"].strip()):
        raise ValueError(f"Bad opinion offsets: {task}/{cid(row)}")
    if row["aspect"] not in ASPECTS or row[task] not in LABELS[task]:
        raise ValueError(f"Bad label: {task}/{cid(row)}")
    if "augmentation" in row:
        raise ValueError("Input must be original data, not previously augmented")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def scan(source):
    raw, rows, text_by_id = {}, {}, {}
    by_split = {part: defaultdict(set) for part in SPLITS}
    ids_by_split = {part: set() for part in SPLITS}
    for task in TASKS:
        for part in SPLITS:
            path = source / (f"{part}.jsonl" if task == "entity" else f"{task}/{part}.jsonl")
            content, values = read(path)
            raw[task, part] = content
            rows[task, part] = values
            for row in values:
                key, text = cid(row), row["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Invalid text: {task}/{part}/{key}")
                if text_by_id.setdefault(key, text) != text:
                    raise ValueError(f"Inconsistent text for ID {key}")
                by_split[part][norm(text)].add(key)
                ids_by_split[part].add(key)
                if task in CLASS_TASKS:
                    validate_classifier(row, task)
    if (set(by_split["val"]) & set(by_split["test"]) or
            ids_by_split["val"] & ids_by_split["test"]):
        raise ValueError("Validation/test overlap: resolve before using a fixed held-out split.")

    # Every classifier train row whose comment (ID or normalized text) occurs
    # in any held-out task is removed from BOTH arms, not from validation/test.
    heldout_text = set(by_split["val"]) | set(by_split["test"])
    heldout_ids = ids_by_split["val"] | ids_by_split["test"]
    overlap = set()
    for text, ids in by_split["train"].items():
        if text in heldout_text:
            overlap.update(ids)
        overlap.update(ids & heldout_ids)

    # Keep one original comment ID per normalized train text. Prefer the most
    # classifier rows to retain annotation coverage; stable ID tie-break.
    coverage = Counter(cid(r) for task in CLASS_TASKS for r in rows[task, "train"])
    within = set()
    duplicate_groups = []
    for text, ids in sorted(by_split["train"].items()):
        eligible = ids - overlap
        if len(eligible) > 1:
            keep = min(eligible, key=lambda key: (-coverage[key], key))
            dropped = sorted(eligible - {keep})
            within.update(dropped)
            duplicate_groups.append({"kept_comment_id": keep, "dropped_comment_ids": dropped})
    return raw, rows, {"heldout_overlap_ids": sorted(overlap),
                       "within_train_duplicate_ids": sorted(within),
                       "within_train_duplicate_groups": duplicate_groups}


def control_rows(rows, task, drop):
    unique = {}
    excluded = Counter()
    for row in rows:
        key = cid(row)
        if key in drop:
            excluded["removed_comment_rows"] += 1
            continue
        span = (key, row["start"], row["end"])
        if span in unique:
            old = unique[span]
            if (old["text"], old["opinion"], old["aspect"], old[task]) != (
                    row["text"], row["opinion"], row["aspect"], row[task]):
                raise ValueError(f"Conflicting duplicate span: {task}/{span}")
            excluded["duplicate_span_rows"] += 1
            continue
        unique[span] = row
    return list(unique.values()), dict(excluded)


def oversample(rows, task, ratio, max_multiplier, seed):
    if not 0 < ratio <= 1 or max_multiplier < 1:
        raise ValueError("Ratio must be in (0,1], multiplier must be >= 1")
    groups = defaultdict(list)
    for row in rows:
        groups[row[task]].append(row)
    if set(groups) != LABELS[task]:
        raise ValueError(f"Missing train classes for {task}: {sorted(LABELS[task] - set(groups))}")
    counts = {label: len(group) for label, group in sorted(groups.items())}
    largest = max(counts.values())
    # Round up so the requested minority-to-majority ratio is reached unless capped.
    import math
    target_floor = math.ceil(largest * ratio)
    rng = random.Random(seed)
    output = list(rows)
    targets = {}
    replica_id = 0
    for label, group in sorted(groups.items()):
        target = max(len(group), min(target_floor, len(group) * max_multiplier))
        targets[label] = target
        for row in rng.choices(group, k=target - len(group)):
            replica_id += 1
            output.append(dict(row, augmentation={"method": "random_oversampling",
                                                   "source_comment_id": cid(row),
                                                   "source_start": row["start"],
                                                   "source_end": row["end"],
                                                   "replica_id": f"{task}-{replica_id:07d}"}))
    return output, {"before": counts, "target": targets,
                    "after": dict(sorted(Counter(r[task] for r in output).items())),
                    "added_rows": replica_id}


def prepare(source, output, aspect_ratio=0.30, sentiment_ratio=0.35, max_multiplier=3, seed=42):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if output == source or source in output.parents:
        raise ValueError("Output must be outside source dataset")
    raw, rows, audit = scan(source)
    drop = set(audit["heldout_overlap_ids"]) | set(audit["within_train_duplicate_ids"])
    manifest = {"source": str(source), "method": "random_oversampling",
                "seed": seed, "ratios": {"aspect": aspect_ratio, "sentiment": sentiment_ratio},
                "max_multiplier": max_multiplier, "cleanup": audit,
                "source_sha256": {f"{task}/{split}": digest(v) for (task, split), v in raw.items()},
                "tasks": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".oversampling-", dir=output.parent))
    try:
        for task, ratio in (("aspect", aspect_ratio), ("sentiment", sentiment_ratio)):
            control, removed = control_rows(rows[task, "train"], task, drop)
            augmented, stats = oversample(control, task, ratio, max_multiplier, seed)
            stats.update(original_train_rows=len(rows[task, "train"]), control_train_rows=len(control),
                         oversampled_train_rows=len(augmented), removed=removed,
                         heldout_rows={part: len(rows[task, part]) for part in ("val", "test")},
                         files={})
            for variant, train in (("control", control), ("oversampled", augmented)):
                folder = temp / variant / task
                folder.mkdir(parents=True)
                write_rows(folder / "train.jsonl", train)
                for part in ("val", "test"):
                    (folder / f"{part}.jsonl").write_bytes(raw[task, part])
                stats["files"][variant] = {
                    part: digest((folder / f"{part}.jsonl").read_bytes()) for part in SPLITS
                }
            manifest["tasks"][task] = stats
            print(f"{task.upper()}: {stats['control_train_rows']} -> {stats['oversampled_train_rows']} train rows")
            for label in stats["before"]:
                print(f"  {label}: {stats['before'][label]} -> {stats['after'][label]}")
        (temp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    print(f"Saved: {output}")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ROOT / "data/repaired_v4")
    p.add_argument("--output-root", type=Path, default=ROOT / "data/augmented/oversampling_v5")
    p.add_argument("--aspect-ratio", type=float, default=0.30)
    p.add_argument("--sentiment-ratio", type=float, default=0.35)
    p.add_argument("--max-multiplier", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    prepare(a.data_root, a.output_root, a.aspect_ratio, a.sentiment_ratio, a.max_multiplier, a.seed)


if __name__ == "__main__":
    main()
