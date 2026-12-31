
import json
import hashlib
import re
import unicodedata
from pathlib import Path
from collections import defaultdict

ROOT = Path("data/repaired_v4")

FILES = [
    ROOT / "train.jsonl",
    ROOT / "opinion/train.jsonl",
    ROOT / "relation/train.jsonl",
    ROOT / "aspect/train.jsonl",
    ROOT / "sentiment/train.jsonl",
]

OUT = Path("data/analysis/train_duplicate_audit")
OUT.mkdir(parents=True, exist_ok=True)


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s+", " ", text.strip())
    return text.casefold()


def inspect(path):
    if not path.exists():
        print(f"MISSING: {path}")
        return

    groups = defaultdict(list)
    ids = defaultdict(list)

    for line_no, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue

        row = json.loads(line)
        cid = str(row.get("comment_id", ""))
        text = row.get("text", "")

        key = hashlib.sha256(
            normalize(text).encode("utf-8")
        ).hexdigest()

        groups[key].append({
            "line": line_no,
            "comment_id": cid,
            "text": text,
            "row": row,
        })
        ids[cid].append(line_no)

    duplicate_groups = []
    for key, records in groups.items():
        if len(records) > 1:
            duplicate_groups.append({
                "group_id": key,
                "records": records,
                "distinct_ids": len({
                    x["comment_id"] for x in records
                }),
            })

    duplicate_ids = {
        cid: lines for cid, lines in ids.items()
        if cid and len(lines) > 1
    }

    output = {
        "file": str(path),
        "total_rows": sum(map(len, groups.values())),
        "duplicate_text_groups": len(duplicate_groups),
        "duplicate_comment_ids": len(duplicate_ids),
        "groups": duplicate_groups,
        "duplicate_ids": duplicate_ids,
    }

    name = path.parent.name + "_" + path.name.replace(".jsonl", "")
    dest = OUT / f"{name}_duplicates.json"

    dest.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nFILE: {path}")
    print(f"Rows: {output['total_rows']}")
    print(f"Duplicate text groups: {len(duplicate_groups)}")
    print(f"Duplicate IDs: {len(duplicate_ids)}")
    print(f"Report: {dest}")


for file in FILES:
    inspect(file)

print("\nAUDIT COMPLETED. No dataset was modified.")
