#!/usr/bin/env python3
"""Audit and conservatively repair BIO entity JSONL annotations.

Only applies high-confidence dictionary/context corrections. All other
suspected inconsistencies are written to reports/manual_review.csv.
Original files are never modified.
"""
import argparse, csv, json, re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "original"
OUT = ROOT / "data" / "repaired"
REPORTS = ROOT / "reports"
TYPES = {"ARTIST", "TEAM", "PERFORMANCE", "SHOW"}

TEAM_CUE = re.compile(r"(?:^|\b)(?:team|đội|nhóm)\s*$", re.I)
ARTIST_CUES = re.compile(r"(?:^|\b)(?:ca sĩ|nghệ sĩ|anh|chị|bạn|em)\s*$", re.I)
PERF_CUES = re.compile(r"(?:^|\b)(?:bài|ca khúc|tiết mục|màn trình diễn|phần trình diễn|bản phối|bản live)\s*$", re.I)
SHOW_CUES = re.compile(r"(?:^|\b)(?:chương trình|show|mùa)\s*$", re.I)


def norm(s):
    return re.sub(r"\s+", " ", s.casefold()).strip()


def load_dict(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    alias_map = defaultdict(set)
    for section, typ in [("artists","ARTIST"),("teams","TEAM"),("performances","PERFORMANCE"),("shows","SHOW")]:
        for item in data.get(section, []):
            for alias in [item.get("canonical_name", ""), *item.get("aliases", [])]:
                if alias and len(alias.strip()) >= 4:
                    alias_map[norm(alias)].add(typ)
    return alias_map


def cue_type(text, start, end, entity_text, alias_map):
    # Keep context windows deliberately short: a distant word such as "đội"
    # must not change the type of a later, unrelated entity.
    before = text[max(0, start-18):start]
    types = alias_map.get(norm(entity_text), set())
    span_norm = norm(entity_text)

    # Strong local group cue: "team X", "đội X", "nhóm X".
    if TEAM_CUE.search(before) or re.match(r"^(?:team|nhóm)\s+", entity_text, re.I) or re.match(r"^đội\s+(?!trưởng\b)", entity_text, re.I):
        return "TEAM", "immediate team/đội/nhóm cue"

    # A dictionary artist alias should not be changed to PERFORMANCE just
    # because the nearby text contains a generic word like "bài".
    if "ARTIST" in types:
        if ARTIST_CUES.search(before):
            return "ARTIST", "artist dictionary alias with person cue"
        if len(types) == 1:
            return "ARTIST", "unique artist dictionary alias"
        return None, "alias overlaps multiple entity types"

    # Only strong work/performance cues can change a dictionary-known title.
    if PERF_CUES.search(before) and "PERFORMANCE" in types and len(types) == 1:
        return "PERFORMANCE", "immediate song/performance cue plus dictionary title"

    if SHOW_CUES.search(before) and "SHOW" in types:
        return "SHOW", "immediate show/program cue plus dictionary alias"

    # An unambiguous full show title is safe to normalize when it is not
    # simultaneously listed as another entity type.
    if types == {"SHOW"} and len(span_norm) >= 8:
        return "SHOW", "unique show dictionary alias"

    return None, "ambiguous/no high-confidence context"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--dictionary", type=Path, default=ROOT/"annotation"/"entity_dictionary.json")
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--reports", type=Path, default=REPORTS)
    args = ap.parse_args()
    aliases = load_dict(args.dictionary)
    args.output.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    audit_rows=[]; changes=[]; summaries={}
    for split in ("train", "val", "test"):
        src=args.source/f"{split}.jsonl"
        if not src.exists(): raise FileNotFoundError(src)
        records=[json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
        before=Counter(e["type"] for r in records for e in r.get("entities", []))
        for ri, rec in enumerate(records):
            text=rec["text"]
            for ei, ent in enumerate(rec.get("entities", [])):
                old=ent["type"]
                if old not in TYPES: raise ValueError(f"Unknown type {old} in {split}:{ri}")
                s,e=ent["start"],ent["end"]
                if not (0 <= s < e <= len(text)) or text[s:e] != ent["text"]:
                    raise ValueError(f"Bad entity offsets in {split}:{ri}: {ent}")
                proposed, reason=cue_type(text,s,e,ent["text"],aliases)
                if proposed and proposed != old and split == "train":
                    changes.append({"split":split,"record_index":ri,"comment_id":rec.get("comment_id",""),"text":text,"entity":ent["text"],"old_type":old,"new_type":proposed,"reason":reason})
                    ent["type"]=proposed
                elif proposed and proposed != old:
                    # Never auto-edit validation/test gold labels: doing so with
                    # heuristics can bias the reported generalization metrics.
                    audit_rows.append({"split":split,"record_index":ri,"comment_id":rec.get("comment_id",""),"text":text,"entity":ent["text"],"current_type":old,"dictionary_types":"|".join(sorted(aliases.get(norm(ent["text"]), set()))),"review_reason":f"suggested {proposed}: {reason}; manually adjudicate before changing gold split"})
                elif not proposed:
                    dict_types=sorted(aliases.get(norm(ent["text"]), set()))
                    if dict_types and (old not in dict_types or len(dict_types)>1):
                        audit_rows.append({"split":split,"record_index":ri,"comment_id":rec.get("comment_id",""),"text":text,"entity":ent["text"],"current_type":old,"dictionary_types":"|".join(dict_types),"review_reason":reason})
        after=Counter(e["type"] for r in records for e in r.get("entities", []))
        summaries[split]={"records":len(records),"entities_before":dict(before),"entities_after":dict(after)}
        (args.output/f"{split}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
    for name, rows in [("auto_corrections.csv",changes),("manual_review.csv",audit_rows)]:
        fields=list(rows[0]) if rows else (["split","record_index","comment_id","text","entity","old_type","new_type","reason"] if name.startswith("auto") else ["split","record_index","comment_id","text","entity","current_type","dictionary_types","review_reason"])
        with (args.reports/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (args.reports/"audit_summary.json").write_text(json.dumps({"splits":summaries,"automatic_corrections":len(changes),"manual_review_candidates":len(audit_rows),"note":"Conservative heuristics; manually review CSV before treating corrections as gold labels."},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"splits":summaries,"automatic_corrections":len(changes),"manual_review_candidates":len(audit_rows),"output":str(args.output),"reports":str(args.reports)},ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
