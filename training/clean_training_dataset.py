"""Audit/filter all five ABSA JSONL datasets without changing text or offsets.
Run from repository root: python training/clean_training_dataset.py [--apply]
Default is audit only. Requires the existing V4 training dependencies.
"""
import argparse
import importlib.util
import json
import re
import shutil
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASKS = ('entity', 'opinion', 'relation', 'aspect', 'sentiment')
SPLITS = ('test', 'val', 'train')  # Preserve held-out examples first.


def load_module(name):
    spec = importlib.util.spec_from_file_location('audit_' + name, ROOT / 'training' / f'train_{name}_v4.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def normalized_key(text, preprocess):
    return ' '.join(unicodedata.normalize('NFC', preprocess(text)).casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Back up and filter the datasets')
    args = parser.parse_args()
    from preprocessing.clean_comments import clean_text
    from transformers import AutoTokenizer
    mods = {name: load_module(name) for name in TASKS}
    root = ROOT / 'data' / 'repaired_v4'
    rows = {}
    occurrences = defaultdict(set)
    texts = defaultdict(set)
    reasons = defaultdict(set)
    unexpected = []
    duplicate_rows = set()
    for task in TASKS:
        for split in SPLITS:
            path = Path(mods[task].DATA_DIR) / f'{split}.jsonl'
            records = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
            rows[task, split] = (path, records)
            seen = {}
            for i, row in enumerate(records):
                cid, text = row['comment_id'], row['text']
                if not isinstance(cid, str) or not cid.strip() or not isinstance(text, str):
                    raise ValueError(f'Invalid ID/text in {path}:{i+1}')
                occurrences[cid].add(split)
                texts[cid].add(text)
                signature = json.dumps(row, sort_keys=True, ensure_ascii=False)
                # Aspect/sentiment can legitimately have multiple opinions per ID.
                key = cid if task in ('entity', 'opinion', 'relation') else (cid, row['start'], row['end'])
                if key in seen:
                    if seen[key] == signature:
                        duplicate_rows.add((task, split, i))
                    else:
                        reasons[cid].add(f'{task}: conflicting duplicate record')
                else:
                    seen[key] = signature
    for cid, variants in texts.items():
        if len(variants) != 1:
            reasons[cid].add('conflicting text for same comment_id')
        if len(occurrences[cid]) != 1:
            reasons[cid].add('comment_id appears in multiple splits')
    tokenizers = {}
    for task in ('relation', 'aspect', 'sentiment'):
        m = mods[task]
        tok = AutoTokenizer.from_pretrained(m.MODEL_NAME, use_fast=False)
        markers = m.MARKERS if task == 'relation' else ([m.MARK_START, m.MARK_END] if task == 'aspect' else [m.OP_START, m.OP_END])
        tok.add_special_tokens({'additional_special_tokens': list(markers)})
        tokenizers[task] = tok
    for (task, split), (_, records) in rows.items():
        m = mods[task]
        print(f'Auditing {task}/{split}: {len(records)}', flush=True)
        for i, row in enumerate(records):
            cid = row['comment_id']
            if cid in reasons or (task, split, i) in duplicate_rows:
                continue
            try:
                if task in ('entity', 'opinion'):
                    m.encode_record(row)
                    continue
                if task == 'relation':
                    m.rc.validate_record(row)
                    inputs = [m.tu.build_relation_input(p['text'], p['entity'], p['opinion']) for p in m.make_pairs([row])]
                elif task == 'aspect':
                    context, opinion = m.prepare_input(row)
                    inputs = [f'{context} </s> {opinion}']
                else:
                    inputs = [m.build_input(row)]
                for value in inputs:
                    length = len(tokenizers[task].encode(value, add_special_tokens=True, truncation=False))
                    if length > m.MAX_LENGTH:
                        reasons[cid].add(f'{task}: {length} tokens > {m.MAX_LENGTH}')
            except ValueError as exc:
                msg = str(exc)
                if re.search(r'Sequence too long|exceeds MAX_LENGTH', msg, re.I):
                    reasons[cid].add(f'{task}: {msg}')
                else:
                    unexpected.append({'task': task, 'split': split, 'comment_id': cid, 'error': msg})
    # Deduplicate only after rejecting invalid/overlong IDs, preserving test > val > train.
    groups = defaultdict(list)
    for cid, variants in texts.items():
        if cid in reasons:
            continue
        key = normalized_key(next(iter(variants)), clean_text)
        if not key:
            reasons[cid].add('empty normalized text')
        else:
            groups[key].append(cid)
    for ids in groups.values():
        ids.sort(key=lambda cid: (SPLITS.index(next(iter(occurrences[cid]))), cid))
        for cid in ids[1:]:
            reasons[cid].add('duplicate normalized text; kept ' + ids[0])
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report = {'mode': 'apply' if args.apply else 'audit', 'removed_ids': {cid: sorted(v) for cid, v in sorted(reasons.items())}, 'unexpected_errors': unexpected, 'files': {}}
    outputs = {}
    for (task, split), (path, records) in rows.items():
        kept = [r for i, r in enumerate(records) if r['comment_id'] not in reasons and (task, split, i) not in duplicate_rows]
        outputs[path] = kept
        report['files'][f'{task}/{split}'] = {'before': len(records), 'after': len(kept), 'removed': len(records)-len(kept)}
    report_path = root / f'cleaning_report_{stamp}.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Report:', report_path)
    print(json.dumps(report['files'], indent=2))
    print('Removed unique IDs:', len(reasons))
    if unexpected:
        raise SystemExit('Unexpected encoding/annotation errors found. No dataset modified. See report.')
    if not args.apply:
        print('Audit only. Run with --apply to filter.')
        return
    if any(not records for records in outputs.values()):
        raise SystemExit('A split would become empty. No dataset modified.')
    backup = root.parent / f'repaired_v4_backup_{stamp}'
    shutil.copytree(root, backup)
    staged = []
    try:
        for path, records in outputs.items():
            tmp = path.with_name(path.name + '.cleaning.tmp')
            tmp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf-8')
            staged.append((tmp, path))
        for tmp, path in staged:
            tmp.replace(path)
    except BaseException:
        for path in outputs:
            shutil.copy2(backup / path.relative_to(root), path)
        raise
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
    print('Backup:', backup)
    print('Done. Train from these splits; splitting again may restore removed IDs.')


if __name__ == '__main__':
    main()
