"""Offline, single-dataset ABSA annotation consistency audit (Python 3.10+).
Requires scikit-learn; no LLM calls. Scores are screening proxies, not accuracy/IAA.
Uses character TF-IDF retrieval + token alignment + conservative context gating.
"""
import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTITY_TYPES = {"ARTIST", "TEAM", "SHOW", "PERFORMANCE"}
ASPECTS = {"GENERAL", "VOCAL", "DANCE", "PERFORMANCE", "VISUAL",
           "PERSONALITY", "INTERACTION", "CONTENT", "PRODUCTION", "EDITING",
           "POPULARITY", "AWARD_RESULT"}
SENTIMENTS = {"POS", "NEG", "NEU"}
RELATION = "HAS_OPINION"


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON array")
        return data


def annotator_id(annotation):
    who = annotation.get("completed_by")
    if isinstance(who, dict):
        who = who.get("id") or who.get("email")
    return None if who is None else str(who)


def submitted(task):
    return [a for a in task.get("annotations", [])
            if not a.get("was_cancelled") and not a.get("skipped")
            and isinstance(a.get("result"), list)]


def annotators(tasks):
    return {annotator_id(a) for t in tasks for a in submitted(t)
            if annotator_id(a) is not None}


@dataclass
class Labels:
    text: str
    entities: set = field(default_factory=set)
    opinions: set = field(default_factory=set)
    aspects: dict = field(default_factory=dict)
    sentiments: dict = field(default_factory=dict)
    relations: set = field(default_factory=set)
    warnings: Counter = field(default_factory=Counter)

    def add_span(self, start, end, surface, label):
        if (type(start) is not int or type(end) is not int or
                not 0 <= start < end <= len(self.text) or
                self.text[start:end] != surface):
            raise ValueError(f"offset/text mismatch: {start}:{end} {surface!r}")
        if label not in ENTITY_TYPES | {"OPINION"}:
            raise ValueError(f"unknown span label: {label!r}")
        span = (start, end, label)
        target = self.opinions if label == "OPINION" else self.entities
        if span in target:
            self.warnings["duplicate_span"] += 1
        target.add(span)
        return span

    def add_choice(self, span, kind, value):
        target, allowed = ((self.aspects, ASPECTS) if kind == "aspect"
                           else (self.sentiments, SENTIMENTS))
        if span not in self.opinions:
            raise ValueError(f"{kind} must belong to an OPINION")
        if value not in allowed:
            raise ValueError(f"unknown {kind}: {value!r}")
        if span in target and target[span] != value:
            raise ValueError(f"conflicting {kind} choices on {span}")
        target[span] = value

    def add_relation(self, source, target, label):
        if label != RELATION:
            raise ValueError(f"unknown relation type: {label!r}")
        # Match project's export_relations.py: normalize orientation.
        if source in self.opinions and target in self.entities:
            source, target = target, source
            self.warnings["reversed_relation_normalized"] += 1
        if source not in self.entities or target not in self.opinions:
            raise ValueError("relation must connect entity and opinion")
        self.relations.add((source, target))

    def complete(self):
        for spans in (self.entities, self.opinions):
            last_end = 0
            for start, end, _ in sorted(spans):
                if start < last_end:
                    raise ValueError("overlapping spans within entity/opinion group")
                last_end = end
        return self

    def full_tuples(self):
        return {(e, o, self.aspects[o], self.sentiments[o])
                for e, o in self.relations
                if o in self.aspects and o in self.sentiments}


def from_ls(text, result):
    labels = Labels(text)
    ids = {}
    for r in result:
        if r.get("type") != "labels":
            continue
        v = r["value"]
        names = v.get("labels", [])
        if len(names) != 1:
            raise ValueError("expected one label per span")
        rid = r["id"]
        if rid in ids:
            raise ValueError(f"duplicate region id: {rid}")
        ids[rid] = labels.add_span(v["start"], v["end"], v["text"], names[0])
    for r in result:
        typ, name = r.get("type"), r.get("from_name")
        if typ == "choices" and name in {"aspect", "sentiment"}:
            v = r["value"]
            values = v.get("choices", [])
            if not values:
                continue
            if len(values) != 1 or r["id"] not in ids:
                raise ValueError(f"invalid {name} region/choices")
            span = ids[r["id"]]
            for key, expected in (("start", span[0]), ("end", span[1]),
                                  ("text", text[span[0]:span[1]])):
                if key in v and v[key] != expected:
                    raise ValueError(f"{name} span mismatch: {r['id']}")
            labels.add_choice(span, name, values[0])
        elif typ == "relation":
            names = r.get("labels") or []
            if not names:
                names = [RELATION]
                labels.warnings["unlabeled_relation_normalized"] += 1
            if len(names) != 1:
                raise ValueError("expected one relation label")
            # LS may represent the arrow using direction=left.
            a, b = r["from_id"], r["to_id"]
            if r.get("direction") == "left":
                a, b = b, a
            labels.add_relation(ids[a], ids[b], names[0])
    return labels.complete()



import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

METRICS = ("entity", "opinion_boundary", "aspect", "sentiment", "relation")
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
ACTION_PREFIX = re.compile(r"^(?:hát|hat|nhảy|nhay|rap|trình\s+diễn|trinh\s+dien)\s+(?=\S)", re.I)
NEGATION = re.compile(r"(?:^|\s)(?:không|chưa|chẳng|chả|khong|chua)\s*$", re.I)
DICT_GROUPS = {"artists": "ARTIST", "teams": "TEAM",
               "performances": "PERFORMANCE", "shows": "SHOW"}


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).casefold().split())


def tokens(text):
    return [(norm(m.group()), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def token_key(text):
    return tuple(t[0] for t in tokens(text))


def dictionary_types(path):
    mapping = defaultdict(set)
    if not path or not path.is_file():
        return mapping
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    for group, label in DICT_GROUPS.items():
        entries = data.get(group, [])
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, str):
                names = [entry]
            elif isinstance(entry, dict):
                aliases = entry.get("aliases") or []
                names = [entry.get("canonical_name") or entry.get("canonical")] + (
                    aliases if isinstance(aliases, list) else [aliases])
            else:
                continue
            for name in names:
                if isinstance(name, str) and token_key(name):
                    mapping[token_key(name)].add(label)
    return mapping


def label_data(path, who):
    tasks = records(path)
    docs, problems, seen = {}, [], set()
    total = Counter()
    for idx, task in enumerate(tasks, 1):
        data = task.get("data") or {}
        cid = str(data.get("comment_id") or f"task:{task.get('id', idx)}")
        text = data.get("text")
        total["input_tasks"] += 1
        selected = [a for a in submitted(task) if who is None or annotator_id(a) == who]
        if not selected:
            total["not_submitted_or_not_selected"] += 1
            continue
        if len(selected) != 1:
            total["multiple_annotations"] += 1
            problems.append({"comment_id": cid, "text": text, "rule": "multiple_annotations",
                             "detail": "Specify --annotator to select one submitted annotation."})
            continue
        if cid in seen:
            total["duplicate_id"] += 1
            problems.append({"comment_id": cid, "text": text, "rule": "duplicate_id",
                             "detail": "Later duplicate excluded."})
            continue
        seen.add(cid)
        try:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("missing/empty text")
            doc = from_ls(text, selected[0]["result"])
            # Guideline disallows entity/opinion overlaps too.
            if any(e[0] < o[1] and o[0] < e[1] for e in doc.entities for o in doc.opinions):
                raise ValueError("entity overlaps opinion")
            docs[cid] = doc
            total["valid_comments"] += 1
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            total["invalid_comments"] += 1
            problems.append({"comment_id": cid, "text": text, "rule": "invalid_annotation",
                             "detail": str(exc)})
    return docs, problems, total


def surface(doc, span):
    return doc.text[span[0]:span[1]]


def mask_vocab(docs, dictionary):
    vocab = set(dictionary)
    for doc in docs.values():
        vocab.update(token_key(surface(doc, s)) for s in doc.entities)
    by_first = defaultdict(list)
    for key in vocab:
        if key and any(c.isalnum() for c in "".join(key)):
            by_first[key[0]].append(key)
    for key in by_first:
        by_first[key].sort(key=lambda x: (-len(x), x))
    return by_first


def masked_tokens(text, vocab):
    raw = tokens(text)
    words = [t[0] for t in raw]
    result = []
    i = 0
    while i < len(raw):
        match = next((k for k in vocab.get(words[i], ())
                      if tuple(words[i:i + len(k)]) == k), None)
        if match:
            j = i + len(match)
            # Generic slot; label types are not used to create the alignment.
            result.append(("<ent>", raw[i][1], raw[j - 1][2]))
            i = j
        else:
            result.append(raw[i])
            i += 1
    return result


def nearest_pairs(raw, masked, threshold, top_k):
    """Union of top-k lexical neighbors in raw and entity-masked views.
    Sparse matrix multiplication in blocks; no dense N x N allocation.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    pairs = {}
    for view, corpus in (("raw", raw), ("masked", masked)):
        if not any(s.strip() for s in corpus):
            continue
        try:
            mat = TfidfVectorizer(analyzer="char", ngram_range=(2, 4),
                                  lowercase=False, dtype=np.float32).fit_transform(corpus)
        except ValueError:
            continue
        for start in range(0, len(corpus), 128):
            similarities = (mat[start:start + 128] @ mat.T).tocsr()
            for row in range(similarities.shape[0]):
                n = start + row
                lo, hi = similarities.indptr[row:row + 2]
                neighbors = [(float(v), int(j)) for j, v in
                             zip(similarities.indices[lo:hi], similarities.data[lo:hi])
                             if j != n and v + 1e-6 >= threshold]
                neighbors.sort(key=lambda x: (-x[0], x[1]))
                for value, j in neighbors[:top_k]:
                    p = tuple(sorted((n, j)))
                    scores = pairs.setdefault(p, {})
                    scores[view] = max(scores.get(view, 0), min(1.0, value))
    # Include exact normalized-text and exact template neighbors independently
    # (single-character comments may have no TF-IDF n-grams).
    for view, corpus in (("raw", raw), ("masked", masked)):
        groups = defaultdict(list)
        for i, text in enumerate(corpus):
            if text:
                groups[text].append(i)
        for group in groups.values():
            for pos, i in enumerate(group):
                # Same bounded-neighbor budget, not all possible duplicate pairs.
                for j in group[pos + 1:pos + 1 + top_k]:
                    pairs.setdefault((i, j), {})[view] = 1.0
    return pairs


def span_positions(span, stream):
    return frozenset(i for i, (_, start, end) in enumerate(stream)
                     if start < span[1] and span[0] < end)


def full_tokens(span, indices, stream):
    if not indices:
        return False
    # Include all non-whitespace characters inside first and last aligned token.
    return (span[0] == stream[min(indices)][1] and span[1] == stream[max(indices)][2])



def add_local_candidates(pairs, ids, docs, streams, window, top_k):
    """Find identical token windows around labeled spans in other comments.
    Scan all text, not just annotated spans on the other side. These pairs
    are not assigned an artificial whole-comment cosine similarity.
    """
    anchors = defaultdict(set)
    words = [[t[0] for t in stream] for stream in streams]
    for i, cid in enumerate(ids):
        doc = docs[cid]
        for span in doc.entities | doc.opinions:
            indices = span_positions(span, streams[i])
            if not indices:
                continue
            lo, hi = min(indices), max(indices) + 1
            if span in doc.opinions:
                prefix = ACTION_PREFIX.match(norm(surface(doc, span)))
                if prefix:
                    core_key = token_key(ACTION_PREFIX.sub("", norm(surface(doc, span))))
                    if core_key and len(core_key) < hi - lo:
                        lo = hi - len(core_key)
            key = tuple(words[i][max(0, lo - window):hi + window])
            # Require meaningful shared context, not just a person or a single
            # adjective. Limit long windows for bounded retrieval costs.
            if 3 <= len(key) <= 20 and sum(
                    t != "<ent>" and any(c.isalnum() for c in t) for t in key) >= 2:
                anchors[key].add(i)
    if not anchors:
        return pairs
    lengths = sorted({len(k) for k in anchors})
    matches = defaultdict(set)
    for i, seq in enumerate(words):
        for width in lengths:
            for start in range(len(seq) - width + 1):
                key = tuple(seq[start:start + width])
                if key in anchors:
                    matches[key].add(i)
    for key, sources in anchors.items():
        group = sorted(matches[key])
        for i in sorted(sources):
            # Bounded deterministic sample of nearby indices in the group;
            # do not systematically select only the first few comments.
            alternatives = sorted((j for j in group if i != j),
                                  key=lambda j: (abs(i - j), j))[:top_k]
            for j in alternatives:
                pairs.setdefault(tuple(sorted((i, j))), {})["local"] = True
    return pairs


def groups_in_block(a_spans, b_spans, a_stream, b_stream, block):
    """Components of overlapping aligned spans; skip spans crossing block boundaries."""
    left, right, size = block
    entries = []
    unsafe = set()
    for side, spans, stream, offset in (
            ("a", a_spans, a_stream, left), ("b", b_spans, b_stream, right)):
        for span in sorted(spans):
            indices = span_positions(span, stream)
            local = {k - offset for k in indices if offset <= k < offset + size}
            if not local:
                continue
            if len(local) != len(indices):
                unsafe.update(local)
                continue
            entries.append((side, span, frozenset(local), full_tokens(span, indices, stream)))
    while entries:
        component = [entries.pop(0)]
        positions = set(component[0][2])
        changed = True
        while changed:
            changed = False
            for item in entries[:]:
                if positions & item[2]:
                    positions.update(item[2])
                    component.append(item)
                    entries.remove(item)
                    changed = True
        if not positions & unsafe:
            yield component, positions


def local_context(ta, tb, left, right, lo, hi, window):
    """Require identical surrounding masked tokens; preserve negation and action cues."""
    return (ta[max(0, left + lo - window):left + hi + window] ==
            tb[max(0, right + lo - window):right + hi + window])


def metric_row(counts, metric):
    c = counts.get(metric, Counter())
    n, good = c["checked"], c["consistent"]
    return {"checked": n, "consistent": good, "potential_conflicts": n - good,
            "score": good / n if n else None}


def show_spans(doc, spans):
    return [{"text": surface(doc, s), "start": s[0], "end": s[1], "label": s[2]}
            for s in spans]


def as_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def evaluate_pair(cid_a, cid_b, a, b, sa, sb, scores, dictionary, window, conflict_rows):
    ta, tb = [t[0] for t in sa], [t[0] for t in sb]
    same_template = ta == tb
    # Don't infer equivalent review context from a bare shared entity.
    if not same_template and (sum(t != "<ent>" and any(c.isalnum() for c in t) for t in ta) < 2
                              or sum(t != "<ent>" and any(c.isalnum() for c in t) for t in tb) < 2):
        return None
    if same_template and not any(t != "<ent>" and any(c.isalnum() for c in t) for t in ta):
        if norm(a.text) != norm(b.text):
            return None
    counts = defaultdict(Counter)
    shared_entity, shared_opinion = [], []
    score = max((scores[k] for k in ("raw", "masked") if k in scores), default=None)
    base = {"comment_id_a": cid_a, "comment_id_b": cid_b, "text_a": a.text,
            "text_b": b.text, "similarity": round(score, 6) if score is not None else None,
            "same_masked_template": same_template,
            "local_context_candidate": bool(scores.get("local"))}

    def record(metric, consistent, detail, av, bv):
        counts[metric]["checked"] += 1
        counts[metric]["consistent"] += int(consistent)
        if not consistent:
            conflict_rows[metric].append({**base, "reason": detail,
                                          "label_a": as_json(av), "label_b": as_json(bv)})

    for left, right, size in SequenceMatcher(None, ta, tb, autojunk=False).get_matching_blocks():
        if not size:
            continue
        for metric, a_spans, b_spans in (
                ("entity", a.entities, b.entities),
                ("opinion_boundary", a.opinions, b.opinions)):
            for component, positions in groups_in_block(a_spans, b_spans, sa, sb,
                                                         (left, right, size)):
                lo, hi = min(positions), max(positions) + 1
                if not same_template and not local_context(ta, tb, left, right, lo, hi, window):
                    continue
                aa = [c for c in component if c[0] == "a"]
                bb = [c for c in component if c[0] == "b"]
                av, bv = [c[1] for c in aa], [c[1] for c in bb]
                # One-to-one extraction and identical projected boundaries.
                aligned = False
                if len(aa) == len(bb) == 1 and aa[0][2] == bb[0][2]:
                    if aa[0][3] and bb[0][3]:
                        aligned = True
                    # A dictionary mask may cover more than the annotation.
                    # Equal relative boundaries and same surface still agree.
                    elif norm(surface(a, av[0])) == norm(surface(b, bv[0])):
                        al, ar = min(aa[0][2]) + left, max(aa[0][2]) + left
                        bl, br = min(bb[0][2]) + right, max(bb[0][2]) + right
                        aligned = (av[0][0] - sa[al][1], sa[ar][2] - av[0][1]) == (
                            bv[0][0] - sb[bl][1], sb[br][2] - bv[0][1])
                # An ambiguous dictionary alias may mask different opinion
                # wording; don't treat that as equivalent opinion spans.
                if metric == "opinion_boundary" and len(aa) == len(bb) == 1 and any(
                        ta[left + pos] == "<ent>" for pos in positions):
                    if norm(surface(a, av[0])) != norm(surface(b, bv[0])):
                        continue
                if not aligned:
                    record(metric, False, "missing_or_different_span_boundary",
                           show_spans(a, av), show_spans(b, bv))
                    # A classic v1.0 vs v1.1 action-prefix mismatch can still
                    # have the same evaluation core; compare attributes below.
                if metric == "entity":
                    if not aligned:
                        continue
                    e, f = av[0], bv[0]
                    key_a, key_b = token_key(surface(a, e)), token_key(surface(b, f))
                    da, db = dictionary.get(key_a, set()), dictionary.get(key_b, set())
                    # Distinct entities can legitimately have different types.
                    # Compare types only for same surface or independently
                    # known same-class aliases. For other substitutions, skip
                    # type check (do not claim consistency).
                    comparable_type = (key_a == key_b or
                                       (len(da) == 1 and da == db))
                    if not comparable_type:
                        continue
                    record(metric, e[2] == f[2], "different_entity_type",
                           show_spans(a, av), show_spans(b, bv))
                    if e[2] == f[2]:
                        shared_entity.append((e, f))
                else:
                    if aligned:
                        record(metric, True, "", show_spans(a, av), show_spans(b, bv))
                    if len(aa) != 1 or len(bb) != 1:
                        continue
                    o, p = av[0], bv[0]
                    core_a = ACTION_PREFIX.sub("", norm(surface(a, o)))
                    core_b = ACTION_PREFIX.sub("", norm(surface(b, p)))
                    # No aspect/sentiment comparisons across different wording,
                    # negation, intensifiers or changed activity context.
                    if core_a != core_b:
                        continue
                    for attribute, am, bm in (("aspect", a.aspects, b.aspects),
                                              ("sentiment", a.sentiments, b.sentiments)):
                        if o in am and p in bm:
                            record(attribute, am[o] == bm[p], "different_" + attribute,
                                   {"opinion": show_spans(a, [o])[0], attribute: am[o]},
                                   {"opinion": show_spans(b, [p])[0], attribute: bm[p]})
                    if aligned:
                        shared_opinion.append((o, p))
    # Only compare relations on equivalent full templates and mapped endpoints.
    # At least one side must have the relation; all-negative pairs do not
    # contribute inflated agreement.
    if same_template:
        for e, f in shared_entity:
            for o, p in shared_opinion:
                ra, rb = (e, o) in a.relations, (f, p) in b.relations
                if ra or rb:
                    record("relation", ra == rb, "different_entity_opinion_link",
                           {"entity": show_spans(a, [e])[0],
                            "opinion": show_spans(a, [o])[0], "has_opinion": ra},
                           {"entity": show_spans(b, [f])[0],
                            "opinion": show_spans(b, [p])[0], "has_opinion": rb})
    return base, counts


def audit_guideline(docs, dictionary, problems):
    rules = Counter()
    for cid, doc in docs.items():
        def flag(rule, span, detail):
            rules[rule] += 1
            problems.append({"comment_id": cid, "text": doc.text,
                             "rule": rule, "detail": detail,
                             "span": surface(doc, span) if span else "",
                             "start": span[0] if span else "", "end": span[1] if span else ""})
        for span in sorted(doc.entities):
            value = surface(doc, span)
            expected = dictionary.get(token_key(value), set())
            if len(expected) == 1 and span[2] not in expected:
                flag("dictionary_type_candidate", span, f"actual={span[2]}; dictionary={next(iter(expected))}")
            if value.strip() != value or not any(c.isalnum() for c in value):
                flag("suspicious_entity_boundary", span, "outer whitespace or no alphanumeric character")
        for op in sorted(doc.opinions):
            value = surface(doc, op)
            m = ACTION_PREFIX.match(norm(value))
            if m:
                flag("opinion_action_prefix_v1_1", op,
                     "Check whether action verb belongs outside Opinion: " + m.group().strip())
            if NEGATION.search(doc.text[max(0, op[0] - 15):op[0]]) and not re.match(r"^(?:không|chưa|chẳng|chả|khong|chua)(?:\s|$)", norm(value)):
                flag("possible_missing_negation", op, "Negation directly before the selected span")
            if value.strip() != value:
                flag("opinion_outer_whitespace", op, "Outer whitespace")
            if op not in doc.aspects:
                flag("missing_aspect", op, "No aspect choice")
            if op not in doc.sentiments:
                flag("missing_sentiment", op, "No sentiment choice")
        for rule, n in doc.warnings.items():
            rules[rule] += n
            problems.append({"comment_id": cid, "text": doc.text,
                             "rule": rule, "detail": f"{n} occurrence(s), normalized by parser"})
    return rules


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        # Prevent formulas in untrusted YouTube text from executing in Excel.
        def safe(value):
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                return "'" + value
            return value
        writer.writerows({k: safe(v) for k, v in row.items()} for row in rows)


def run(args):
    docs, problems, dataset = label_data(args.input, args.annotator)
    dictionary = dictionary_types(args.dictionary)
    vocab = mask_vocab(docs, dictionary)
    rules = audit_guideline(docs, dictionary, problems)
    ids = sorted(docs)
    streams = [masked_tokens(docs[cid].text, vocab) for cid in ids]
    raw = [" ".join(t[0] for t in tokens(docs[cid].text)) for cid in ids]
    masked = [" ".join(t[0] for t in s) for s in streams]
    candidates = sorted(add_local_candidates(
        nearest_pairs(raw, masked, args.threshold, args.top_k),
        ids, docs, streams, args.context_window, args.top_k).items())
    pair_rows, conflicts, summed = [], defaultdict(list), defaultdict(Counter)
    compared_ids = set()
    per_comment = defaultdict(lambda: defaultdict(Counter))
    for (i, j), scores in candidates:
        out = evaluate_pair(ids[i], ids[j], docs[ids[i]], docs[ids[j]], streams[i], streams[j],
                            scores, dictionary, args.context_window, conflicts)
        if out is None:
            continue
        base, stats = out
        row = {**base, "raw_similarity_if_selected": scores.get("raw"),
               "masked_similarity_if_selected": scores.get("masked")}
        n = 0
        for metric in METRICS:
            summary = metric_row(stats, metric)
            row[metric + "_checked"] = summary["checked"]
            row[metric + "_score"] = summary["score"]
            n += summary["checked"]
            summed[metric].update(stats.get(metric, {}))
            for cid in (ids[i], ids[j]):
                per_comment[cid][metric].update(stats.get(metric, {}))
        row["checks"] = n
        row["potential_conflicts"] = sum(s["checked"] - s["consistent"] for s in stats.values())
        if n:
            compared_ids.update((ids[i], ids[j]))
        pair_rows.append(row)
    totals = {k: metric_row(summed, k) for k in METRICS}
    n = sum(v["checked"] for v in totals.values())
    good = sum(v["consistent"] for v in totals.values())
    comment_rows = []
    for cid in ids:
        stats = per_comment[cid]
        row = {"comment_id": cid, "text": docs[cid].text}
        checked, agrees = 0, 0
        for metric in METRICS:
            info = metric_row(stats, metric)
            row[metric + "_checked"] = info["checked"]
            row[metric + "_score"] = info["score"]
            checked += info["checked"]
            agrees += info["consistent"]
        row["checks"] = checked
        row["potential_conflicts"] = checked - agrees
        row["consistency_score"] = agrees / checked if checked else None
        comment_rows.append(row)
    comment_rows.sort(key=lambda r: (-r["potential_conflicts"], -r["checks"], r["comment_id"]))
    coverage = len(compared_ids) / len(ids) if ids else None
    report = {
        "input": str(args.input), "dataset": dict(dataset),
        "parameters": {"tfidf_char_ngrams": [2, 4], "similarity_threshold": args.threshold,
                       "top_k_per_view": args.top_k, "context_window_tokens": args.context_window,
                       "dictionary": str(args.dictionary) if args.dictionary and args.dictionary.is_file() else None,
                       "annotator": args.annotator, "guideline": "ABSA v1.1 (selected heuristic rules)"},
        "candidate_pairs": len(candidates), "retained_pairs": len(pair_rows),
        "pairs_with_comparable_labels": sum(r["checks"] > 0 for r in pair_rows),
        "comments_with_comparable_labels": len(compared_ids),
        "comment_coverage": coverage,
        "metrics": totals,
        "overall": {"checks": n, "consistent": good, "potential_conflicts": n - good,
                    "consistency_score": good / n if n else None},
        "guideline_flags": dict(rules), "total_audit_rows": len(problems),
        "notes": [
            "One submitted annotation per comment; multiple annotations skipped unless --annotator selects one.",
            "Candidate retrieval uses raw and generic masked text, plus exact local windows around annotations searched in every comment; it is lexical, not semantic.",
            "Local-only candidates lack whole-comment similarity in CSV; similarity never substitutes an exact-window match for cosine similarity.",
            "Near pairs compare only overlapping aligned span groups with matching local token context; same-template pairs are also considered.",
            "Entity type comparison requires identical normalized mention or a common unambiguous dictionary type; absent/misaligned extraction is a possible conflict.",
            "Opinion score considers extraction/boundary; aspect and sentiment require the same normalized evaluation core and matching context, labels present on both.",
            "Relation score uses matched endpoints in identical masked templates; only links present on at least one side are counted.",
            "Both sides empty, unknown attributes, and unaligned spans are not automatically treated as agreements. Null means no comparable observations.",
            "Overall is the micro ratio of consistent checks to comparable checks; frequent patterns/pairs can receive more weight. Per-comment scores likewise use selected neighbors only.",
            "Heuristic flags are candidates for human review, not verified errors; the numbers are neither model accuracy nor Cohen's kappa.",
            "No input labels are edited. Existing reports in output directory will be overwritten.",
        ],
    }
    output_names = ["similar_comment_pairs.csv", "comment_consistency.csv",
                    "guideline_violations.csv", "consistency_report.json"] + [
                    f"{m}_conflicts.csv" for m in METRICS]
    protected = {args.input.resolve()}
    if args.dictionary:
        protected.add(args.dictionary.resolve())
    if any((args.output_dir / name).resolve() in protected for name in output_names):
        raise ValueError("Output would overwrite an input file")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_fields = ["comment_id_a", "comment_id_b", "text_a", "text_b", "similarity", "same_masked_template", "local_context_candidate"]
    output_fields = [f"{k}_{name}" for k in METRICS for name in ("checked", "score")]
    write_csv(args.output_dir / "similar_comment_pairs.csv", pair_rows,
              base_fields + ["raw_similarity_if_selected", "masked_similarity_if_selected"] +
              output_fields + ["checks", "potential_conflicts"])
    write_csv(args.output_dir / "comment_consistency.csv", comment_rows,
              ["comment_id", "text"] + output_fields +
              ["checks", "potential_conflicts", "consistency_score"])
    for metric in METRICS:
        write_csv(args.output_dir / f"{metric}_conflicts.csv", conflicts[metric],
                  base_fields + ["reason", "label_a", "label_b"])
    write_csv(args.output_dir / "guideline_violations.csv", problems,
              ["comment_id", "text", "rule", "detail", "span", "start", "end"])
    (args.output_dir / "consistency_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("===== ANNOTATION CONSISTENCY (SCREENING) =====")
    for k, v in dataset.items():
        print(f"{k}: {v}")
    print(f"Candidate pairs: {len(candidates)}")
    print(f"Comparable pairs: {report['pairs_with_comparable_labels']}")
    print(f"Coverage: {len(compared_ids)}/{len(ids)} comments")
    for k, v in totals.items():
        value = "N/A" if v["score"] is None else f"{100 * v['score']:.2f}%"
        print(f"{k:19} {value:>8}   checked={v['checked']}  flags={v['potential_conflicts']}")
    print(f"OVERALL: {'N/A' if not n else f'{100 * good / n:.2f}%'} ({good}/{n} checks)")
    print(f"Guideline/structure audit rows: {len(problems)}")
    print("Reports:", args.output_dir)
    if not n:
        print("WARNING: no comparable labels; inspect coverage, threshold and submitted annotations.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/labeled/label_studio_export.json")
    parser.add_argument("--dictionary", type=Path, default=ROOT / "annotation/entity_dictionary.json")
    parser.add_argument("--annotator", help="Label Studio completed_by ID, if needed")
    parser.add_argument("--threshold", type=float, default=0.70,
                        help="Minimum TF-IDF cosine similarity for candidates (default .70)")
    parser.add_argument("--top-k", type=int, default=5, help="Neighbors per comment per text view (default 5)")
    parser.add_argument("--context-window", type=int, default=2,
                        help="Matching context tokens on each side for near pairs (default 2)")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/evaluation/annotation_consistency")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or args.top_k < 1 or args.context_window < 1:
        parser.error("Require 0 < threshold <= 1, top-k >= 1, context-window >= 1")
    try:
        run(args)
    except ImportError:
        parser.exit(2, "ERROR: install scikit-learn: python -m pip install scikit-learn\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
