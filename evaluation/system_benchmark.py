"""Sequential, synchronized model-only latency benchmark on the same V5 comments."""
import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def percentile(values, percent):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(rows):
    latencies = [r["latency_ms"] for r in rows]
    count = len(rows)
    if not count or any(v <= 0 for v in latencies):
        raise ValueError("No valid latency measurements")
    entity = sum(r["entity_fallback"] for r in rows)
    opinion = sum(r["opinion_fallback"] for r in rows)
    either = sum(r["entity_fallback"] or r["opinion_fallback"] for r in rows)
    return {"comments": count, "mean_ms": statistics.mean(latencies),
            "median_ms": statistics.median(latencies),
            "p95_ms": percentile(latencies, 95), "p99_ms": percentile(latencies, 99),
            "total_inference_seconds": sum(latencies) / 1000,
            "throughput_comments_per_second": count * 1000 / sum(latencies),
            "entity_fallback_count": entity, "opinion_fallback_count": opinion,
            "total_fallback_calls": entity + opinion, "any_fallback_comments": either,
            "entity_fallback_rate": entity / count, "opinion_fallback_rate": opinion / count}


def fallback_flags(result, mode):
    if mode == "phobert":
        return False, False
    trace = result["model_trace"]
    flags = tuple(trace[task]["fallback_used"] for task in ("entity", "opinion"))
    if any(type(value) is not bool for value in flags):
        raise ValueError("Missing or invalid CRF fallback trace")
    return flags


def load_comments(path, limit):
    rows, seen = [], set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cid, text = str(r["comment_id"]), r["text"]
        if not isinstance(text, str) or not text.strip() or cid in seen:
            raise ValueError(f"Invalid or duplicate input comment: {cid}")
        seen.add(cid)
        # Preserve raw text exactly, including whitespace and character offsets.
        rows.append({"comment_id": cid, "text": text})
    if not rows:
        raise ValueError("No benchmark input")
    return rows[:limit] if limit else rows


def worker(args):
    import torch
    from evaluation.evaluate_quadruple import load_pipeline

    snapshot = args.worker_input
    raw = snapshot.read_bytes()
    comments = json.loads(raw)
    out = snapshot.parent / args.mode
    out.mkdir(exist_ok=False)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    sync()
    start = time.perf_counter()
    pipeline, config = load_pipeline(args.mode)
    sync()
    load_seconds = time.perf_counter() - start
    warmup = min(args.warmup, len(comments))
    rows = []
    try:
        with torch.inference_mode():
            for sample in comments[:warmup]:
                pipeline.predict(sample["text"])
                sync()
            # Identical ordered inputs; no printing or disk writes in measured interval.
            for sample in comments:
                sync()
                start = time.perf_counter()
                result = pipeline.predict(sample["text"])
                sync()
                latency = (time.perf_counter() - start) * 1000
                entity, opinion = fallback_flags(result, args.mode)
                rows.append({"comment_id": sample["comment_id"], "latency_ms": latency,
                             "entity_fallback": entity, "opinion_fallback": opinion})
    except Exception as exc:
        write_json(out / "failure.json", {"error": repr(exc), "completed": len(rows)})
        raise  # No misleading comparisons of different successful subsets.
    metrics = {"mode": args.mode, "input_sha256": hashlib.sha256(raw).hexdigest(),
               "warmup_comments": warmup, "model_loading_seconds": load_seconds,
               "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
               "torch_version": str(torch.__version__), "platform": platform.platform(),
               "torch_threads": torch.get_num_threads(), "config": config, **summarize(rows)}
    write_json(out / "metrics.json", metrics)
    with (out / "latencies.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{args.mode}: mean={metrics['mean_ms']:.2f}ms, P95={metrics['p95_ms']:.2f}ms, "
          f"throughput={metrics['throughput_comments_per_second']:.2f} comments/s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("phobert", "hybrid", "both"), default="both")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/repaired_v4")
    p.add_argument("--output-root", type=Path, default=ROOT / "data/analysis/system_benchmark_v5")
    p.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    p.add_argument("--samples", type=int, default=0, help="0 means all comments")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--worker-input", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.samples < 0 or args.warmup < 0:
        p.error("--samples and --warmup must be nonnegative")
    if args.worker_input:
        if args.mode == "both":
            p.error("Worker requires one mode")
        return worker(args)
    if Path(args.run_id).name != args.run_id or args.run_id in ("", ".", ".."):
        p.error("Invalid run ID")
    source = args.data_root / f"{args.split}.jsonl"
    comments = load_comments(source, args.samples)
    out = args.output_root.resolve() / args.split / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "benchmark_inputs.json"
    write_json(snapshot, comments)
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    write_json(out / "input_manifest.json", {
        "split": args.split, "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input_sha256": digest, "comments": len(comments),
        "warmup_comments": min(args.warmup, len(comments)),
        "protocol": "sequential batch=1, model-only, synchronized CUDA, load/warmup excluded",
    })
    modes = ("phobert", "hybrid") if args.mode == "both" else (args.mode,)
    reports = []
    for mode in modes:
        # Fresh process per mode: no shared GPU allocations or cached app singleton.
        subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                        "--mode", mode, "--warmup", str(args.warmup),
                        "--worker-input", str(snapshot)], cwd=ROOT, check=True)
        report = json.loads((out / mode / "metrics.json").read_text(encoding="utf-8"))
        if (report["input_sha256"] != digest or report["comments"] != len(comments)
                or report["warmup_comments"] != min(args.warmup, len(comments))):
            raise RuntimeError("Benchmark inputs/warm-up differ")
        if reports and any(report[k] != reports[0][k] for k in
                           ("device", "torch_version", "torch_threads", "platform")):
            raise RuntimeError("Benchmark environments differ")
        reports.append(report)
    write_json(out / "comparison.json", reports)
    fields = ["mode", "comments", "warmup_comments", "device", "model_loading_seconds",
              "mean_ms", "median_ms", "p95_ms", "p99_ms", "total_inference_seconds",
              "throughput_comments_per_second", "entity_fallback_count", "opinion_fallback_count",
              "total_fallback_calls", "any_fallback_comments", "entity_fallback_rate",
              "opinion_fallback_rate"]
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)
    print("Saved:", out)


if __name__ == "__main__":
    main()
