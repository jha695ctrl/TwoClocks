from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def nearest_rank(values, q=0.95):
    values = sorted(float(value) for value in values)
    if not values:
        return None
    return values[max(0, math.ceil(q * len(values)) - 1)]


def summarize_trial(trial, workload, request_rows):
    ttft = []
    all_commit_times = []
    arrivals = []
    for request in request_rows:
        rid = request["request_id"]
        record = trial[rid]
        commits = [float(x) for x in record.get("commit_ms", [])]
        arrival = float(record["scheduled_arrival_ms"])
        arrivals.append(arrival)
        all_commit_times.extend(commits)
        if commits:
            ttft.append(commits[0] - arrival)

    summary = {
        "p95_ttft_ms": nearest_rank(ttft),
        "makespan_ms": (max(all_commit_times) - min(arrivals)) if all_commit_times else None,
    }

    if workload == "pressure":
        steady_rows = [row for row in request_rows if row.get("steady", False)]
        worst_gaps = []
        for request in steady_rows:
            commits = [float(x) for x in trial[request["request_id"]].get("commit_ms", [])]
            gaps = [b - a for a, b in zip(commits, commits[1:])]
            if gaps:
                worst_gaps.append(max(gaps))
        summary["p95_worst_inter_token_gap_ms"] = nearest_rank(worst_gaps)
    return summary


def exact_fraction(reference, candidate, request_rows):
    if not request_rows:
        return None
    exact = 0
    for row in request_rows:
        rid = row["request_id"]
        expected = reference.get(rid, {}).get("token_ids", [])
        actual = candidate.get(rid, {}).get("token_ids", [])
        if expected == actual:
            exact += 1
    return exact / len(request_rows)


def analyze(inputs_path: Path, results_path: Path):
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    output = {"environment": results.get("environment", {}), "workloads": {}}

    for workload in ("burst", "pressure"):
        rows = inputs[workload]
        variants = results["workloads"][workload]
        baseline_trials = variants["baseline"]["trials"]
        baseline_summaries = [summarize_trial(t, workload, rows) for t in baseline_trials]
        baseline_tokens = baseline_trials
        output["workloads"][workload] = {}

        for variant in ("baseline", "optimized", "ablation"):
            trials = variants[variant]["trials"]
            summaries = [summarize_trial(t, workload, rows) for t in trials]
            fractions = [exact_fraction(ref, trial, rows)
                         for ref, trial in zip(baseline_tokens, trials)]
            peak = [float(t["peak_allocated_mib"]) for t in trials]
            fields = set().union(*(summary.keys() for summary in summaries))
            median_metrics = {}
            for field in fields:
                vals = [s[field] for s in summaries if s.get(field) is not None]
                median_metrics[field] = sorted(vals)[len(vals) // 2] if vals else None
            output["workloads"][workload][variant] = {
                "baseline_relative_exact_request_fraction": min(fractions) if fractions else None,
                "median_peak_allocated_mib": sorted(peak)[len(peak) // 2] if peak else None,
                "median_metrics": median_metrics,
                "trial_metrics": summaries,
            }

    return output


def main():
    parser = argparse.ArgumentParser(description="Summarize public T4 practice results.")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = analyze(args.inputs, args.results)
    rendered = json.dumps(summary, indent=2)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print("\nNOTE: exactness here is relative to the fixed-128 practice baseline, not the judge's independent oracle.")


if __name__ == "__main__":
    main()
