from __future__ import annotations
import math
from typing import Iterable

def nearest_rank(values: Iterable[float], q: float = 0.95) -> float:
    xs = sorted(float(x) for x in values)
    if not xs:
        raise ValueError("nearest_rank requires at least one value")
    return xs[max(0, math.ceil(q * len(xs)) - 1)]

def request_metrics(records: list[dict]) -> dict:
    ttft = [r["first_commit_ms"] - r["arrival_ms"] for r in records
            if r.get("first_commit_ms") is not None]
    commits = [r for r in records if r.get("commit_times_ms")]
    gaps = [max(b-a for a, b in zip(r["commit_times_ms"], r["commit_times_ms"][1:]))
            for r in commits if len(r["commit_times_ms"]) > 1]
    return {
        "request_count": len(records),
        "p95_ttft_ms": nearest_rank(ttft) if ttft else None,
        "p95_max_inter_token_gap_ms": nearest_rank(gaps) if gaps else None,
        "makespan_ms": max((max(r.get("commit_times_ms", [r["arrival_ms"]]))
                            for r in records), default=0.0)
                           - min((r["arrival_ms"] for r in records), default=0.0),
    }
