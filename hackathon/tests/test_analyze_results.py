from hackathon.analyze_results import exact_fraction, nearest_rank, summarize_trial


def test_nearest_rank_uses_one_based_ceiling():
    assert nearest_rank([1, 2, 3, 4], 0.95) == 4


def test_exact_fraction_compares_full_sequences_and_counts():
    rows = [{"request_id": "a"}, {"request_id": "b"}]
    reference = {"a": {"token_ids": [1, 2]}, "b": {"token_ids": [3]}}
    candidate = {"a": {"token_ids": [1, 2]}, "b": {"token_ids": [3, 3]}}
    assert exact_fraction(reference, candidate, rows) == 0.5


def test_pressure_metric_is_p95_of_per_stream_worst_gaps():
    rows = [
        {"request_id": f"s{i}", "steady": True} for i in range(4)
    ]
    trial = {
        "s0": {"scheduled_arrival_ms": 0, "commit_ms": [1, 2, 3]},
        "s1": {"scheduled_arrival_ms": 0, "commit_ms": [1, 3, 5]},
        "s2": {"scheduled_arrival_ms": 0, "commit_ms": [1, 4, 7]},
        "s3": {"scheduled_arrival_ms": 0, "commit_ms": [1, 5, 9]},
    }
    summary = summarize_trial(trial, "pressure", rows)
    assert summary["p95_worst_inter_token_gap_ms"] == 4
