from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hackathon.submission import make_engine
from hackathon.src.engine import make_reference_engine

TARGET = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


class Context:
    def __init__(self, model):
        self.target = model
        self.device = "cuda"
        self.eos_id = int(model.config.eos_token_id)
        self.max_active = 8


def _factory(context, variant):
    if variant == "baseline":
        return make_reference_engine(context)
    return make_engine(context, variant)


def _run_once(context, requests, variant, pressure=False, return_trace=False):
    engine = _factory(context, variant)
    steady = [dict(r) for r in requests if r.get("steady", False)] if pressure else []
    delayed = [dict(r) for r in requests if not r.get("steady", False)] if pressure else []
    pending = (sorted(steady, key=lambda r: r["arrival_ms"]) if pressure else
               sorted((dict(r) for r in requests), key=lambda r: r["arrival_ms"]))

    start = time.perf_counter()
    tokens, commits = {}, {}
    trigger_ms = None
    delayed_released = False
    scheduled_times = {r["request_id"]: float(r["arrival_ms"]) for r in requests}
    steady_ids = {r["request_id"] for r in steady}

    while True:
        elapsed = (time.perf_counter() - start) * 1000.0
        if pressure and trigger_ms is not None and not delayed_released:
            for request in delayed:
                request["arrival_ms"] = trigger_ms + float(request["arrival_ms"])
                scheduled_times[request["request_id"]] = float(request["arrival_ms"])
                pending.append(request)
            pending.sort(key=lambda r: r["arrival_ms"])
            delayed_released = True

        due = []
        while pending and float(pending[0]["arrival_ms"]) <= elapsed:
            due.append(pending.pop(0))
        arrivals = [{key: row[key] for key in
                     ("request_id", "arrival_ms", "prompt_ids", "output_tokens")}
                    for row in due]

        def emit(request_id, token_id):
            nonlocal trigger_ms
            rid = str(request_id)
            token = int(token_id)
            tokens.setdefault(rid, []).append(token)
            commit_ms = (time.perf_counter() - start) * 1000.0
            commits.setdefault(rid, []).append(commit_ms)
            if pressure and trigger_ms is None and rid in steady_ids and len(tokens[rid]) == 4:
                trigger_ms = commit_ms

        if arrivals or engine.active or engine.waiting:
            engine.step(arrivals, emit)
            continue
        if pending:
            wait_ms = max(0.0, float(pending[0]["arrival_ms"]) -
                          (time.perf_counter() - start) * 1000.0)
            if wait_ms > 0:
                time.sleep(wait_ms / 1000.0)
            continue
        break

    records = {
        row["request_id"]: {
            "token_ids": tokens.get(row["request_id"], []),
            "scheduled_arrival_ms": scheduled_times[row["request_id"]],
            "commit_ms": commits.get(row["request_id"], []),
        }
        for row in requests
    }
    return (records, list(engine.policy_trace)) if return_trace else records


def _warmup(context, variant):
    warm = [
        {"request_id": "warm-a", "arrival_ms": 0.0,
         "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "warm-b", "arrival_ms": 0.0,
         "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    _run_once(context, warm, variant, pressure=False)


def main():
    parser = argparse.ArgumentParser(description="Run the public T4 practice suite.")
    parser.add_argument("--inputs", default="hackathon/official-kit/public-inputs.json")
    parser.add_argument("--out", default="results/practice.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--trace-out", default="results/policy_trace.json")
    args = parser.parse_args()
    if args.trials != 3:
        raise ValueError("The participant-kit report format requires exactly three trials.")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0).split()[-1] != "T4":
        raise RuntimeError("Official practice measurements require one NVIDIA T4.")

    data = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, revision=REVISION, torch_dtype=torch.float16,
        attn_implementation="sdpa"
    ).to("cuda").eval()
    context = Context(model)

    result = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": REVISION,
        },
        "workloads": {},
    }
    variants = ("baseline", "optimized", "ablation")
    trace_data = {"environment": result["environment"], "workloads": {}}

    trace_output = Path(args.trace_out)
    output = Path(args.out)
    trace_output.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(path, payload):
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8"
        )
        temporary_path.replace(path)

    for workload in ("burst", "pressure"):
        result["workloads"][workload] = {}
        trace_data["workloads"][workload] = {}

        for variant in variants:
            trials = []
            trace_trials = []

            result["workloads"][workload][variant] = {"trials": trials}
            trace_data["workloads"][workload][variant] = {"trials": trace_trials}

            for trial_number in range(3):
                print(f"Running {workload} / {variant} / trial {trial_number + 1}/3")

                _warmup(context, variant)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                trial, policy_trace = _run_once(
                    context, data[workload], variant,
                    pressure=(workload == "pressure"),
                    return_trace=True
                )

                trace_trials.append(policy_trace)

                torch.cuda.synchronize()
                peak_mib = torch.cuda.max_memory_allocated() / (2 ** 20)
                trials.append({"peak_allocated_mib": peak_mib, **trial})

                # Persist both files after every completed trial.
                save_checkpoint(output, result)
                save_checkpoint(trace_output, trace_data)

                print(f"Checkpoint saved: {len(trials)}/3 trials for {workload}/{variant}")

    print(f"Wrote raw practice results to {output}")
    print(f"Wrote policy-decision trace to {trace_output}")


if __name__ == "__main__":
    main()
