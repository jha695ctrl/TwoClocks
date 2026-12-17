# TwoClocks: Adaptive Chunked Prefill for Single-GPU LLM Inference

```
Project: Drafts on Two Clocks
Target model: Qwen2.5-1.5B (FP16)
Target hardware: NVIDIA Tesla T4
Challenge: Single-GPU LLM inference optimization
```

## Overview

TwoClocks is an adaptive scheduling approach for improving LLM inference performance on a single GPU. The project focuses on balancing two important parts of inference:

- **Prefill:** Processing the input prompt before generation begins.
- **Decode:** Generating output tokens while maintaining responsive token delivery.

A fixed prefill chunk size can create unnecessary delays when several requests compete for GPU time. TwoClocks addresses this problem by adapting the prefill chunk size according to the current request queue, decoder state, and recent inter-token-gap measurements.

The project was developed for the Drafts on Two Clocks inference hackathon. It uses a target-only Qwen2.5-1.5B model and compares a fixed-chunk baseline, an adaptive ablation, and the full adaptive policy.

## 1. Implementation

The implementation includes three policies:

| **Policy** | **Description** |
|---|---|
| **Baseline** | Fixed 128-token prefill chunks. |
| **Ablation** | Adaptive chunk selection using queue and decoder state, without recent inter-token-gap feedback. |
| **Optimized** | Adaptive chunk selection using queue state, decoder state, and recent inter-token-gap feedback. |

The main implementation features are:

- FIFO request admission, with a maximum of eight active requests.
- Requests beyond the active limit remain queued.
- One decode forward for each active decoding request per scheduling step.
- One bounded prefill chunk for the oldest unfinished prompt.
- Adaptive prefill chunk selection using 64, 128, and 256-token chunks.
- Greedy token selection using argmax, with the lowest token ID used to break ties.
- EOS is treated as an ordinary committed token until the requested output-token budget is reached.
- Separate optimized and ablation variants for evaluating the contribution of recent inter-token-gap feedback.

The implementation does not use request IDs, workload labels, or future arrivals to make scheduling decisions.

## 2. Experimental Environment

The public experiments were conducted using the following environment:

| **Component** | **Configuration** |
|---|---|
| GPU | NVIDIA Tesla T4 |
| GPU memory | 15,360 MiB |
| Model | Qwen/Qwen2.5-1.5B |
| Model precision | FP16 |
| PyTorch | 2.12.0+cu126 |
| CUDA | 12.6 |
| Transformers | 5.15.1 |
| Attention implementation | SDPA |
| Model revision | `8faed761d45a263340a0528343f099c05c9a4323` |

The experiments use two public workload families:

- **Burst:** Evaluates responsiveness when requests arrive in a burst.
- **Streaming Pressure:** Evaluates token-delivery responsiveness under sustained request pressure.

Three trials were conducted for each policy on each workload.

The recorded environment is available in `results/official_environment.json`.

## 3. Public Benchmark Results

The following results are from the public NVIDIA T4 practice experiments. Values are medians across three trials, calculated using the supplied project analyzer.

### Burst workload

| **Metric** | **Baseline** | **Optimized** |
|---|---:|---:|
| p95 TTFT | 16,629.07 ms | 4,245.22 ms |
| Makespan | 22,959.91 ms | 6,749.58 ms |

The optimized policy reduced p95 time to first token by 74.47% and makespan by 70.60% compared with the baseline.

### Streaming Pressure workload

| **Metric** | **Baseline** | **Optimized** |
|---|---:|---:|
| p95 worst inter-token gap | 396.33 ms | 177.44 ms |
| p95 TTFT | 12,366.91 ms | 6,428.10 ms |
| Makespan | 14,000.44 ms | 7,576.78 ms |

The optimized policy reduced p95 worst inter-token gap by 55.23%, p95 TTFT by 48.02%, and makespan by 45.88%.

### Ablation comparison

The ablation results help evaluate the contribution of recent inter-token-gap feedback.

| **Workload and metric** | **Optimized** | **Ablation** |
|---|---:|---:|
| Burst p95 TTFT | 4,245.22 ms | 4,300.82 ms |
| Burst makespan | 6,749.58 ms | 6,525.42 ms |
| Pressure p95 worst inter-token gap | 177.44 ms | 190.72 ms |
| Pressure p95 TTFT | 6,428.10 ms | 6,762.16 ms |
| Pressure makespan | 7,576.78 ms | 7,923.13 ms |

The ablation achieved a slightly lower Burst makespan, while the optimized policy performed better on the other listed comparisons. This indicates that the contribution of recent inter-token-gap feedback differs across metrics and workloads.

### Correctness and memory

The public practice comparisons reported an exact-request fraction of 1.000 relative to the baseline across the tested trials. This is a baseline-relative comparison and should not be interpreted as independent hidden-oracle validation.

Peak allocated GPU memory for the optimized policy was approximately 4.10% higher than baseline on Burst and 4.24% higher on Streaming Pressure.

These results describe the published practice workloads only. They do not guarantee performance on the private evaluation traces.

### Result artifacts

The repository preserves the following public experiment artifacts:

- `results/practice_official_t4.json` — canonical preserved public T4 practice results.
- `results/practice.json` — original raw practice results; verified to be identical to the canonical file.
- `results/policy_trace_official_t4.json` — validated scheduling-policy trace.
- `results/official_environment.json` — recorded experiment environment.

The canonical practice result was generated from the same raw trials as `practice.json`. The trace backup is retained separately for recovery.

## 4. Repository Structure

```text
TwoClocks/
├── README.md
├── README.md
├── submission.py
├── requirements.txt
├── report.pdf
├── results/
│   ├── practice.json
│   ├── practice_official_t4.json
│   ├── policy_trace_official_t4.json
│   └── official_environment.json
├── hackathon/
│   ├── src/
│   ├── official-kit/
│   ├── practice_runner.py
│   ├── analyze_results.py
│   └── tests/
└── pytest.ini
```

The repository also contains supporting source files and tests used during development.

### Important files

- `submission.py` — Root-level adapter imported by the evaluation harness.
- `hackathon/src/` — Main inference and scheduling implementation.
- `hackathon/practice_runner.py` — Runs the public practice workloads.
- `hackathon/analyze_results.py` — Summarizes benchmark results.
- `results/practice_official_t4.json` — Canonical preserved public T4 benchmark output.
- `results/policy_trace_official_t4.json` — Scheduling-policy trace from the public experiment.
- `results/official_environment.json` — Recorded benchmark environment.
- `report.pdf` — Project report containing the hypothesis, design, measurements, analysis, and contributions.

## 5. Installation and Reproduction

The experiments were conducted in Google Colab using an NVIDIA T4 GPU.

First, install the benchmark dependencies:

```bash
python -m pip install -r hackathon/official-kit/benchmark/requirements-t4.txt
```

Prepare the public workload inputs:

```bash
python hackathon/official-kit/benchmark/prepare_inputs.py \
  --out hackathon/official-kit/public-inputs.json
```

On a Colab NVIDIA T4, install and verify the pinned environment:

```bash
python hackathon/official-kit/benchmark/setup_t4.py
```

Run the unit tests:

```bash
python -m pytest -q
```

To reproduce the public practice experiments without overwriting the preserved results, use separate output filenames:

```bash
python -m hackathon.practice_runner \
  --inputs hackathon/official-kit/public-inputs.json \
  --out results/practice_reproduced.json \
  --trials 3 \
  --trace-out results/policy_trace_reproduced.json
```

Analyze the newly generated results:

```bash
python -m hackathon.analyze_results \
  --inputs hackathon/official-kit/public-inputs.json \
  --results results/practice_reproduced.json
```

The practice runner produces raw results for the baseline, optimized, and ablation policies across both public workload families.

**Important:** Reproduction runs new experiments. Their measurements may differ from the preserved public T4 results because of runtime and hardware variation. The preserved `practice_official_t4.json` and `policy_trace_official_t4.json` should not be overwritten when reproducing experiments.

## 6. Evaluation Adapter

The evaluation harness imports the root-level `submission.py` file.

The adapter exports:

```python
from submission import make_engine

engine = make_engine(context, "optimized")
engine.step(arrivals, emit)
```

Both `"optimized"` and `"ablation"` variants are supported.

The adapter delegates to the implementation under `hackathon/`. It uses the model and device supplied through the evaluation context rather than loading a separate model.

The fixed 128-token baseline is used for public practice comparison and is not a third optimized submission variant.

## 7. Limitations and Evaluation Scope

The current results are based on the two published practice workloads and the NVIDIA T4 environment described above.

A few limitations should be considered:

- Public workload results do not establish performance on unseen private traces.
- Baseline-relative token agreement is not a substitute for independent oracle validation.
- Adaptive scheduling can increase peak memory usage slightly.
- The ablation results show that the effect of recent inter-token-gap feedback can differ between workloads.
- Further evaluation is needed to determine how well the scheduling policy generalizes to different arrival patterns and prompt lengths.

The official evaluation may use different traces and an independent correctness oracle. Therefore, public benchmark improvements should be treated as experimental evidence, not a guarantee of winning performance.

## 8. Contributions and Acknowledgements

The project implementation, experiment execution, result collection, and technical analysis were carried out as part of this hackathon work.

AI tools were used as development assistance for code review, debugging, documentation, and report editing. The implementation and experimental results should be evaluated against the source code and raw benchmark data included in this repository.

## Conclusion

TwoClocks explores how adaptive prefill chunking can improve responsiveness in single-GPU LLM inference. The public T4 experiments show improvements in time to first token, inter-token-gap responsiveness, and overall makespan compared with a fixed 128-token prefill baseline.

The main contribution is the adaptive scheduling policy and its experimental comparison against a fixed-chunk baseline and an ablation without recent inter-token-gap feedback.

The implementation, raw practice results, and project report are included in this repository to support inspection and reproduction.
