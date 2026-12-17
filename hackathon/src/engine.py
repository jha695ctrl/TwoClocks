from __future__ import annotations

from collections import OrderedDict, deque
from time import perf_counter
from typing import Callable

from .adaptive_scheduler import AdaptiveScheduler, SchedulerConfig
from .inference import forward_chunk, greedy_token
from .request_state import RequestState


class TwoClocksEngine:
    """Single-GPU, correctness-first streaming engine for Drafts on Two Clocks.

    Each step:
      1. ingests only requests delivered by the driver;
      2. admits FIFO requests up to context.max_active (at most eight);
      3. advances every currently decoding request once, one request per forward;
      4. advances the oldest unfinished prefill by one bounded chunk;
      5. admits newly available queue entries.

    Chunking changes only where the prompt is split. It does not change token
    order, attention context, target weights, precision, or greedy argmax.
    EOS is treated as an ordinary committed token until output_tokens are emitted.
    """

    def __init__(self, context, variant: str):
        if variant not in {"baseline", "optimized", "ablation"}:
            raise ValueError(f"unknown variant: {variant}")
        self.context = context
        self.target = context.target
        self.device = context.device
        self.eos_id = int(context.eos_id)
        self.max_active = min(8, int(getattr(context, "max_active", 8)))
        if self.max_active < 1:
            raise ValueError("context.max_active must be at least one")
        self.variant = variant
        self.scheduler = AdaptiveScheduler(
            SchedulerConfig(), use_gap_feedback=(variant == "optimized")
        )
        self.active: OrderedDict[str, RequestState] = OrderedDict()
        self.waiting = deque()
        self.completed: set[str] = set()
        # Store gaps measured between commits of the same request. The maximum
        # recent gap is used because tail stalls, not the average, are the risk.
        self.recent_gaps_ms = deque(maxlen=16)
        self.policy_trace: list[dict] = []  # Debug evidence; not part of judge token output.
        self._clock_origin = perf_counter()

    def _now_ms(self) -> float:
        return (perf_counter() - self._clock_origin) * 1000.0

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.popleft()
            self.active[req.request_id] = req

    def _ingest(self, arrivals) -> None:
        for item in arrivals:
            rid = str(item["request_id"])
            if (rid in self.active or rid in self.completed or
                    any(queued.request_id == rid for queued in self.waiting)):
                raise ValueError(f"duplicate request_id: {rid}")
            ids = [int(token_id) for token_id in item["prompt_ids"]]
            output_budget = int(item["output_tokens"])
            if not ids or len(ids) > 768 or not 1 <= output_budget <= 64:
                raise ValueError(f"invalid request bounds for {rid}")
            self.waiting.append(RequestState(
                request_id=rid,
                arrival_ms=float(item["arrival_ms"]),
                prompt_ids=ids,
                output_tokens=output_budget,
            ))

    def step(self, arrivals, emit: Callable[[str, int], None]) -> None:
        self._ingest(arrivals)
        self._admit()
        if not self.active:
            return

        # Decode-first iteration. Each active stream gets at most one token
        # commit in this step, and each forward contains one request as required
        # by the published reference execution pattern.
        decode_batch = [req for req in self.active.values() if req.is_decoding]
        for req in decode_batch:
            if req.request_id not in self.active:
                continue
            req.cache, logits = forward_chunk(
                self.target, [int(req.emitted[-1])], self.device, req.cache
            )
            self._commit(req, greedy_token(logits), emit, self._now_ms())

        # Make bounded progress on one prefill after protecting active decoders.
        active_now = list(self.active.values())
        req = self.scheduler.oldest_prefill(active_now)
        if req is not None:
            recent_worst_gap = max(self.recent_gaps_ms) if self.recent_gaps_ms else None
            active_decoders = sum(item.is_decoding for item in active_now)
            if self.variant == "baseline":
                chunk_size = 128  # Exact reference policy specified by the kit.
            else:
                chunk_size = self.scheduler.choose_chunk(
                    active_now, len(self.waiting), recent_worst_gap
                )
            amount = min(chunk_size, len(req.prompt_ids) - req.prefill_pos)
            self.policy_trace.append({
                "elapsed_ms": round(self._now_ms(), 3),
                "variant": self.variant,
                "prefill_request_id": req.request_id,
                "active_decoders": active_decoders,
                "pending_requests": len(self.waiting),
                "recent_worst_gap_ms": (None if recent_worst_gap is None else round(recent_worst_gap, 3)),
                "selected_chunk_tokens": chunk_size,
                "actual_chunk_tokens": amount,
            })
            start = req.prefill_pos
            end = start + amount
            req.cache, logits = forward_chunk(
                self.target, req.prompt_ids[start:end], self.device, req.cache
            )
            req.prefill_pos = end
            if not req.is_prefilling:
                self._commit(req, greedy_token(logits), emit, self._now_ms())

        self._admit()

    def _commit(self, req: RequestState, token: int,
                emit: Callable[[str, int], None], now_ms: float) -> None:
        token = int(token)
        # Emit synchronously as soon as the target token is host-ready.
        emit(req.request_id, token)
        if req.first_commit_ms is None:
            req.first_commit_ms = now_ms
        if req.last_commit_ms is not None:
            self.recent_gaps_ms.append(max(0.0, now_ms - req.last_commit_ms))
        req.last_commit_ms = now_ms
        req.emitted.append(token)

        # The benchmark requires exactly output_tokens commits, even after EOS.
        if len(req.emitted) >= req.output_tokens:
            req.finished = True
            self.completed.add(req.request_id)
            del self.active[req.request_id]


def make_engine(context, variant: str):
    """Judge adapter factory for the two required variants."""
    if variant not in {"optimized", "ablation"}:
        raise ValueError("judge variants must be 'optimized' or 'ablation'")
    return TwoClocksEngine(context, variant)


def make_reference_engine(context):
    """Practice-only target baseline matching the participant-kit definition."""
    return TwoClocksEngine(context, "baseline")
