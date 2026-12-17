from __future__ import annotations

from dataclasses import dataclass
from .request_state import RequestState


@dataclass(frozen=True)
class SchedulerConfig:
    """Tunable policy thresholds. Values are starting hypotheses, not T4 results."""

    min_chunk: int = 32
    moderate_chunk: int = 64
    normal_chunk: int = 128
    max_chunk: int = 256
    decode_gap_warn_ms: float = 300.0
    decode_gap_critical_ms: float = 360.0
    crowded_queue: int = 3


class AdaptiveScheduler:
    """Choose prefill work using only currently observable serving state.

    The policy never inspects request IDs, benchmark labels, future arrivals, or
    prompt contents. The optimized variant adds feedback from recent per-request
    inter-token gaps. The ablation keeps queue/decoder-state adaptation but
    disables the latency-feedback term.
    """

    def __init__(self, config: SchedulerConfig | None = None, *, use_gap_feedback: bool = True):
        self.config = config or SchedulerConfig()
        self.use_gap_feedback = use_gap_feedback

    def choose_chunk(
        self,
        active: list[RequestState],
        pending_requests: int,
        recent_worst_gap_ms: float | None,
    ) -> int:
        c = self.config
        decoders = sum(req.is_decoding for req in active)

        # Decoder-pressure base policy from Experiment 4.
        if decoders >= 6:
            base = c.moderate_chunk
        elif decoders >= 2:
            base = c.normal_chunk
        else:
            base = c.max_chunk

        # A crowded waiting queue caps prefill work at the normal chunk size.
        if pending_requests >= c.crowded_queue:
            base = min(base, c.normal_chunk)

        # Ablation removes only the feedback loop, leaving the base policy intact.
        if not self.use_gap_feedback or recent_worst_gap_ms is None:
            return base
        if recent_worst_gap_ms >= c.decode_gap_critical_ms:
            return c.min_chunk
        if recent_worst_gap_ms >= c.decode_gap_warn_ms:
            return c.moderate_chunk
        return base

    @staticmethod
    def oldest_prefill(active: list[RequestState]) -> RequestState | None:
        prefills = [req for req in active if req.is_prefilling]
        if not prefills:
            return None
        # Python's min is stable, so equal arrival/position preserves admission order.
        return min(prefills, key=lambda req: (req.arrival_ms, req.prefill_pos))
