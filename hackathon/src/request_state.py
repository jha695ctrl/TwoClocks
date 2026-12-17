from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int
    cache: Any = None
    prefill_pos: int = 0
    next_token: int | None = None
    emitted: list[int] = field(default_factory=list)
    first_commit_ms: float | None = None
    last_commit_ms: float | None = None
    finished: bool = False

    @property
    def is_prefilling(self) -> bool:
        return self.prefill_pos < len(self.prompt_ids)

    @property
    def is_decoding(self) -> bool:
        return not self.is_prefilling and bool(self.emitted) and not self.finished

    @property
    def remaining(self) -> int:
        return self.output_tokens - len(self.emitted)
