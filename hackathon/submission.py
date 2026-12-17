from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict
from .src.batched_engine import make_batched_engine as _make_engine

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: "Qwen2ForCausalLM"
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    return _make_engine(context, variant)
