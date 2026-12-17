
from __future__ import annotations

from collections import OrderedDict, deque
from time import perf_counter
from typing import Callable
import inspect

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .adaptive_scheduler import AdaptiveScheduler, SchedulerConfig
from .inference import forward_chunk, greedy_token
from .request_state import RequestState


class BatchedDecodeEngine:
    """Experimental decode-batched engine. Prefill remains separate."""

    def __init__(self, context, variant: str):
        if variant not in {"optimized", "ablation"}:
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
        self.recent_gaps_ms = deque(maxlen=16)
        self.policy_trace: list[dict] = []
        self.profile_decode = False
        self.decode_profile = []
        self._clock_origin = perf_counter()

    def _now_ms(self):
        return (perf_counter() - self._clock_origin) * 1000.0

    def _admit(self):
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.popleft()
            self.active[req.request_id] = req

    def _ingest(self, arrivals):
        for item in arrivals:
            rid = str(item["request_id"])
            if (rid in self.active or rid in self.completed or
                    any(q.request_id == rid for q in self.waiting)):
                raise ValueError(f"duplicate request_id: {rid}")

            ids = [int(x) for x in item["prompt_ids"]]
            budget = int(item["output_tokens"])
            if not ids or len(ids) > 768 or not 1 <= budget <= 64:
                raise ValueError(f"invalid request bounds for {rid}")

            self.waiting.append(RequestState(
                request_id=rid,
                arrival_ms=float(item["arrival_ms"]),
                prompt_ids=ids,
                output_tokens=budget,
            ))

    @torch.inference_mode()
    def _batched_decode(self, requests):
        """Decode one token per request, preserving each logical KV length."""

        # Avoid numerical instability from mixing very different KV lengths.
        lengths = [int(req.cache.get_seq_length()) for req in requests]

        if len(requests) > 1 and max(lengths) > 2 * min(lengths):
            cutoff = max(lengths) / 2

            short_group = [
                req for req, length in zip(requests, lengths)
                if length < cutoff
            ]
            long_group = [
                req for req, length in zip(requests, lengths)
                if length >= cutoff
            ]

            short_tokens = (
                self._batched_decode(short_group) if short_group else []
            )
            long_tokens = (
                self._batched_decode(long_group) if long_group else []
            )

            token_by_id = {}
            for req, token in zip(short_group, short_tokens):
                token_by_id[req.request_id] = token
            for req, token in zip(long_group, long_tokens):
                token_by_id[req.request_id] = token

            return [token_by_id[req.request_id] for req in requests]

        if self.profile_decode:
            torch.cuda.synchronize()
            profile_total_start = perf_counter()

        caches = [req.cache for req in requests]
        lengths = [int(cache.get_seq_length()) for cache in caches]
        max_len = max(lengths)
        batch_size = len(requests)

        batched_cache = DynamicCache(config=self.target.config)

        for layer_idx in range(len(caches[0].layers)):
            first_layer = caches[0].layers[layer_idx]

            key_batch = first_layer.keys.new_zeros(
                (batch_size, first_layer.keys.shape[1],
                 max_len, first_layer.keys.shape[3])
            )
            value_batch = first_layer.values.new_zeros(
                (batch_size, first_layer.values.shape[1],
                 max_len, first_layer.values.shape[3])
            )

            for i, (cache, length) in enumerate(zip(caches, lengths)):
                layer = cache.layers[layer_idx]
                start = max_len - length

                key_batch[i:i+1, :, start:, :].copy_(layer.keys)
                value_batch[i:i+1, :, start:, :].copy_(layer.values)

            batched_cache.update(key_batch, value_batch, layer_idx)

        attention_mask = torch.zeros(
            (batch_size, max_len + 1),
            dtype=torch.long,
            device=self.device,
        )
        for i, length in enumerate(lengths):
            attention_mask[i, max_len - length:] = 1

        position_ids = torch.tensor(
            [[length] for length in lengths],
            dtype=torch.long,
            device=self.device,
        )
        cache_position = torch.tensor(
            [max_len], dtype=torch.long, device=self.device
        )
        input_ids = torch.tensor(
            [[int(req.emitted[-1])] for req in requests],
            dtype=torch.long,
            device=self.device,
        )

        # Support both newer and older Transformers cache argument names.
        forward_parameters = inspect.signature(self.target.forward).parameters
        cache_argument = (
            "cache" if "cache" in forward_parameters else "past_key_values"
        )

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": True,
            "return_dict": True,
            cache_argument: batched_cache,
        }

        if self.profile_decode:
            torch.cuda.synchronize()
            profile_pack_ms = (perf_counter() - profile_total_start) * 1000.0
            profile_forward_start = perf_counter()

        out = self.target(**model_inputs)

        tokens = out.logits[:, -1, :].argmax(dim=-1).tolist()

        if self.profile_decode:
            torch.cuda.synchronize()
            profile_forward_ms = (
                perf_counter() - profile_forward_start
            ) * 1000.0
            profile_unpack_start = perf_counter()

        # Transformers versions expose the updated cache under different names.
        updated_cache = getattr(out, "cache", None)
        if updated_cache is None:
            updated_cache = getattr(out, "past_key_values", None)

        if updated_cache is None:
            raise RuntimeError(
                "Model output contains neither 'cache' nor 'past_key_values'. "
                "Cannot safely continue batched decoding."
            )

        # Split the cache and strip left-padding for each request.
        for i, (req, old_length) in enumerate(zip(requests, lengths)):
            start = max_len - old_length
            individual_cache = DynamicCache(config=self.target.config)

            for layer_idx in range(len(updated_cache.layers)):
                layer = updated_cache.layers[layer_idx]
                individual_cache.update(
                    layer.keys[i:i+1, :, start:, :],
                    layer.values[i:i+1, :, start:, :],
                    layer_idx,
                )

            req.cache = individual_cache

        if self.profile_decode:
            torch.cuda.synchronize()
            profile_unpack_ms = (
                perf_counter() - profile_unpack_start
            ) * 1000.0

            self.decode_profile.append({
                "batch_size": batch_size,
                "max_kv_length": max_len,
                "pack_ms": profile_pack_ms,
                "forward_ms": profile_forward_ms,
                "unpack_ms": profile_unpack_ms,
                "total_ms": (
                    profile_pack_ms
                    + profile_forward_ms
                    + profile_unpack_ms
                ),
            })

        return [int(token) for token in tokens]

    def step(self, arrivals, emit: Callable[[str, int], None]):
        self._ingest(arrivals)
        self._admit()
        if not self.active:
            return

        # One batched forward for all currently decoding requests.
        decode_batch = [
            req for req in self.active.values() if req.is_decoding
        ]

        if decode_batch:
            tokens = self._batched_decode(decode_batch)
            now_ms = self._now_ms()

            # Preserve original active-request commit order.
            for req, token in zip(decode_batch, tokens):
                if req.request_id in self.active:
                    self._commit(req, token, emit, now_ms)

        # Existing one-request-at-a-time bounded prefill policy.
        active_now = list(self.active.values())
        req = self.scheduler.oldest_prefill(active_now)

        if req is not None:
            recent_worst_gap = (
                max(self.recent_gaps_ms) if self.recent_gaps_ms else None
            )
            active_decoders = sum(x.is_decoding for x in active_now)

            chunk_size = self.scheduler.choose_chunk(
                active_now, len(self.waiting), recent_worst_gap
            )

            amount = min(
                chunk_size, len(req.prompt_ids) - req.prefill_pos
            )

            self.policy_trace.append({
                "elapsed_ms": round(self._now_ms(), 3),
                "variant": self.variant,
                "prefill_request_id": req.request_id,
                "active_decoders": active_decoders,
                "pending_requests": len(self.waiting),
                "recent_worst_gap_ms": (
                    None if recent_worst_gap is None
                    else round(recent_worst_gap, 3)
                ),
                "selected_chunk_tokens": chunk_size,
                "actual_chunk_tokens": amount,
            })

            start = req.prefill_pos
            end = start + amount
            req.cache, logits = forward_chunk(
                self.target,
                req.prompt_ids[start:end],
                self.device,
                req.cache,
            )
            req.prefill_pos = end

            if not req.is_prefilling:
                self._commit(
                    req, greedy_token(logits), emit, self._now_ms()
                )

        self._admit()

    def _commit(self, req, token, emit, now_ms):
        token = int(token)
        emit(req.request_id, token)

        if req.first_commit_ms is None:
            req.first_commit_ms = now_ms

        if req.last_commit_ms is not None:
            self.recent_gaps_ms.append(
                max(0.0, now_ms - req.last_commit_ms)
            )

        req.last_commit_ms = now_ms
        req.emitted.append(token)

        if len(req.emitted) >= req.output_tokens:
            req.finished = True
            self.completed.add(req.request_id)
            del self.active[req.request_id]


def make_batched_engine(context, variant: str):
    return BatchedDecodeEngine(context, variant)
