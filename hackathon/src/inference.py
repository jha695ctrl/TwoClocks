from __future__ import annotations
import torch

@torch.inference_mode()
def forward_chunk(model, input_ids: list[int], device: str, past_key_values=None):
    """Run one target-model chunk and return its KV cache plus final-position logits."""
    if not input_ids:
        raise ValueError("input_ids must not be empty")
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    out = model(input_ids=x, past_key_values=past_key_values, use_cache=True,
                return_dict=True)
    return out.past_key_values, out.logits[0, -1, :]

def greedy_token(logits) -> int:
    # torch.argmax returns the first maximum, implementing lowest-token-ID tie break.
    return int(torch.argmax(logits, dim=-1).item())
