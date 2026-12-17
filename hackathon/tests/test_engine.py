from types import SimpleNamespace

import hackathon.src.engine as engine_module
from hackathon.src.engine import TwoClocksEngine


class FakeContext:
    target = object()
    device = "cpu"
    eos_id = 2
    max_active = 8


def install_fake_model(monkeypatch, token=2):
    calls = []

    def fake_forward(model, ids, device, cache=None):
        calls.append(tuple(ids))
        return (int(cache or 0) + len(ids), SimpleNamespace(token=token))

    monkeypatch.setattr(engine_module, "forward_chunk", fake_forward)
    monkeypatch.setattr(engine_module, "greedy_token", lambda logits: logits.token)
    return calls


def test_eos_is_ordinary_token_and_exact_budget_is_emitted(monkeypatch):
    install_fake_model(monkeypatch, token=FakeContext.eos_id)
    engine = TwoClocksEngine(FakeContext(), "baseline")
    emitted = []
    request = {"request_id": "r", "arrival_ms": 0, "prompt_ids": [4, 5], "output_tokens": 3}

    engine.step([request], lambda rid, tok: emitted.append((rid, tok)))
    engine.step([], lambda rid, tok: emitted.append((rid, tok)))
    engine.step([], lambda rid, tok: emitted.append((rid, tok)))

    assert emitted == [("r", 2), ("r", 2), ("r", 2)]
    assert "r" in engine.completed
    assert not engine.active


def test_one_prefill_progresses_per_step_and_decoders_keep_progressing(monkeypatch):
    calls = install_fake_model(monkeypatch, token=7)
    engine = TwoClocksEngine(FakeContext(), "baseline")
    emitted = []
    emit = lambda rid, tok: emitted.append((rid, tok))
    arrivals = [
        {"request_id": "a", "arrival_ms": 0, "prompt_ids": [1, 2], "output_tokens": 3},
        {"request_id": "b", "arrival_ms": 0, "prompt_ids": [3, 4], "output_tokens": 3},
    ]

    engine.step(arrivals, emit)
    # Only oldest prefill is processed in the first step.
    assert emitted == [("a", 7)]
    engine.step([], emit)
    # Existing decoder advances, then second request's prefill advances.
    assert ("a", 7) in emitted
    assert ("b", 7) in emitted
    assert len(emitted) == 3
    assert calls[:3] == [(1, 2), (7,), (3, 4)]


def test_requests_over_active_limit_are_queued_fifo(monkeypatch):
    install_fake_model(monkeypatch, token=1)
    context = FakeContext()
    context.max_active = 1
    engine = TwoClocksEngine(context, "baseline")
    arrivals = [
        {"request_id": rid, "arrival_ms": 0, "prompt_ids": [i], "output_tokens": 1}
        for i, rid in enumerate(("first", "second"), start=10)
    ]
    emitted = []
    engine.step(arrivals, lambda rid, tok: emitted.append(rid))
    assert emitted == ["first"]
    assert [req.request_id for req in engine.active.values()] == ["second"]
    engine.step([], lambda rid, tok: emitted.append(rid))
    assert emitted == ["first", "second"]


def test_duplicate_request_id_is_rejected(monkeypatch):
    install_fake_model(monkeypatch)
    engine = TwoClocksEngine(FakeContext(), "baseline")
    req = {"request_id": "same", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 1}
    engine.step([req], lambda *_: None)
    try:
        engine.step([req], lambda *_: None)
    except ValueError as exc:
        assert "duplicate request_id" in str(exc)
    else:
        raise AssertionError("duplicate request ID was accepted")
