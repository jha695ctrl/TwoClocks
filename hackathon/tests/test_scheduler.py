from hackathon.src.adaptive_scheduler import AdaptiveScheduler
from hackathon.src.request_state import RequestState


def state(rid, emitted=0, prefill_pos=1, prompt_len=10, arrival=0):
    req = RequestState(rid, arrival, list(range(prompt_len)), 4)
    req.prefill_pos = prefill_pos
    req.emitted = [1] * emitted
    return req


def test_optimized_shrinks_chunk_when_tail_gap_is_high():
    scheduler = AdaptiveScheduler()
    active = [state("d0", emitted=1, prefill_pos=10), state("p0", emitted=0, prefill_pos=0)]
    assert scheduler.choose_chunk(active, 1, 400.0) == 32


def test_optimized_uses_moderate_chunk_for_warning_gap():
    scheduler = AdaptiveScheduler()
    active = [state("d0", emitted=1, prefill_pos=10), state("p0", emitted=0, prefill_pos=0)]
    assert scheduler.choose_chunk(active, 1, 330.0) == 64


def test_ablation_disables_only_gap_feedback():
    scheduler = AdaptiveScheduler(use_gap_feedback=False)
    active = [state("d0", emitted=1, prefill_pos=10), state("p0", emitted=0, prefill_pos=0)]
    assert scheduler.choose_chunk(active, 3, 100.0) == 128


def test_crowded_queue_uses_normal_chunk():
    scheduler = AdaptiveScheduler()
    active = [state("p0", emitted=0, prefill_pos=0)]
    assert scheduler.choose_chunk(active, 3, None) == 128


def test_oldest_prefill_is_selected_stably():
    scheduler = AdaptiveScheduler()
    later = state("later", emitted=0, prefill_pos=0, arrival=10)
    earlier = state("earlier", emitted=0, prefill_pos=0, arrival=2)
    assert scheduler.oldest_prefill([later, earlier]).request_id == "earlier"



def test_zero_decoders_use_maximum_chunk():
    scheduler = AdaptiveScheduler()
    assert scheduler.choose_chunk([], 0, None) == 256


def test_one_decoder_uses_maximum_chunk():
    scheduler = AdaptiveScheduler()
    active = [state("d0", emitted=1, prefill_pos=10)]
    assert scheduler.choose_chunk(active, 0, None) == 256


def test_two_decoders_use_normal_chunk():
    scheduler = AdaptiveScheduler()
    active = [state(f"d{i}", emitted=1, prefill_pos=10) for i in range(2)]
    assert scheduler.choose_chunk(active, 0, None) == 128


def test_three_decoders_use_normal_chunk():
    scheduler = AdaptiveScheduler()
    active = [state(f"d{i}", emitted=1, prefill_pos=10) for i in range(3)]
    assert scheduler.choose_chunk(active, 0, None) == 128


def test_four_decoders_use_normal_chunk():
    scheduler = AdaptiveScheduler()
    active = [state(f"d{i}", emitted=1, prefill_pos=10) for i in range(4)]
    assert scheduler.choose_chunk(active, 0, None) == 128


def test_six_decoders_use_moderate_chunk():
    scheduler = AdaptiveScheduler()
    active = [state(f"d{i}", emitted=1, prefill_pos=10) for i in range(6)]
    assert scheduler.choose_chunk(active, 0, None) == 64


def test_crowded_queue_caps_maximum_chunk():
    scheduler = AdaptiveScheduler()
    active = [state("d0", emitted=1, prefill_pos=10)]
    assert scheduler.choose_chunk(active, 3, None) == 128
