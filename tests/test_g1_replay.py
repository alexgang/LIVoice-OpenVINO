"""LIV-003a: replay resets override + replay chunk estimate (no OpenVINO needed)."""
import numpy as np

from bench.g1_thinker import decompose, replay_estimate, resets_for


def test_decompose_matches_runtime_rule():
    assert decompose(25, [1, 10], 4) == [10, 10, 10]        # 10 + 10 + padded 5
    assert decompose(21, [1, 10], 4) == [10, 10, 1]
    assert decompose(23, [1, 10], 4) == [10, 10, 1, 1, 1]
    assert decompose(1, [1, 10], 4) == [1]
    assert decompose(10, [1, 10], 4) == [10]
    assert decompose(26, [1, 10], 99) == [10, 10] + [1] * 6


def test_replay_estimate():
    t = {1: 100.0, 10: 150.0}
    ms = replay_estimate([dict(L=25, n1=16), dict(L=21, n1=0)], t, 10.0, [1, 10], 4)
    assert ms[0] == 3 * 150 + 10 + 16 * 110
    assert ms[1] == 2 * 150 + 100 + 10


def test_resets_bug_override():
    n = 5
    z = {'resets': np.arange(n)}
    assert resets_for(z, n, {'resets': [0]}) == ({0}, 'g1_profile')
    assert resets_for(z, n, None) == ({0}, 'first_call')
    assert resets_for(z, n, {'resets': list(range(n))}) == ({0}, 'first_call')
    ok = {'resets': np.array([0, 3])}
    assert resets_for(ok, n, {'resets': [0]}) == ({0, 3}, 'npz')
    assert resets_for({'resets': np.array([0])}, 1, None) == ({0}, 'npz')


def test_count_handoffs():
    from bench.g1_thinker import count_handoffs
    steps = [dict(L=25, n1=3), dict(L=21, n1=0), dict(L=10, n1=2), dict(L=1, n1=0)]
    # [10,10,10,1,1,1] -> 1 ; [10,10,1] -> boundary 1 + 1 ; [10,1,1] -> boundary 1 + 1 ; [1] -> 0
    assert count_handoffs(steps, [1, 10], 4) == [1, 2, 2, 0]


def test_replay_estimate_with_handoff():
    t = {1: 100.0, 10: 150.0}
    steps = [dict(L=25, n1=16), dict(L=21, n1=0)]
    base = replay_estimate(steps, t, 10.0, [1, 10], 4)
    ms = replay_estimate(steps, t, 10.0, [1, 10], 4, t_handoff=20.0)
    assert ms[0] == base[0] + 20.0 and ms[1] == base[1] + 2 * 20.0


class _FakeStateful:
    """Times like a stateful thinker: a 30 ms handoff inside __call__ whenever the graph length changes."""

    def __init__(self):
        self.lens, self.max_len, self.pos, self.active, self.pad_min = [1, 10], 32, 0, None, 4
        self.stats = dict(handoff_sec=0.0, handoffs=0)

    def reset(self):
        self.pos, self.active = 0, None

    def __call__(self, x):
        import time
        import torch
        n = x.shape[1]
        L = 10 if n >= 10 else 1
        if self.active is not None and self.active != L:
            t0 = time.perf_counter()
            time.sleep(0.03)
            self.stats['handoff_sec'] += time.perf_counter() - t0
            self.stats['handoffs'] += 1
        self.active = L
        time.sleep(0.002)
        self.pos += n
        return torch.zeros(1, n, 8)


def test_speed_separates_handoff():
    from bench.g1_thinker import speed
    sp = speed(_FakeStateful(), lambda h: None, 8, rounds=4, n1=5)
    assert sp['handoff_ms']['n'] == 7 and sp['handoff_ms']['per_round'] == 1.75     # prefill ends on L10
    assert sp['handoff_ms']['p50'] >= 25
    assert sp['L1_ms']['p95'] < 15 < sp['L1_ms_legacy']['p95']          # 1 of 5 L1 samples carried the handoff
    assert sp['L10_ms']['p50'] < 15 < sp['L10_ms_legacy']['p50']
