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
