"""LIV-002: _cache_len must read the first full-attention layer; reprofile re-splits steps."""
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import golden as G   # noqa: E402


class FakeCache:
    def __init__(self, per_layer):
        self.per_layer = per_layer

    def get_seq_length(self, layer_idx=0):
        return self.per_layer[layer_idx]


def test_cache_len_uses_first_full_attention():
    cfg = types.SimpleNamespace(layer_types=['linear_attention', 'linear_attention', 'full_attention'])
    c = FakeCache([0, 0, 42])
    assert G._cache_len(c, cfg) == 42
    assert G._cache_len(c, None) == 0            # old behaviour (the bug) without config


def test_cache_len_text_config_and_fallback():
    cfg = types.SimpleNamespace(text_config=types.SimpleNamespace(layer_types=['linear_attention', 'full_attention']))
    assert G._cache_len(FakeCache([0, 7]), cfg) == 7
    assert G._cache_len(object(), cfg) == 1      # no get_seq_length => treated as non-empty


def test_reprofile(tmp_path):
    lens = [35, 22, 1, 1, 1, 24, 1, 1]
    prof = dict(items=[dict(id='x', thinker_calls=len(lens), thinker_lens=lens, resets=list(range(len(lens))),
                            steps=[])], n1_per_step=dict(n=0))
    (tmp_path / 'g1_profile.json').write_text(json.dumps(prof), encoding='utf-8')
    assert G.reprofile(str(tmp_path)) == 0
    new = json.loads((tmp_path / 'g1_profile.json').read_text(encoding='utf-8'))
    it = new['items'][0]
    assert it['resets'] == [0] and it['resets_recorded'] == list(range(len(lens)))
    assert it['steps'] == [dict(L=22, n1=3), dict(L=24, n1=2)]
    assert new['n1_per_step']['n'] == 2
    assert (tmp_path / 'g1_profile.cachelen_bug.json').exists()
