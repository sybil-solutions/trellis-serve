from types import SimpleNamespace
import sys

import pytest
import torch

from sglang_exl3 import plugin


def _stub_sglang(monkeypatch, token_map, target_heads):
    loaded = []
    fake_unquant = SimpleNamespace(UnquantizedEmbeddingMethod=object)
    fake_runtime = SimpleNamespace(get_spec=lambda: SimpleNamespace(speculative_token_map=token_map))
    fake_spec_utils = SimpleNamespace(load_token_map=lambda p: (loaded.append(p), torch.tensor([0, 1]))[1])
    fake_linear = SimpleNamespace(TARGET_LM_HEADS=target_heads)

    for mod_name, mod in [
        ("sglang", SimpleNamespace()),
        ("sglang.srt", SimpleNamespace()),
        ("sglang.srt.layers", SimpleNamespace()),
        ("sglang.srt.layers.quantization", SimpleNamespace()),
        ("sglang.srt.layers.quantization.unquant", fake_unquant),
        ("sglang.srt.runtime_context", fake_runtime),
        ("sglang.srt.speculative", SimpleNamespace()),
        ("sglang.srt.speculative.spec_utils", fake_spec_utils),
        ("sglang_exl3.sglang_glue", SimpleNamespace(linear=fake_linear)),
        ("sglang_exl3.sglang_glue.linear", fake_linear),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod)
    return loaded


def test_install_hot_head_is_noop_without_token_map(monkeypatch):
    """When --speculative-token-map is omitted, SGLang passes the EXL3 zero-width lm_head placeholder
    before calling set_lm_head_from_target(); _install_hot_head must return cleanly instead of crashing
    in load_token_map(None)."""
    loaded = _stub_sglang(monkeypatch, token_map=None, target_heads=[])

    sentinel_head = SimpleNamespace(weight=torch.empty((16, 0)))
    draft = SimpleNamespace(lm_head=sentinel_head)

    plugin._install_hot_head(draft)

    assert draft.lm_head is sentinel_head
    assert loaded == []


def test_install_hot_head_still_raises_when_token_map_set_without_target_head(monkeypatch):
    _stub_sglang(monkeypatch, token_map="/tmp/hot.pt", target_heads=[])

    with pytest.raises(RuntimeError, match="no quantized target lm_head was registered"):
        plugin._install_hot_head(SimpleNamespace(lm_head=SimpleNamespace()))
