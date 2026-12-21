import pytest
import torch
from torch import nn

from reslrp.checks import RuleSite, check_conservation, find_rule_sites, trace_relevance, zero_biases
from tests.toy import ADDITIVE, toy_map

BLOCKS = ["blocks.0", "blocks.1"]


def test_zero_biases_restores_parameters(toy_vit):
    before = {n: p.detach().clone() for n, p in toy_vit.named_parameters()}
    with zero_biases(toy_vit, additive=ADDITIVE):
        zeroed = [n for n, p in toy_vit.named_parameters() if not torch.equal(p, before[n])]
        assert all(torch.count_nonzero(p) == 0 for n, p in toy_vit.named_parameters() if n in zeroed)
    assert {n.rsplit(".", 1)[-1] for n in zeroed} == {"bias", *ADDITIVE}
    assert all(torch.equal(p, before[n]) for n, p in toy_vit.named_parameters())


def test_zero_biases_catches_prefixed_bias_names():
    attn = nn.Module()
    attn.q_bias, attn.v_bias = nn.Parameter(torch.ones(4)), nn.Parameter(torch.ones(4))
    attn.weight = nn.Parameter(torch.ones(4))
    with zero_biases(attn):
        assert torch.count_nonzero(attn.q_bias) == torch.count_nonzero(attn.v_bias) == 0
        assert torch.equal(attn.weight, torch.ones(4))


@pytest.mark.parametrize("gamma", [0.0, 1.0], ids=["cp_lrp", "cp_reslrp"])
def test_cp_methods_conserve_relevance_with_zero_biases(toy_vit, image, gamma):
    with zero_biases(toy_vit, additive=ADDITIVE):
        relevance, logit = check_conservation(toy_vit, image, target=2, patch_map=toy_map(cp=True, gamma=gamma))
    torch.testing.assert_close(relevance, logit, rtol=1e-4, atol=1e-5)


def broken_sites(trace, rtol=1e-3):
    return [name for name, (r_in, r_out) in trace.items() if not torch.allclose(r_in, r_out, rtol=rtol, atol=1e-6)]


def test_trace_localizes_the_block_with_a_missing_rule(toy_vit, image):
    patch_map = toy_map(cp=True, gamma=1.0)
    with zero_biases(toy_vit, additive=ADDITIVE):
        healthy = trace_relevance(toy_vit, image, 2, patch_map, sites=BLOCKS)
        patch_map["blocks.0.norm2"] = nn.LayerNorm.forward  # drop the LayerNorm rule in one place
        broken = trace_relevance(toy_vit, image, 2, patch_map, sites=BLOCKS)
    assert list(healthy) == BLOCKS
    assert broken_sites(healthy) == []
    assert broken_sites(broken) == ["blocks.0"]


def test_trace_refuses_a_site_called_twice(toy_vit, image):
    toy_vit.blocks[1] = toy_vit.blocks[0]
    with pytest.raises(ValueError, match="called 2 times"):
        trace_relevance(toy_vit, image, 2, toy_map(cp=True, gamma=1.0), sites=["blocks.0"])


def test_find_rule_sites_flags_uncovered_modules(toy_vit):
    full = find_rule_sites(toy_vit, toy_map(cp=True, gamma=1.0))
    assert all(site.covered for site in full)
    kinds = {}
    for site in full:
        kinds.setdefault(site.kind, set()).add(site.name)
    assert kinds == {
        "block": {"blocks.0", "blocks.1"},
        "attn": {"blocks.0.attn", "blocks.1.attn"},
        "norm": {"blocks.0.norm1", "blocks.0.norm2", "blocks.1.norm1", "blocks.1.norm2", "norm"},
        "act": {"blocks.0.mlp.1", "blocks.1.mlp.1"},
    }

    patch_map = toy_map(cp=True, gamma=1.0)
    del patch_map[nn.GELU]
    uncovered = {site.name for site in find_rule_sites(toy_vit, patch_map) if not site.covered}
    assert uncovered == {"blocks.0.mlp.1", "blocks.1.mlp.1"}


def test_find_rule_sites_blocks_in_sequential_but_not_layer_lists(toy_vit):
    toy_vit.blocks = nn.Sequential(*toy_vit.blocks)  # timm / torchvision keep blocks in nn.Sequential
    toy_vit.heads = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])  # repeated leaves are not blocks
    blocks = [site for site in find_rule_sites(toy_vit, {}) if site.kind == "block"]
    assert blocks == [RuleSite("blocks.0", "block", False), RuleSite("blocks.1", "block", False)]
