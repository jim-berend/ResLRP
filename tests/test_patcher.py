import pytest
import torch
from torch import nn

from reslrp.patcher import Patcher


def output_and_input_grad(model, image):
    x = image.clone().requires_grad_()
    out = model(x)
    out[0, 0].backward()
    return out.detach(), x.grad


def zero_forward(self, x):
    return torch.zeros_like(x)


def test_patcher_is_scoped_and_reversible(toy_vit, image):
    out_before, grad_before = output_and_input_grad(toy_vit, image)

    with Patcher(toy_vit, {nn.LayerNorm: zero_forward}):
        out_patched, _ = output_and_input_grad(toy_vit, image)
    assert not torch.equal(out_patched, out_before)

    out_after, grad_after = output_and_input_grad(toy_vit, image)
    assert torch.equal(out_after, out_before)
    assert torch.equal(grad_after, grad_before)
    assert all("forward" not in m.__dict__ for m in toy_vit.modules())


def test_name_glob_overrides_class_entry(toy_vit, image):
    identity = lambda self, x: x
    with Patcher(toy_vit, {nn.LayerNorm: zero_forward, "blocks.1.*": identity}):
        x = torch.randn(2, 3, 32)
        assert torch.equal(toy_vit.blocks[0].norm1(x), torch.zeros_like(x))
        assert torch.equal(toy_vit.blocks[1].norm1(x), x)
        assert torch.equal(toy_vit.norm(x), torch.zeros_like(x))


def test_class_entry_matches_exact_type_only(toy_vit):
    class MyNorm(nn.LayerNorm):
        pass

    toy_vit.norm = MyNorm(32)
    with Patcher(toy_vit, {nn.LayerNorm: zero_forward}):
        x = torch.randn(2, 3, 32)
        assert not torch.equal(toy_vit.norm(x), torch.zeros_like(x))


def test_name_glob_matching_nothing_is_an_error(toy_vit):
    with pytest.raises(ValueError, match="blokcs"), Patcher(toy_vit, {"blokcs.*.norm1": zero_forward}):
        pass


def test_patcher_refuses_reentry(toy_vit):
    patcher = Patcher(toy_vit, {nn.LayerNorm: zero_forward})
    with patcher, pytest.raises(RuntimeError), patcher:
        pass


def test_attribute_takes_several_inputs_through_a_custom_forward(toy_vit, image):
    from reslrp import attribute, check_conservation, zero_biases
    from tests.toy import ADDITIVE, toy_map

    half = image / 2
    forward = lambda model, a, b: model(a + b)
    patch_map = toy_map(cp=True, gamma=1.0)
    (r_a, r_b), score = attribute(toy_vit, (half, half), 2, patch_map, forward=forward)
    single, single_score = attribute(toy_vit, image, 2, patch_map)
    torch.testing.assert_close(r_a + r_b, single)  # each half carries its share of the same relevance
    torch.testing.assert_close(score, single_score)
    with zero_biases(toy_vit, additive=ADDITIVE):
        relevance, logit = check_conservation(toy_vit, (half, half), 2, patch_map, forward=forward)
    torch.testing.assert_close(relevance, logit, rtol=1e-4, atol=1e-5)
