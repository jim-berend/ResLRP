from functools import partial

import torch
from einops import rearrange
from torch import nn

from reslrp.rules import divide_gradient, non_linear_forward, residual_gamma, zplus_conv_forward


def relevance_through(fn, *inputs):
    """Input relevances x * dy/dx with output relevance = output (gradient seed 1)."""
    xs = [t.clone().requires_grad_() for t in inputs]
    fn(*xs).sum().backward()
    return [x.detach() * x.grad for x in xs]


def test_residual_gamma_matches_worked_example():
    # a + b = 1 > 0; only a agrees in sign, so gamma=1 doubles its share:
    # denominator 1 + 1 * 2 = 3, R_a = 2 * 2 / 3, R_b = -1 * 1 / 3
    r_a, r_b = relevance_through(
        lambda a, b: residual_gamma(a, b, gamma=1.0), torch.tensor([2.0]), torch.tensor([-1.0])
    )
    torch.testing.assert_close(r_a, torch.tensor([4 / 3]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(r_b, torch.tensor([-1 / 3]), rtol=1e-5, atol=1e-6)


def test_residual_gamma_zero_is_plain_sum_gradient():
    a, b = torch.randn(2, 64, generator=torch.Generator().manual_seed(0)).unbind()
    xs = [t.clone().requires_grad_() for t in (a, b)]
    residual_gamma(*xs, gamma=0.0).sum().backward()
    for x in xs:
        torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=1e-4, atol=1e-4)


def test_residual_gamma_conserves_relevance():
    a, b = torch.randn(2, 64, generator=torch.Generator().manual_seed(1)).unbind()
    for gamma in (0.25, 1.0, 4.0):
        r_a, r_b = relevance_through(partial(residual_gamma, gamma=gamma), a, b)
        torch.testing.assert_close(r_a + r_b, a + b, rtol=1e-4, atol=1e-4)


def test_residual_gamma_zero_is_exactly_the_plain_sum_at_cancellation():
    # a + b = 0: a stabilized gamma rule would zero the gradient; gamma=0 must stay the plain sum
    xs = [torch.tensor([1.0, 1e-7], requires_grad=True), torch.tensor([-1.0, 0.0], requires_grad=True)]
    residual_gamma(*xs, gamma=0.0).sum().backward()
    for x in xs:
        assert torch.equal(x.grad, torch.ones(2))


def test_non_linear_forward_works_when_patched_on_the_class():
    # LXT patches classes and keeps the original as `original_forward`; the patch must not recurse
    class PatchedGELU(nn.GELU):
        original_forward = nn.GELU.forward
        forward = non_linear_forward

    x = torch.randn(8)
    torch.testing.assert_close(PatchedGELU()(x), nn.functional.gelu(x))


def conv1x1(weight, bias=0.0):
    conv = nn.Conv2d(len(weight), 1, 1)
    with torch.no_grad():
        conv.weight.copy_(rearrange(torch.tensor(weight), "c -> 1 c 1 1"))
        conv.bias.fill_(bias)
    return conv


def zplus_relevance(conv, x):
    x = x.clone().requires_grad_()
    zplus_conv_forward(conv, x).sum().backward()
    return (x * x.grad).detach()


def test_zplus_matches_worked_example():
    # out = 1*3 + (-2)*1 = 1; z+ keeps x+ W+ = 3 and x- W- = 0, so all relevance goes to x_1: R = [1, 0]
    x = rearrange(torch.tensor([1.0, -2.0]), "c -> 1 c 1 1")
    r = zplus_relevance(conv1x1([3.0, 1.0]), x)
    torch.testing.assert_close(r.flatten(), torch.tensor([1.0, 0.0]))


def test_zplus_is_gradient_times_input_for_positive_inputs_and_weights():
    conv = nn.Conv2d(3, 4, 2)
    with torch.no_grad():
        conv.weight.abs_()
        conv.bias.zero_()
    x = torch.rand(1, 3, 5, 5)
    xg = x.clone().requires_grad_()
    conv(xg).sum().backward()
    torch.testing.assert_close(zplus_relevance(conv, x), xg * xg.grad)


def test_zplus_keeps_the_forward_value():
    conv, x = nn.Conv2d(3, 4, 2), torch.randn(1, 3, 5, 5)
    torch.testing.assert_close(zplus_conv_forward(conv, x), conv(x))


def test_divide_gradient_keeps_the_memory_layout():
    q = rearrange(torch.randn(1, 5, 24), "b n (t h d) -> t b h n d", t=3, h=2)[0]  # (1, 2, 5, 4), batch stride 120
    with torch.no_grad():
        assert divide_gradient(q, 4).stride() == q.stride()
    assert divide_gradient(q.detach().requires_grad_(), 4).stride() == q.stride()
