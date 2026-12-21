# The primitives and the rule naming in this module are adapted from LXT (LRP eXplains Transformers),
# https://github.com/rachtibat/LRP-eXplains-Transformers, released under the Clear BSD License:
# Copyright (c) 2024, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & the authors:
# Reduan Achtibat, Sayed Mohammad Vakilzadeh Hatefi, Maximilian Dreyer, Aakriti Jain, Thomas Wiegand,
# Sebastian Lapuschkin, Wojciech Samek.

"""LRP rules as autograd functions, in the Gradient x Input form of LXT's efficient mode.

Each rule leaves the forward value untouched and only rewrites the backward, so that after one
ordinary `backward()` from the target logit, `x * x.grad` at any tensor `x` is its LRP relevance.
Naming follows LXT (`lxt/efficient/rules.py`): a lowercase function wrapping a `<name>_fn` Function,
so these rules can move upstream unchanged.
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.autograd import Function

IDENTITY_EPS = 1e-10
STABILIZER_EPS = 1e-6  # sign-preserving stabilizer of the gamma / z+ rule denominators (as in zennit)


def stabilize(z: Tensor) -> Tensor:
    """`z + eps * sign(z)` (with sign(0) = +1), keeping `z`'s dtype."""
    return z + STABILIZER_EPS * (2 * (z >= 0).to(z.dtype) - 1)


# ---- primitives (as in LXT's efficient mode) ----


def identity_rule_implicit(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Identity rule for an element-wise non-linearity `fn`: relevance passes through unchanged.

    The backward uses `fn(x) / x` as the local Jacobian, so `x * grad_x = fn(x) * grad_out`.
    """
    return identity_rule_implicit_fn.apply(fn, x)


def divide_gradient(x: Tensor, factor: float = 2) -> Tensor:
    """Uniform rule: divide the relevance flowing back through `x` by `factor`.

    Placed on the output of a product of `factor` inputs (e.g. `attn @ v`), so each input
    receives an equal share instead of the full relevance.
    """
    return divide_gradient_fn.apply(x, factor)


def stop_gradient(x: Tensor) -> Tensor:
    """Treat `x` as a constant (CP-LRP: the attention pattern carries no relevance)."""
    return x.detach()


class identity_rule_implicit_fn(Function):
    """Autograd function behind :func:`identity_rule_implicit`."""

    @staticmethod
    def forward(ctx, fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
        out = fn(x)
        ctx.save_for_backward(out / (x + IDENTITY_EPS))
        return out

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[None, Tensor]:
        (ratio,) = ctx.saved_tensors
        return None, grad * ratio


class divide_gradient_fn(Function):
    """Autograd function behind :func:`divide_gradient`."""

    @staticmethod
    def forward(ctx, x: Tensor, factor: float = 2) -> Tensor:
        ctx.factor = factor
        # a view with x's exact strides: returning x itself would renormalize size-1 dims, and kernels such
        # as SDPA choose their algorithm by stride, so the forward would no longer be bit-identical
        return x.as_strided(x.size(), x.stride(), x.storage_offset())

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None]:
        return grad / ctx.factor, None


# ---- forward patches for common modules: fn(self, x), usable by Patcher and LXT alike ----


def layer_norm_forward(self: nn.LayerNorm, x: Tensor) -> Tensor:
    """LayerNorm with its standard deviation treated as a constant (identity rule on the scaling)."""
    mean = x.mean(-1, keepdim=True)
    std = (x.var(-1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()  # <-
    y = (x - mean) / std
    if self.weight is not None:
        y = y * self.weight
    return y + self.bias if self.bias is not None else y


def rms_norm_forward(self: nn.Module, x: Tensor) -> Tensor:
    """Transformers' RMSNorm (fp32 statistics, `weight * normed.to(dtype)`) with the RMS treated as a constant.

    Same arithmetic as the stock forward, so the output is bit-identical; only the gradient changes.
    """
    dtype = x.dtype
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon).detach()  # <-
    return self.weight * h.to(dtype)


def gated_mlp_forward(self: nn.Module, x: Tensor) -> Tensor:
    """Gated MLP `down(act(gate(x)) * up(x))` (LLaMA / Qwen naming) under AttnLRP.

    The uniform rule splits relevance evenly over the gate and up branches of the product; the activation
    module `act_fn` carries its own identity rule (patch it with :func:`non_linear_forward`).
    """
    return self.down_proj(divide_gradient(self.act_fn(self.gate_proj(x)) * self.up_proj(x), 2))


def cp_gated_mlp_forward(self: nn.Module, x: Tensor) -> Tensor:
    """Gated MLP under CP-LRP: the gate is a constant, relevance follows the up branch."""
    return self.down_proj(self.act_fn(stop_gradient(self.gate_proj(x))) * self.up_proj(x))


def non_linear_forward(self: nn.Module, x: Tensor) -> Tensor:
    """Element-wise activation module (GELU, SiLU, ...) under the identity rule.

    Calls the module's unpatched forward: `original_forward` when patched on the class (LXT's
    `monkey_patch` keeps it there), else the class forward (the :class:`Patcher` patches instances).
    """
    original = getattr(self, "original_forward", None) or (lambda t: type(self).forward(self, t))
    return identity_rule_implicit(original, x)


def zplus_conv_forward(self: nn.Conv2d | nn.Conv3d, x: Tensor) -> Tensor:
    """Input-layer conv (patch embedding) under the z+ rule (alpha=1, beta=0), as zennit's `ZPlus`.

    Relevance flows only along positive contributions: positive inputs through positive weights
    (plus the positive bias part, which absorbs its share) and negative inputs through negative
    weights. The forward value is the ordinary conv output.
    """
    w, b = self.weight, self.bias
    out = self._conv_forward(x, w, b)
    pos = self._conv_forward(x.clamp(min=0), w.clamp(min=0), None if b is None else b.clamp(min=0))
    neg = self._conv_forward(x.clamp(max=0), w.clamp(max=0), None)
    z = pos + neg  # the bias part does not depend on x, so it only enters the denominator
    surrogate = z * (out / stabilize(z)).detach()
    return out.detach() + (surrogate - surrogate.detach())


# ---- residual merge: the ResLRP rule ----


def residual_gamma(a: Tensor, b: Tensor, gamma: float = 1.0) -> Tensor:
    """Residual merge `a + b` with the LRP-gamma rule on its backward (ResLRP).

    Relevance of the sum is split between the two branches in proportion to
    `x * (1 + gamma * [x agrees in sign with a + b])`, which favours the branch that drives the
    output and suppresses the sign-inconsistent one. `gamma=0` is exactly the plain sum, i.e. the
    proportional split that AttnLRP applies implicitly.

    Args:
        a: First summand, e.g. the residual stream.
        b: Second summand, e.g. a block's branch output; same shape as `a`.
        gamma: Strength of the positive-contribution bias; 0 recovers the plain sum.
    """
    if gamma == 0:
        return a + b
    return residual_gamma_fn.apply(a, b, gamma)


class residual_gamma_fn(Function):
    """Autograd function behind :func:`residual_gamma`."""

    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor, gamma: float) -> Tensor:
        out = a + b
        pos = out > 0
        ca = 1 + gamma * torch.where(pos, a > 0, a < 0).to(a.dtype)
        cb = 1 + gamma * torch.where(pos, b > 0, b < 0).to(b.dtype)
        den = ca * a + cb * b
        scale = out / stabilize(den)
        ctx.save_for_backward(ca * scale, cb * scale)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, None]:
        ga, gb = ctx.saved_tensors
        return grad * ga, grad * gb, None


# ---- attention ----


def attention_qkv_rule(q: Tensor, k: Tensor, v: Tensor, cp: bool) -> tuple[Tensor, Tensor, Tensor]:
    """Apply the attention rule to queries, keys and values, before `softmax(q k^T) v`.

    CP-LRP treats the attention pattern as constant (q, k detached). AttnLRP splits relevance
    uniformly over each bilinear product: half to the values, half to the pattern, which halves
    again over q and k. Acting on q, k, v rather than on the matmul outputs keeps fused
    `scaled_dot_product_attention` usable.
    """
    if cp:
        return stop_gradient(q), stop_gradient(k), v
    return divide_gradient(q, 4), divide_gradient(k, 4), divide_gradient(v, 2)
