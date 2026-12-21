"""LRP patch maps for torchvision's `VisionTransformer` (`vit_b_16`, `vit_l_16`, ...).

Rule sites, top to bottom:
- `conv_proj` (Conv2d): input rule, z+ or plain gradient x input.
- `EncoderBlock`: the two residual merges — ResLRP's gamma rule.
- `nn.MultiheadAttention` (self-attention): AttnLRP (uniform split) or CP-LRP (constant pattern).
- `LayerNorm`: statistics as constants. `GELU`: identity rule.
"""

from collections.abc import Callable

import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torchvision.models.vision_transformer import EncoderBlock

from reslrp.models import resolve
from reslrp.patcher import PatchMap
from reslrp.rules import (
    attention_qkv_rule,
    layer_norm_forward,
    non_linear_forward,
    residual_gamma,
    zplus_conv_forward,
)

PIXEL_EMBEDDING = "conv_proj"  # module that receives the pixels (input rule)

#: Additive parameters besides biases, for `zero_biases(model, additive=ADDITIVE)`.
ADDITIVE = ("pos_embedding", "class_token")


def attention_forward(cp: bool) -> Callable[..., tuple[Tensor, None]]:
    """Self-attention forward with the CP-LRP (`cp=True`) or AttnLRP rule.

    returns `(output, None)` like MHA.
    """

    def forward(
        self: nn.MultiheadAttention,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        **kwargs,
    ) -> tuple[Tensor, None]:
        if not (query is key is value and self.batch_first) or attn_mask is not None or key_padding_mask is not None:
            raise NotImplementedError("only unmasked batch-first self-attention, as in torchvision's ViT")

        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = rearrange(qkv, "b n (three h d) -> three b h n d", three=3, h=self.num_heads)
        q, k, v = attention_qkv_rule(q, k, v, cp)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(rearrange(x, "b h n d -> b n (h d)")), None

    return forward


def block_forward(gamma: float) -> Callable[..., Tensor]:
    """Block forward with the ResLRP gamma rule on both residual merges (`gamma=0`: plain sums)."""

    def forward(self: EncoderBlock, input: Tensor) -> Tensor:
        x = self.ln_1(input)
        x, _ = self.self_attention(x, x, x, need_weights=False)
        x = residual_gamma(input, self.dropout(x), gamma)
        return residual_gamma(x, self.mlp(self.ln_2(x)), gamma)

    return forward


def patch_map(method: str = "reslrp", gamma: float | None = None, input_rule: str = "zplus") -> PatchMap:
    """Patch map for `Patcher` / `attribute`.

    Args:
        method: `reslrp`, `cp_reslrp`, `attn_lrp`, `cp_lrp`, or `inputxgradient` (no rules).
        gamma: Residual gamma; defaults to the method's (1 for the ResLRP variants, 0 otherwise).
        input_rule: `zplus` or `gradient` at the patch embedding.
    """
    recipe = resolve(method, gamma, input_rule)
    if recipe is None:
        return {}
    return {
        nn.LayerNorm: layer_norm_forward,
        nn.GELU: non_linear_forward,
        nn.MultiheadAttention: attention_forward(recipe.cp),
        EncoderBlock: block_forward(recipe.gamma),
        **({PIXEL_EMBEDDING: zplus_conv_forward} if recipe.zplus else {}),
    }
