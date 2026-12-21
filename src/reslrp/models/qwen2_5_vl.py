"""LRP patch maps for Qwen2.5-VL (`Qwen2_5_VLForConditionalGeneration`, transformers >= 5.20), both towers.

Rule sites, top to bottom:
- `model.visual.patch_embed.proj` (Conv3d): input rule, z+ or plain gradient x input.
- `Qwen2_5_VLVisionBlock` / `Qwen2_5_VLDecoderLayer`: the residual merges — ResLRP's gamma rule, with
  its own gamma per tower (`gamma_vision`, `gamma_text`).
- `Qwen2_5_VLVisionAttention` (fused qkv, windowed) / `Qwen2_5_VLAttention` (M-RoPE, GQA): AttnLRP or
  CP-LRP on q, k, v right before the model's own attention kernel (eager or SDPA; not flash).
- `Qwen2_5_VLMLP` / `Qwen2MLP`: gated MLPs, uniform rule on the product (CP: gate held constant).
- `Qwen2_5_VLRMSNorm` (both towers, merger): RMS as a constant. `SiLUActivation`, `nn.GELU`: identity rule.
The attention and block forwards are the stock ones with the rule calls inserted, so the patched model
computes exactly the same logits.

To explain an answer, :func:`attribution_inputs` turns processor outputs into the two inputs relevance is read
from — the pixels and the prompt-token embeddings — and the matching `forward`, for `attribute`.
"""

from collections.abc import Callable

import torch
from einops import rearrange, reduce, repeat
from torch import Tensor, nn
from transformers.activations import SiLUActivation
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as hf
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLAttention,
    Qwen2_5_VLDecoderLayer,
    Qwen2_5_VLMLP,
    Qwen2_5_VLRMSNorm,
    Qwen2_5_VLVisionAttention,
    Qwen2_5_VLVisionBlock,
    Qwen2MLP,
)

from reslrp.models import resolve
from reslrp.patcher import Forward, PatchMap, Target
from reslrp.rules import (
    attention_qkv_rule,
    cp_gated_mlp_forward,
    gated_mlp_forward,
    non_linear_forward,
    residual_gamma,
    rms_norm_forward,
    zplus_conv_forward,
)

#: Additive parameters besides biases (none: positions enter through RoPE, a rotation). # TODO
ADDITIVE = ()
PIXEL_EMBEDDING = "model.visual.patch_embed.proj"  # module that receives the pixels (input rule)


def attention_kernel(module: nn.Module) -> Callable:
    """The attention function the model was loaded with (eager, sdpa, ...), as the stock forward picks it."""
    if hf.is_flash_attention_requested(module.config):
        raise NotImplementedError("load Qwen2.5-VL with eager or sdpa attention, not flash")
    return hf.ALL_ATTENTION_FUNCTIONS.get_interface(module.config._attn_implementation, hf.eager_attention_forward)


def vision_attention_forward(cp: bool) -> Callable[..., Tensor]:
    """Vision self-attention (fused qkv, windowed via `cu_seqlens`) with the CP-LRP or AttnLRP rule."""

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs) -> Tensor:
        q, k, v = rearrange(self.qkv(hidden_states), "n (three h d) -> three n h d", three=3, h=self.num_heads)
        q, k = hf.apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q, k, v = (rearrange(t, "n h d -> 1 h n d") for t in (q, k, v))
        q, k, v = attention_qkv_rule(q, k, v, cp)
        kernel, lengths = attention_kernel(self), (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        windows = []  # attention runs inside each window of patches
        for qw, kw, vw in zip(q.split(lengths, dim=2), k.split(lengths, dim=2), v.split(lengths, dim=2)):
            out, _ = kernel(
                self, qw, kw, vw, attention_mask=None, scaling=self.scaling, dropout=0.0, is_causal=False, **kwargs
            )
            windows.append(out)  # (1, window, heads, head_dim)
        out = rearrange(
            torch.cat(windows, dim=1), "1 n h d -> n (h d)"
        ).contiguous()  # contiguous as in the stock forward
        return self.proj(out)

    return forward


def text_attention_forward(cp: bool) -> Callable[..., tuple[Tensor, Tensor | None]]:
    """Language-model self-attention (M-RoPE, grouped kv heads, KV cache) with the CP-LRP or AttnLRP rule."""

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        position_embeddings=None,
        **kwargs,
    ) -> tuple[Tensor, Tensor | None]:
        q, k, v = (
            rearrange(proj(hidden_states), "b n (h d) -> b h n d", d=self.head_dim)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        q, k = hf.apply_rotary_pos_emb(q, k, *position_embeddings)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        q, k, v = attention_qkv_rule(q, k, v, cp)
        out, weights = attention_kernel(self)(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            position_ids=position_ids,
            **kwargs,
        )
        return self.o_proj(rearrange(out, "b n h d -> b n (h d)").contiguous()), weights

    return forward


def vision_block_forward(gamma: float) -> Callable[..., Tensor]:
    """Vision block with the ResLRP gamma rule on both residual merges (`gamma=0`: plain sums)."""

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs) -> Tensor:
        branch_attn = self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual_gamma(hidden_states, branch_attn, gamma)
        branch_mlp = self.mlp(self.norm2(hidden_states))
        out = residual_gamma(hidden_states, branch_mlp, gamma)
        return out

    return forward


def text_block_forward(gamma: float) -> Callable[..., Tensor]:
    """Decoder layer with the ResLRP gamma rule on both residual merges (`gamma=0`: plain sums)."""

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ) -> Tensor:
        branch_attn, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual_gamma(hidden_states, branch_attn, gamma)
        branch_mlp = self.mlp(self.post_attention_layernorm(hidden_states))
        out = residual_gamma(hidden_states, branch_mlp, gamma)
        return out

    return forward


def patch_map(
    method: str = "reslrp",
    gamma_vision: float | None = None,
    gamma_text: float = 0.0,
    input_rule: str = "zplus",
) -> PatchMap:
    """Patch map for `Patcher` / `attribute`.

    Args:
        method: `reslrp`, `cp_reslrp`, `attn_lrp`, `cp_lrp`, or `inputxgradient` (no rules).
        gamma_vision: Residual gamma in the vision tower; defaults to the method's (1 for the ResLRP variants,
            0 otherwise).
        gamma_text: Residual gamma in the language model; `gamma_text=1.0` applies ResLRP to both towers.
        input_rule: `zplus` or `gradient` at the patch embedding.
    """
    recipe = resolve(method, gamma_vision, input_rule)
    if recipe is None:
        return {}
    mlp = cp_gated_mlp_forward if recipe.cp else gated_mlp_forward
    return {
        Qwen2_5_VLRMSNorm: rms_norm_forward,
        SiLUActivation: non_linear_forward,
        nn.GELU: non_linear_forward,
        Qwen2_5_VLMLP: mlp,
        Qwen2MLP: mlp,
        Qwen2_5_VLVisionAttention: vision_attention_forward(recipe.cp),
        Qwen2_5_VLAttention: text_attention_forward(recipe.cp),
        Qwen2_5_VLVisionBlock: vision_block_forward(recipe.gamma),
        Qwen2_5_VLDecoderLayer: text_block_forward(gamma_text),
        **({PIXEL_EMBEDDING: zplus_conv_forward} if recipe.zplus else {}),
    }


def attribution_inputs(model: nn.Module, inputs: dict) -> tuple[tuple[Tensor, Tensor], Forward]:
    """Split a processed prompt into the tensors to attribute and a forward that consumes them.

    Relevance is read from two tensors: the pixels and the prompt-token embeddings. Inside the
    model, the embeddings at the image placeholder tokens are overwritten by image features, so
    those rows receive no relevance; the image's relevance arrives at `pixels` instead.

    Use as `x, forward = attribution_inputs(model, inputs)`, then `attribute(model, x, target, patch_map, forward)`.

    Args:
        model: The Qwen2.5-VL model.
        inputs: The processor output for one prompt with one image (`input_ids`, `attention_mask`,
            `pixel_values`, `image_grid_thw`).

    Returns:
        A tuple `((pixels, embeddings), forward)`:
            - `pixels`, shape `(1, patches, features)`: the processor's patchified pixel values, one row
              per patch, cast to the model dtype.
            - `embeddings`, shape `(1, seq, hidden)`: the prompt-token embeddings.
            - `forward(model, pixels, embeddings)`: runs the model with the rest of `inputs` and returns
              the logits, shape `(1, seq, vocab)`.
    """
    if inputs["input_ids"].shape[0] != 1:
        raise ValueError("explain one prompt at a time: the pixel rows of several images cannot be split per sample")
    others = {key: value for key, value in inputs.items() if key != "pixel_values"}
    pixels = inputs["pixel_values"].to(model.dtype)[None]
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(inputs["input_ids"])

    def forward(model: nn.Module, pixels: Tensor, embeddings: Tensor) -> Tensor:
        hook = model.get_input_embeddings().register_forward_hook(lambda module, args, output: embeddings)
        try:
            return model(**others, pixel_values=pixels[0], use_cache=False).logits
        finally:
            hook.remove()

    return (pixels, embeddings), forward


def answer_target(token_id: int) -> Target:
    """Target: the logit of vocabulary entry `token_id` at the last position (the next, i.e. answer, token)."""
    return lambda logits: logits[:, -1, token_id]


def patch_heatmap(pixel_relevance: Tensor, image_grid_thw: Tensor, spatial_merge_size: int = 2) -> Tensor:
    """Sum one image's pixel relevance per patch and lay the patches out on the image grid.

    Each row of `pixel_relevance` is one patch, flattened over channels, the two temporal copies of
    the image (a still image is duplicated to `temporal_patch_size=2` frames) and the patch's pixels;
    the patch's relevance is the sum of its row. The processor orders the rows block by block: the
    `m x m` patches that the vision merger fuses into one token are contiguous, and the blocks run
    row by row over the image. The rows are reordered back onto the grid.

    Args:
        pixel_relevance: Relevance of the processor's `pixel_values`, shape `([1,] patches, features)`,
            with or without the leading batch dimension.
        image_grid_thw: The processor's grid `(t, h, w)` in patches, shape `(1, 3)`: one image, `t = 1`.
        spatial_merge_size: Side `m` of the patch blocks the vision merger fuses (2 for Qwen2.5-VL).

    Returns:
        Relevance per patch, shape `(h, w)`, float32; one cell per patch (14 x 14 pixels for Qwen2.5-VL).

    Raises:
        ValueError: If `image_grid_thw` holds more than one image, or a video (`t > 1`).
    """
    (frames, grid_h, grid_w), m = image_grid_thw[0].tolist(), spatial_merge_size
    if image_grid_thw.shape[0] != 1 or frames != 1:
        raise ValueError(f"expected one single-frame image, got image_grid_thw={image_grid_thw.tolist()}")
    rows = reduce(pixel_relevance.float(), "... n f -> n", "sum")
    return rearrange(rows, "(mh mw dh dw) -> (mh dh) (mw dw)", mh=grid_h // m, mw=grid_w // m, dh=m, dw=m)


def pixel_heatmap(pixel_relevance: Tensor, image_grid_thw: Tensor, vision_config) -> Tensor:
    """Pixel relevance `([1,] rows, c * t * p * p)` of one image -> `(h, w)` map at the processed image's pixels.

    Like :func:`patch_heatmap`, one level finer: each row holds one patch (all channels, both temporal copies,
    `p x p` pixels), so channels and copies are summed and the pixels placed inside their patch.
    """
    (frames, grid_h, grid_w), m = image_grid_thw[0].tolist(), vision_config.spatial_merge_size
    if image_grid_thw.shape[0] != 1 or frames != 1:
        raise ValueError(f"expected one single-frame image, got image_grid_thw={image_grid_thw.tolist()}")
    p, t = vision_config.patch_size, vision_config.temporal_patch_size
    return reduce(
        pixel_relevance.float(),
        "... (mh mw dh dw) (c t ph pw) -> (mh dh ph) (mw dw pw)",
        "sum",
        mh=grid_h // m,
        mw=grid_w // m,
        dh=m,
        dw=m,
        t=t,
        ph=p,
        pw=p,
    )


def gray_pixels(image_processor, vision_config) -> Tensor:
    """The normalized value of a gray (0.5) pixel, laid out like one `pixel_values` row `(c * t * p * p,)`."""
    mean, std = (torch.tensor(v) for v in (image_processor.image_mean, image_processor.image_std))
    p, t = vision_config.patch_size, vision_config.temporal_patch_size
    return repeat((0.5 - mean) / std, "c -> (c n)", n=t * p * p)
