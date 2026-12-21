---
name: port-lrp-to-model
description: Port LRP / ResLRP to a transformer that reslrp does not cover yet — write its patch map (rules for norms, activations, attention, gated MLPs, residual merges) and verify it. Use when asked to explain, attribute or apply (Res)LRP / AttnLRP / CP-LRP to a new model or architecture.
---

# Port LRP to a new model

The rules live in `reslrp.rules`; a model family is one file in `reslrp/models/` that installs them as replacement forwards (a *patch map*). Porting means writing that file and proving it with `reslrp.checks`. The bundled family files are the templates: find them with `python -c "import reslrp.models, os; print(os.path.dirname(reslrp.models.__file__))"`. Their tests and the worked example (`notebooks/01_port_lrp_to_a_new_model.ipynb`) are in the reslrp repository: clone it when you need them.

## Steps

1. **Inventory the rule sites.** Load the model in eval mode and run `find_rule_sites(model, {})`. It lists norms, activations, attention modules and blocks by class name; gated MLPs and inline operations (`*`, `+`, `F.silu`, `softmax`) are invisible to it, so also read the `forward` of every block, attention, MLP and norm class in the installed library source. Write down each site and its rule:

   | Site | Rule | Function |
   |---|---|---|
   | LayerNorm / RMSNorm | statistics constant | `layer_norm_forward`, `rms_norm_forward` |
   | GELU / SiLU module | identity rule | `non_linear_forward` |
   | softmax attention | AttnLRP split or CP-LRP constant pattern, on q, k, v before the kernel | `attention_qkv_rule(q, k, v, cp)` |
   | gated MLP `down(act(gate) * up)` | uniform rule on the product (CP: gate constant) | `gated_mlp_forward`, `cp_gated_mlp_forward` |
   | every residual `x + branch(x)` | ResLRP gamma rule | `residual_gamma(x, branch, gamma)` |
   | input conv / patch embedding | z+ | `zplus_conv_forward` |
   | Linear, pooling, LayerScale | none (Gradient x Input is already LRP-epsilon) | — |

   Done when every module and inline op on the path from logit to input has a row.

2. **Copy the closest family file** as the template: `timm_vit.py` (timm ViTs), `tv_vit.py` (torchvision), `qwen2_5_vl.py` (HF VLM, two towers, several inputs). Keep its shape: module docstring listing the rule sites, `PIXEL_EMBEDDING`, `ADDITIVE`, forward factories, and `patch_map(method, ..., input_rule)` built on `reslrp.models.resolve` — one `gamma`, or one per tower. Done when the file imports and `patch_map` returns an entry for every row of step 1.

3. **Write the forwards by transcription.** Copy each stock `forward` from the installed library and insert only the rule calls. Same arguments, same return type, same kernel (`F.scaled_dot_product_attention`, or the model's own attention interface for HF models), so the patched model computes the same numbers. Done when every forward factory in the file is a transcription with rule calls inserted.

4. **Verify.** All four must pass; add them as tests modelled on the repository's `tests/test_models.py` and `tests/test_qwen2_5_vl.py`, on a tiny random-init config (unit-scale weights: a zero-initialized head makes every check pass trivially):
   - **Exact forward:** logits under `Patcher(model, patch_map(m))` equal the stock logits for every method — `torch.equal`, or a tight tolerance where a fused kernel is decomposed in Python (`nn.LayerNorm`, even in fp32).
   - **Coverage:** `find_rule_sites(model, patch_map(m))` reports nothing uncovered (this misses gated products and inline ops; the conservation check catches those).
   - **Conservation:** inside `zero_biases(model, additive=ADDITIVE)`, `check_conservation` with `cp_lrp` and `cp_reslrp` gives relevance equal to the logit (relative gap ≤ 1e-4 in fp32). Only the CP variants conserve: AttnLRP's split through the softmax does not. A gap means a missing or wrong rule: run the `debug-conservation` skill.
   - **Reduction:** ResLRP with gamma 0 gives exactly the `attn_lrp` relevance, and gamma 1 changes it.

   Done when all four are green as tests.

## Gotchas

- **Additive parameters** (position embeddings, class / register tokens) absorb relevance like biases: list them in `ADDITIVE`.
- **Exact class match:** `Patcher` keys by exact type; a subclass needs its own entry.
- **Several inputs** (e.g. pixels + prompt tokens of a VLM): pass a tuple and `forward=` to `attribute` / `check_conservation`; see `qwen2_5_vl.attribution_inputs`. Explain one sample at a time when inputs cannot be split per sample.
- **Bit-exactness:** a surrogate adds an exact zero (`out.detach() + (s - s.detach())`), and a rule that returns its input keeps the input's strides (`as_strided`), since kernels like SDPA choose their algorithm by stride.
- **Precision:** check conservation in fp32; bf16 rounding is large at pixel level.
