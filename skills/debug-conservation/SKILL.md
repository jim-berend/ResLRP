---
name: debug-conservation
description: Find why LRP relevance is not conserved — the relevance reaching the input differs from the explained logit — and fix the rule. Use when check_conservation shows a gap, or a heatmap looks wrong after porting a model.
---

# Debug conservation

With every additive term zeroed and a conservative method (CP-LRP or CP-ResLRP), a correctly patched model delivers the logit to its input exactly. A gap is a missing or wrong rule somewhere on the path; find the first place it opens.

## Steps

1. **Reproduce the gap as a number.** In fp32, eval mode, inside `zero_biases(model, additive=ADDITIVE)`, run `check_conservation` with `cp_lrp`. Done when the relative gap is reproducible run to run.

2. **Localize the block.** Run `trace_relevance(model, x, target, patch_map, sites=[...])` with the block names (from `find_rule_sites`, kind `block`). Each site reports relevance in and out; a correct block has `in == out`. Walking from the output back, the first block with a gap holds the fault. If every block conserves, the fault is outside the blocks: the input embedding, a merge before the first block (e.g. `+ pos_embed`), the final norm or the head. Done when the gap is pinned to one block or one out-of-block module.

3. **Localize the operation.** Trace the block's branches: `sites=["blocks.5.attn", "blocks.5.mlp"]` (each branch's input reaches the output only through the branch, so `in == out` holds for a correct one). A branch with a gap holds the fault; compare its patched forward line by line with the stock source. If both branches conserve, the fault is in the block's norms or residual merges. Done when one operation explains the gap.

4. **Fix and re-check.** Correct the rule and rerun step 1. Done when the gap is at float precision (≤ 1e-4 relative in fp32), or what remains is a non-conservative operation from the catalogue.

## Catalogue of causes

| Symptom | Cause | Fix |
|---|---|---|
| gap shrinks when more parameters are zeroed | additive parameter left in (`pos_embed`, `cls_token`, `reg_token`, `q_bias`, ...) | add it to `ADDITIVE` |
| gap in every block | norm statistics not constant, or activation without identity rule | patch the norm / activation class (check the exact class name) |
| gap in the attention branch | softmax pattern not constant under CP, or an attention path (e.g. flash) bypassing the patched forward | `attention_qkv_rule(q, k, v, cp=True)`; load with eager or SDPA |
| gap in the MLP branch | gated product without a rule, or inline `F.gelu` / `F.silu` | `gated_mlp_forward` / `cp_gated_mlp_forward`; wrap inline activations in `identity_rule_implicit` |
| branches conserve, block does not | residual `+` outside every patched forward, or a norm without its rule | patch the block forward / the norm |
| gap of ~100 % after the head | normalization in the head (e.g. L2-normalized embeddings) | not conservative by design; check conservation before it |
| absolute gap ~1e-5 with a logit near 0 | the 1e-6 stabilizer of the gamma / z+ rules | not a bug; use a larger logit or an absolute tolerance |
| module listed but not patched | `Patcher` matches the exact class; this is a subclass | add the subclass to the patch map |
