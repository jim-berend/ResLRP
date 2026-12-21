---
name: explain-with-lxt
description: Apply ResLRP through LXT (LRP-eXplains-Transformers) monkey_patch for a fixed production setup, or add a model family to reslrp.lxt. Use when the user works with LXT, wants explanations from plain autograd without a Patcher, or wants to contribute a ResLRP map to LXT.
---

# Explain with LXT

`reslrp.lxt` turns reslrp patch maps into LXT's format. LXT patches *classes*, process-wide and without undo; afterwards plain autograd is the LRP backward: forward, `backward()` from the explained logit, relevance = `x * x.grad`. Needs the `lxt` extra. Worked example: `notebooks/02_reslrp_with_lxt.ipynb` in the reslrp repository.

## Steps

1. **Patch once per process, before the first explained forward**, with one map per model family:

   ```python
   from lxt.efficient import monkey_patch
   import reslrp.lxt
   from torchvision.models import vision_transformer

   monkey_patch(vision_transformer, reslrp.lxt.torchvision_vit("reslrp"))
   # Qwen2.5-VL: monkey_patch(modeling_qwen2_5_vl, reslrp.lxt.qwen2_5_vl("reslrp"))
   ```

   Done when `monkey_patch` returns without an "already patched" error.

2. **Explain**: `x.requires_grad_()`, forward, `logits[0, target].backward()`, read `x * x.grad`. For Qwen2.5-VL, `reslrp.models.qwen2_5_vl.attribution_inputs` gives the pixel and prompt-embedding inputs and their forward. Done when the relevance tensor has the input's shape.

3. **Compare another LRP method** in the same process with a `Patcher` on top: `attribute(model, x, target, family.patch_map("attn_lrp"))`. Instance patches override LXT's class patches only for the classes the `Patcher` map covers, so this works for `attn_lrp`, `cp_lrp`, `cp_reslrp` and other gammas with the same input rule. Input x Gradient and a different input rule leave LXT's patches in place: compute those in a fresh process. Done when every requested method's relevance is computed in a setup that installs exactly its rules.

## One method per process

The patches refuse a class that LXT or reslrp already patched with a different rule, because stacking mixes rule sets (or recurses on LXT's own maps); switching method or gamma under LXT needs a fresh process. Maps of different families combine. Use our map for a family instead of LXT's built-in one: applying both in one process raises.

## A new family

Write the family's patch map first (`port-lrp-to-model` skill), then `reslrp.lxt.to_lxt(patch_map, name_classes)`: LXT patches classes only, so every name key (e.g. the patch embedding) maps to the class of that module, which LXT then patches for every instance — check that the model has no other instance of that class (e.g. a convolutional stem next to the patch embedding). Verify that the LXT path equals the `Patcher` path, in a subprocess per run (the repository's `tests/test_lxt.py` and `tests/lxt_worker.py`).
