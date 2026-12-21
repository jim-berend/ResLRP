---
name: evaluate-attributions
description: Measure attribution quality with SRG faithfulness and ImageNet-S localization, for ViT classifiers or Qwen2.5-VL. Use when asked to evaluate, benchmark or compare (Res)LRP, AttnLRP, CP-LRP or Input x Gradient heatmaps, or to check a newly ported model's explanations.
---

# Evaluate attributions

Two metrics, each scored on the same attribution of the ground-truth class: **SRG** (occlude the input most- vs least-relevant first and track the logit; higher is more faithful) and **localization** (share of relevance mass inside the ImageNet-S target-class mask; 1 = all on the object). Needs the `eval` extra (and `vlm` for Qwen2.5-VL); the dataset downloads on first use.

## Steps

1. **Pick the eval.** ViT classifiers (timm `VisionTransformer`, torchvision ViT): `python -m reslrp.eval.vit`. Qwen2.5-VL as a forced-choice classifier: `python -m reslrp.eval.vlm`. Done when `--help` of the chosen CLI is read and the flags the task needs are known.

2. **Run it** on a pinned GPU, with the defaults unless the task says otherwise:

   ```bash
   CUDA_VISIBLE_DEVICES=0 python -m reslrp.eval.vit --model timm/<name> --out vit_eval.json
   CUDA_VISIBLE_DEVICES=0 python -m reslrp.eval.vlm --max_images 50 --out vlm_eval.json
   ```

   Done when the JSON is written and the summary table is printed.

3. **Read the report.** `methods.<method>.summary.<metric>` holds `{mean, n}`; `n` below the sample count means some samples were NaN (empty mask, map without mass) and were left out. Compare methods on the same run only (same samples, same seed). Done when every method's means are stated next to `n` and the sample count.

## A newly ported model

The CLIs know the bundled families. For your own family file, call the core with your patch maps. Image classifier: `x, labels, masks = reslrp.eval.imagenet_s.load_samples(preprocess, n)` (the transform must be a torchvision `Resize` + `CenterCrop` pipeline or a torchvision weights preset), then `reslrp.eval.vit.evaluate(model, x, labels, masks, methods)` (input height and width divisible by `grid`, default 14). VLM: follow `reslrp.eval.vlm.score_image`. Turn TF32 off first, as the CLIs do, or scores depend on batch size:

```python
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
```

## Gotcha

VLM: eager attention is the default because it reproduces the published numbers; bf16 rounding moves single-image scores of the LRP methods, so compare means over many images.
