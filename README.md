<div align="center">
  <!-- <img src="assets/logo.svg" width="140" alt="ResLRP" /> -->
  <h1>ResLRP</h1>
  <h3>Residual-aware Layer-wise Relevance Propagation</h3>
  <p>
    An open-source PyTorch library for feature attribution in vision transformer models.
    <!-- <br> -->
    Read our paper
    <a href="https://arxiv.org/abs/2609.17152"><i>Attribution Instability in Vision Transformers: The Role of Residual Cancellation</i></a> and see it in action <a href="https://layerwise.ai/vlm">layerwise.ai/vlm</a>.
  </p>
  <a href="https://openreview.net/forum?id=lF7KVSgNjT"><img src="https://img.shields.io/badge/ICLR-2027-156295" alt="ICLR 2027"></a>
  <a href="https://arxiv.org/abs/2609.17152"><img src="https://img.shields.io/badge/arXiv-2609.17152-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg" alt="License: BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/Python-%3E%3D3.10-439e8c" alt="Python >= 3.10">
</div>

Feature attributions for most vision transformer checkpoints are dominated by artifacts that
do not reflect what the model uses. The cause is cancellation at the residual connections: when an
attention or MLP update opposes the residual stream, their sum is small, and standard LRP rules,
which divide by that sum, amplify the relevance of both terms.

<div align="center">
  <img src="assets/output.png" width="700" alt="ladybug image: Gradient × Input, AttnLRP, ResLRP, CP-ResLRP" />
</div>

ResLRP fixes this with one rule: an LRP-γ rule at every residual merge `x + branch(x)`, which favors
the branch that drives the output and bounds the amplification. Everything else stays as in AttnLRP (γ = 0 recovers it exactly) and an **attribution is still only one backward pass**.

<div align="center">
  <img src="assets/rule.svg" width="700" alt="Cancellation occurs when an attention or MLP update opposes the residual stream, leaving a small post-addition activation. Standard rules divide by it, amplifying opposing relevance terms. ResLRP bounds relevance amplification and improves attribution faithfulness." />
</div>

This repository provides:

- **`reslrp`**, a small package: the LRP rules, a scoped `Patcher` that installs them on one model, and checks for
  porting LRP to new models (`zero_biases`, `check_conservation`, `trace_relevance`, `find_rule_sites`).
- **Model families**: timm and torchvision ViTs, and Qwen2.5-VL (both towers, image and prompt relevance).
- **LXT integration** (`reslrp.lxt`): the same rules for [LXT](https://github.com/rachtibat/LRP-eXplains-Transformers)'s
  `monkey_patch`.
- **Evals**: SRG faithfulness and ImageNet-S localization for ViTs and Qwen2.5-VL.
- **Notebooks**: porting LRP to a new model step by step, and ResLRP through LXT.
- **Agent skills** that walk you or your coding agent through porting, debugging and evaluating LRP, and using it with LXT.

## Install

```bash
# core: rules, Patcher, checks, ViT families
pip install "reslrp @ git+https://github.com/jim-berend/ResLRP.git"
# + Qwen2.5-VL (vlm), LXT (lxt), evals (eval), notebooks
pip install "reslrp[all] @ git+https://github.com/jim-berend/ResLRP.git"
```

Python ≥ 3.10. For development: `uv sync --all-extras`, then `uv run pytest` (CPU, ~1 min; `-m gpu` and
`-m notebook` add the Qwen2.5-VL-3B tests and the notebooks).

## Quick start

From a clone (the sample image is in `assets/`), with `uv sync --extra notebooks` for plotting:

```python
import timm
import torchvision.transforms.functional as TF
from PIL import Image

from reslrp import attribute, check_conservation, zero_biases
from reslrp.models import timm_vit
from reslrp.viz import plot_heatmaps

model = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=True).eval()
transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
image = Image.open("assets/springer.jpg").convert("RGB")
x = transform(image)[None]
target = model(x).argmax(-1).item()

relevance, logit = attribute(model, x, target, timm_vit.patch_map("reslrp"))  # (1, 3, 224, 224) relevance
plot_heatmaps(TF.center_crop(TF.resize(image, 248), 224), {"ResLRP": relevance})  # the crop the model sees

# the rules are complete: with biases zeroed, a conservative variant delivers the logit to the pixels
with zero_biases(model, additive=timm_vit.ADDITIVE):
    total, logit = check_conservation(model, x, target, timm_vit.patch_map("cp_reslrp"))
```

Methods: `reslrp`, `cp_reslrp`, `attn_lrp`, `cp_lrp` and `inputxgradient`; `gamma` sets the residual rule's strength
(0 is AttnLRP's plain sum; `gamma_vision` / `gamma_text` for Qwen2.5-VL). For Qwen2.5-VL, `reslrp.models.qwen2_5_vl.attribution_inputs` returns the pixels and the
prompt-token embeddings as inputs, so one backward pass gives an image heatmap and per-token prompt relevance
(`notebooks/02_reslrp_with_lxt.ipynb`).

## Patcher or LXT

`Patcher` installs the rules on one model inside a `with` block and restores it on exit, so you can patch, check and
compare rules in one process. LXT patches classes for the whole process; `reslrp.lxt` provides the maps:

```python
from lxt.efficient import monkey_patch
from torchvision.models import vision_transformer
import reslrp.lxt

monkey_patch(vision_transformer, reslrp.lxt.torchvision_vit("reslrp"))  # then: x * x.grad after backward()
```

## Evals

```bash
python -m reslrp.eval.vit --model timm/vit_base_patch16_224.augreg2_in21k_ft_in1k --n_samples 100 --out vit.json
python -m reslrp.eval.vlm --max_images 50 --out vlm.json   # Qwen2.5-VL-3B, forced-choice ImageNet-S
```

Both write one JSON with per-method means and per-sample scores. With the defaults (100 ImageNet-S images, seed 0)
on ViT-B/16 augreg2, ResLRP reaches `srg_logit` 2.09 and `mass_ratio_relu` 0.64 (share of positive relevance on the
object), against 0.59 and 0.32 for AttnLRP.

## Notebooks

- `notebooks/01_port_lrp_to_a_new_model.ipynb`: a ViT written out in 50 lines with real weights, the rules added
  one at a time with the conservation gap after each, a missing rule localized, ResLRP vs AttnLRP heatmaps.
- `notebooks/02_reslrp_with_lxt.ipynb`: torchvision ViT and Qwen2.5-VL-3B through LXT (GPU).

## Agent skills

`skills/` holds agent skills (`SKILL.md` format) for coding agents: `port-lrp-to-model`, `debug-conservation`,
`evaluate-attributions` and `explain-with-lxt`. Copy or symlink them into your agent's skill directory. `AGENTS.md` orients an agent in this repository.

## Contributing

We welcome contributions to ResLRP! Whether you're fixing a bug, adding a new feature, or improving the documentation, your help is appreciated.

If you'd like to contribute, please follow these steps:

1. Fork the repository on GitHub.
2. Create a new branch for your feature or bug fix (`git checkout -b feature/your-feature-name`).
3. Make your changes and commit them with a clear message.
4. Open a pull request to the main branch of the original repository.

For bug reports or feature requests, please use the GitHub Issues section. Before starting work on a major change, it's a good idea to open an issue first to discuss your plan.

## Acknowledgements

ResLRP builds on [LXT](https://github.com/rachtibat/LRP-eXplains-Transformers) (LRP eXplains Transformers),
the official implementation of [AttnLRP](https://arxiv.org/abs/2402.05602) (ICML 2024). Our rules are written in the
Gradient × Input form of LXT's efficient mode and follow its naming, and `reslrp.lxt` makes them available through
LXT's `monkey_patch`. Many thanks to the LXT authors.


## Citation

```bibtex
@article{berend2026reslrp,
  title={ResLRP: The Role of Residual Cancellation in Attribution Instability in Vision Transformers},
  author={Berend, Jim and Achtibat, Reduan and Sch{\"a}ffer, Daniel and Binder, Alexander and Samek, Wojciech and Lapuschkin, Sebastian and Dreyer, Maximilian},
  journal={arXiv preprint arXiv:2609.17152},
  year={2026}
}
```