# AGENTS.md

`reslrp` applies LRP — AttnLRP, CP-LRP and ResLRP (an LRP-γ rule at every residual merge) — to transformers.
Rules are replacement forwards: after one ordinary `backward()` from the explained logit, `x * x.grad` is the
relevance of `x`.

## Map

- `src/reslrp/rules.py`: the rule functions (autograd functions in LXT's style, and forward patches).
- `src/reslrp/patcher.py`: scoped, per-instance patching and one-call attribution.
- `src/reslrp/checks.py`: the porting checks (zeroed biases, conservation, per-block trace, rule-site inventory).
- `src/reslrp/models/<family>.py`: one file per model family and its patch map; `models/__init__.py` resolves
  method names.
- `src/reslrp/lxt.py`: the same maps for LXT's `monkey_patch`.
- `src/reslrp/eval/`: SRG and ImageNet-S localization, CLIs `python -m reslrp.eval.vit|vlm`.

## Commands

```bash
uv sync --all-extras
uv run pytest                  # CPU suite, tiny random-init models
uv run pytest -m gpu           # Qwen2.5-VL-3B on a GPU (downloads the checkpoint)
uv run pytest -m notebook      # executes the notebooks
```

## Skills

Read the matching skill in `skills/` before the task:

- **porting** LRP to a new model or architecture → `skills/port-lrp-to-model/SKILL.md`
- **conservation** gap, wrong-looking heatmap after a port → `skills/debug-conservation/SKILL.md`
- **evaluating** or comparing attributions (SRG, localization) → `skills/evaluate-attributions/SKILL.md`
- **LXT** usage or a new LXT map → `skills/explain-with-lxt/SKILL.md`

## Conventions

- A model family is one file read top to bottom: transcribed stock forwards with the rule calls inserted, so the
  patched model computes the stock logits (tests assert it, bit-exact where the kernels allow).
- Correctness is shown by property tests: exact forward, full rule-site coverage, conservation of the CP variants
  with zeroed biases, and ResLRP at γ=0 equal to AttnLRP.
- Shapes are einops strings; Python ≥ 3.10; core depends on torch, einops, timm and torchvision, everything else is
  an extra imported where it is used.
