r"""Evaluate attribution methods on a ViT classifier: SRG faithfulness and ImageNet-S localization.

    python -m reslrp.eval.vit --model timm/vit_base_patch16_224.augreg2_in21k_ft_in1k \
        --methods inputxgradient attn_lrp reslrp cp_reslrp --n_samples 100 --out vit_eval.json

`--model` is `timm/<name>` (any timm `VisionTransformer`) or a torchvision ViT name (`vit_b_16`, ...).
Each method explains the ground-truth class once per image; both metrics score that same attribution.
Writes one JSON with the resolved arguments, top-1 accuracy on the sample, and per-method means and
per-sample scores. Needs the `eval` extra.
"""

import argparse
import json
from collections.abc import Callable
from types import ModuleType

import timm
import torch
import torchvision
from einops import reduce
from torch import Tensor, nn

from reslrp.eval import imagenet_s, method_report, print_table
from reslrp.eval.localization import mass_ratio
from reslrp.eval.srg import srg
from reslrp.models import INPUT_RULES, METHODS, timm_vit, tv_vit
from reslrp.patcher import PatchMap, attribute

METRICS = ("srg_logit", "srg_prob", "mass_ratio_relu", "mass_ratio_abs")


def load_model(name: str) -> tuple[nn.Module, Callable, ModuleType, str]:
    """`(model, preprocess, family, checkpoint)` for `timm/<name>` or a torchvision model name (default weights)."""
    if name.startswith("timm/"):
        model = timm.create_model(name.removeprefix("timm/"), pretrained=True)
        preprocess = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
        return model.eval(), preprocess, timm_vit, name
    weights = torchvision.models.get_model_weights(name).DEFAULT
    model = torchvision.models.get_model(name, weights=weights)
    return model.eval(), weights.transforms(), tv_vit, f"torchvision/{name}.{weights.name}"


def evaluate(
    model: nn.Module,
    x: Tensor,
    labels: Tensor,
    masks: Tensor,
    methods: dict[str, PatchMap],
    grid: int = 14,
    steps: int = 20,
    fill: float = 0.0,
    batch_size: int = 32,
) -> dict[str, dict[str, list[float]]]:
    """Per-sample SRG and localization scores of each method, `{method: {metric: [score per sample]}}`.

    Scores do not depend on `batch_size` as long as the kernels are batch-invariant; on CUDA that needs TF32
    off (`main` turns it off), since cuDNN picks batch-dependent TF32 conv algorithms.
    """
    device = next(model.parameters()).device
    results = {}
    for name, patch_map in methods.items():
        scores = {metric: [] for metric in METRICS}
        for xb, yb, mb in zip(x.split(batch_size), labels.split(batch_size), masks.split(batch_size)):
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            relevance, _ = attribute(model, xb, lambda out, yb=yb: out.gather(1, yb[:, None])[:, 0], patch_map)
            faithfulness = srg(model, xb, relevance, yb, grid=grid, steps=steps, fill=fill, batch_size=batch_size)
            relevance_map = reduce(relevance, "b c h w -> b h w", "sum")
            batch_scores = {
                "srg_logit": faithfulness["srg_logit"],
                "srg_prob": faithfulness["srg_prob"],
                "mass_ratio_relu": mass_ratio(relevance_map, mb, "relu"),
                "mass_ratio_abs": mass_ratio(relevance_map, mb, "abs"),
            }
            for metric, values in batch_scores.items():
                scores[metric] += values.float().cpu().tolist()
        results[name] = scores
    return results


def main(args: argparse.Namespace) -> None:
    """Load model and samples, score every method, print a summary table and write the JSON report."""
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # batch-size invariant scores
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess, family, checkpoint = load_model(args.model)
    model = model.to(device)
    x, labels, masks = imagenet_s.load_samples(preprocess, args.n_samples, args.seed)
    with torch.no_grad():
        predictions = torch.cat([model(xb.to(device)).argmax(-1).cpu() for xb in x.split(args.batch_size)])

    methods = {m: family.patch_map(m, args.gamma, args.input_rule) for m in args.methods}
    results = evaluate(model, x, labels, masks, methods, args.grid, args.steps, args.fill, args.batch_size)

    report = {
        "args": vars(args),
        "resolved": {
            "checkpoint": checkpoint,
            "dataset": f"{imagenet_s.DATASET}@{imagenet_s.REVISION}",
            "device": device,
            "tf32": False,
        },
        "n_samples": len(labels),
        "top1_accuracy": (predictions == labels).float().mean().item(),
        "methods": method_report(results),
    }
    print(f"{checkpoint}: {len(labels)} samples, top-1 {report['top1_accuracy']:.3f}")
    print_table(report["methods"], METRICS)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments, with defaults for a quick run on one GPU."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model",
        default="timm/vit_base_patch16_224.augreg2_in21k_ft_in1k",
        help="timm/<name> or a torchvision ViT name",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["inputxgradient", *METHODS],
        choices=["inputxgradient", *METHODS],
        help="attribution methods to compare",
    )
    parser.add_argument("--gamma", type=float, default=None, help="residual gamma override (default: per method)")
    parser.add_argument("--input_rule", default="zplus", choices=INPUT_RULES, help="rule at the patch embedding")
    parser.add_argument("--n_samples", type=int, default=100, help="ImageNet-S validation images to score")
    parser.add_argument("--seed", type=int, default=0, help="seed of the sample order")
    parser.add_argument("--grid", type=int, default=14, help="SRG occlusion grid side (crop size must be divisible)")
    parser.add_argument("--steps", type=int, default=20, help="SRG occlusion steps")
    parser.add_argument("--fill", type=float, default=0.0, help="SRG occlusion value in normalized input space")
    parser.add_argument("--batch_size", type=int, default=32, help="images per attribution / occlusion batch")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    parser.add_argument("--out", default="vit_eval.json", help="output JSON path")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
