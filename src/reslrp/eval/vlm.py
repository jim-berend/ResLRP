"""Evaluate attribution methods on Qwen2.5-VL as a forced-choice ImageNet-S classifier: SRG and localization.

    python -m reslrp.eval.vlm --methods inputxgradient attn_lrp reslrp --out vlm_eval.json

A VLM has no class logits, so classification becomes a one-token answer: each of `n_classes` ImageNet-S classes
gets a code that is exactly one token (`A`, `C`, ...), the prompt lists `code = class name`, and the first
generated token is the prediction. Per class, the first `n_per_class` images the model codes correctly are
scored (a class with fewer is dropped). Each method explains the code token's logit at the last prompt position:

- SRG: occlude vision patches (one `pixel_values` row each) with gray, most- vs least-relevant first, and track
  the code logit; `srg_logit = (AUC_LeRF - AUC_MoRF) / (steps + 1)`.
- Localization: relevance mass inside the target-class mask, at the pixels of the processed image (the mask is
  resized to it with NEAREST, as in the ViT eval).

Classes, codes, prompt, selection and SRG follow the published protocol of the ResLRP experiments. Two details
differ slightly: gray is the exact normalized 0.5 (the experiments averaged bf16-rounded bounds), and the published
localization upsampled the map to the mask instead (scores differ by < 0.005). Relevance is computed in the model's
bf16, as published; pixel-level maps of the LRP methods are sensitive to bf16 rounding, so single-image scores
vary between implementations while means agree. Writes one JSON with the resolved arguments, the selection and
per-method means and per-sample scores. Needs the `vlm` and `eval` extras and a GPU.
"""

import argparse
import json
import string
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from einops import reduce, repeat
from torch import Tensor, nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import pil_to_tensor, resize

from reslrp.eval import imagenet_s, method_report, print_table
from reslrp.eval.localization import mass_ratio
from reslrp.eval.srg import gain, occlusion_masks
from reslrp.models import INPUT_RULES, METHODS
from reslrp.patcher import PatchMap, attribute

try:
    from reslrp.models import qwen2_5_vl as qwen
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("the VLM eval needs the vlm and eval extras: pip install 'reslrp[vlm,eval]'") from e

METRICS = ("srg_logit", "mass_ratio_relu", "mass_ratio_abs")
PROMPT = "Identify the main object in the image.\nUse ONLY the code from the list below — output the code and nothing else.\n\n"

# ---- protocol: classes, codes, prompt, selection ----


def candidate_classes(labels: Sequence[int], n_classes: int, n_per_class: int, seed: int) -> list[int]:
    """The first `n_classes` label ids, in a seeded shuffle, that have at least `n_per_class` images."""
    counts = Counter(labels)
    class_ids = sorted(counts)
    np.random.RandomState(seed).shuffle(class_ids)  # the shuffle the published selection was drawn with
    picked = [c for c in class_ids if counts[c] >= n_per_class][:n_classes]
    if len(picked) < n_classes:
        raise ValueError(f"only {len(picked)} classes have {n_per_class} images; asked for {n_classes}")
    return picked


def code_candidates() -> Iterator[str]:
    """`A`..`Z`, then `AA`..`ZZ`."""
    yield from string.ascii_uppercase
    for first in string.ascii_uppercase:
        yield from (first + second for second in string.ascii_uppercase)


def class_codes(classes: Sequence[int], tokenizer: Any) -> dict[int, tuple[str, int]]:
    """`{class: (code, token id)}`: each class, in order, gets the next code that is exactly one unused token."""
    codes, used, candidates = {}, set(), code_candidates()
    for cls in classes:
        for code in candidates:
            ids = tokenizer.encode(code, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in used:
                codes[cls] = (code, ids[0])
                used.add(ids[0])
                break
        else:
            raise ValueError(f"ran out of single-token codes after {len(codes)} of {len(classes)} classes")
    return codes


def forced_choice_prompt(processor: Any, codes: Mapping[int, tuple[str, int]], names: Sequence[str]) -> str:
    """One user turn: the image, the instruction and the `code = class name` lines, through the chat template."""
    lines = "\n".join(f"{code} = {names[cls]}" for cls, (code, _) in codes.items())
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT + lines}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


def select_samples(
    predict: Callable[[int], int],
    by_class: Mapping[int, Sequence[int]],
    codes: Mapping[int, tuple[str, int]],
    n_per_class: int,
    max_images: int | None = None,
) -> list[dict]:
    """Per class (in `codes` order), the first `n_per_class` images whose predicted token is the class code.

    `predict(idx)` is the model's greedy first token on dataset image `idx`. A class short of `n_per_class` is
    dropped, not replaced: the prompt lists a fixed set of classes.
    """
    selected = []
    for cls, (code, token_id) in codes.items():
        hits = []
        for idx in by_class[cls]:
            if predict(idx) == token_id:
                hits.append({"idx": idx, "cls": cls, "code": code, "token_id": token_id})
                if len(hits) == n_per_class:
                    break
        if len(hits) == n_per_class:
            selected += hits
        if max_images and len(selected) >= max_images:
            return selected[:max_images]
    return selected


def target_mask(mask_image: Any, label: int, size: tuple[int, int]) -> Tensor:
    """The `label` class region of an ImageNet-S label map (PIL), resized (NEAREST) to the processed image `size`."""
    ids = imagenet_s.decode_ids(pil_to_tensor(resize(mask_image.convert("RGB"), list(size), InterpolationMode.NEAREST)))
    mask_id = imagenet_s.label_to_mask_id(label)
    return ids == mask_id if mask_id is not None else torch.zeros(size, dtype=torch.bool)


# ---- metrics ----


@torch.no_grad()
def vlm_srg(
    model: nn.Module, inputs: dict, row_scores: Tensor, token_id: int, steps: int, fill: Tensor, batch_size: int = 16
) -> dict[str, Tensor | float]:
    """SRG over vision patches: occlude `pixel_values` rows most- / least-relevant first, track `token_id`'s logit.

    `row_scores` `(rows,)` is the relevance per patch row; `fill` replaces an occluded row (broadcast to it).
    Occlusion variants run in batches of `batch_size` (the prompt is repeated along the batch).
    """
    pixels = inputs["pixel_values"]
    variants = list(occlusion_masks(row_scores[None].to(pixels.device), steps).flatten(0, 1)[:, 0])  # MoRF, LeRF
    fill, logits = fill.to(pixels), []
    for i in range(0, len(variants), batch_size):
        chunk = variants[i : i + batch_size]
        batch = {k: repeat(v, "b ... -> (r b) ...", r=len(chunk)) for k, v in inputs.items() if k != "pixel_values"}
        batch["pixel_values"] = torch.cat([torch.where(occluded[:, None], fill, pixels) for occluded in chunk])
        out = model(**batch, use_cache=False, logits_to_keep=1).logits
        logits.append(out[:, -1, token_id].float().cpu())
    logit_morf, logit_lerf = torch.cat(logits).split(steps + 1)
    return {"srg_logit": gain(logit_morf, logit_lerf).item(), "logit_morf": logit_morf, "logit_lerf": logit_lerf}


def score_image(
    model: nn.Module,
    inputs: dict,
    token_id: int,
    mask: Tensor,
    methods: dict[str, PatchMap],
    fill: Tensor,
    steps: int = 20,
    batch_size: int = 16,
) -> dict[str, dict[str, float]]:
    """`{method: {metric: score}}` for one processed image and its `(h, w)` target mask at processed resolution.

    `fill` is the occlusion value of one `pixel_values` row (gray: :func:`reslrp.models.qwen2_5_vl.gray_pixels`).
    """
    x, forward = qwen.attribution_inputs(model, inputs)
    scores = {}
    for name, patch_map in methods.items():
        (pixel_relevance, _), _ = attribute(model, x, qwen.answer_target(token_id), patch_map, forward=forward)
        heat = qwen.pixel_heatmap(pixel_relevance, inputs["image_grid_thw"], model.config.vision_config)[None]
        rows = reduce(pixel_relevance.float(), "1 n f -> n", "sum")
        scores[name] = {
            "srg_logit": vlm_srg(model, inputs, rows, token_id, steps, fill, batch_size)["srg_logit"],
            "mass_ratio_relu": mass_ratio(heat, mask[None].to(heat.device), "relu").item(),
            "mass_ratio_abs": mass_ratio(heat, mask[None].to(heat.device), "abs").item(),
        }
    return scores


def evaluate(
    model: nn.Module,
    samples: list[dict],
    load: Callable[[dict], tuple[dict, Tensor]],
    methods: dict[str, PatchMap],
    fill: Tensor,
    steps: int = 20,
    batch_size: int = 16,
) -> dict[str, dict[str, list[float]]]:
    """Per-sample scores `{method: {metric: [score per sample]}}`; `load(sample)` gives `(inputs, mask)`."""
    results = {m: {metric: [] for metric in METRICS} for m in methods}
    for n, sample in enumerate(samples):
        inputs, mask = load(sample)
        for m, scores in score_image(model, inputs, sample["token_id"], mask, methods, fill, steps, batch_size).items():
            for metric, value in scores.items():
                results[m][metric].append(value)
        print(f"\r{n + 1}/{len(samples)} images", end="", flush=True)
    print()
    return results


# ---- command line ----


def main(args: argparse.Namespace) -> None:
    """Build the protocol, select samples, score every method, print a summary and write the JSON report."""
    import transformers
    from torchvision.models import ResNet50_Weights

    try:
        from datasets import load_dataset
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError("the VLM eval needs the eval extra: pip install 'reslrp[vlm,eval]'") from e

    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = transformers.AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, attn_implementation=args.attn
    )
    model = model.to(device).eval().requires_grad_(False)
    vision, size = model.config.vision_config, {"shortest_edge": args.min_pixels, "longest_edge": args.max_pixels}

    ds = load_dataset(imagenet_s.DATASET, revision=imagenet_s.REVISION, split="validation")
    labels = ds["label"]
    classes = candidate_classes(labels, args.n_classes, args.n_per_class, args.class_seed)
    codes = class_codes(classes, processor.tokenizer)
    prompt = forced_choice_prompt(processor, codes, ResNet50_Weights.IMAGENET1K_V2.meta["categories"])

    def process(idx: int) -> dict:
        image = ds[idx]["image"].convert("RGB")
        return processor(text=[prompt], images=[image], size=size, return_tensors="pt").to(device)

    def predict(idx: int) -> int:
        with torch.no_grad():
            return model(**process(idx), use_cache=False, logits_to_keep=1).logits[0, -1].argmax().item()

    def load(sample: dict) -> tuple[dict, Tensor]:
        inputs = process(sample["idx"])
        _, grid_h, grid_w = inputs["image_grid_thw"][0].tolist()
        shape = (grid_h * vision.patch_size, grid_w * vision.patch_size)
        return inputs, target_mask(ds[sample["idx"]]["mask"], sample["cls"], shape)

    by_class = {c: [i for i, label in enumerate(labels) if label == c] for c in classes}
    samples = select_samples(predict, by_class, codes, args.n_per_class, args.max_images)
    methods = {m: qwen.patch_map(m, gamma_text=args.gamma_text, input_rule=args.input_rule) for m in args.methods}
    fill = qwen.gray_pixels(processor.image_processor, vision)
    results = evaluate(model, samples, load, methods, fill, args.steps, args.batch_size)

    report = {
        "args": vars(args),
        "resolved": {"dataset": f"{imagenet_s.DATASET}@{imagenet_s.REVISION}", "device": device, "tf32": False},
        "prompt": prompt,
        "n_samples": len(samples),
        "samples": samples,
        "methods": method_report(results),
    }
    print(f"{args.model}: {len(samples)} correctly coded images from {len(classes)} classes")
    print_table(report["methods"], METRICS)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments; defaults reproduce the published forced-choice protocol."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="Qwen2.5-VL checkpoint")
    parser.add_argument("--revision", default="66285546d2b821cf421d4f5eb2576359d3770cd3", help="checkpoint revision")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["inputxgradient", "attn_lrp", "reslrp"],
        choices=["inputxgradient", *METHODS],
        help="attribution methods to compare",
    )
    parser.add_argument("--gamma_text", type=float, default=0.0, help="residual gamma in the language model")
    parser.add_argument("--input_rule", default="zplus", choices=INPUT_RULES, help="rule at the patch embedding")
    parser.add_argument("--n_classes", type=int, default=50, help="classes in the forced-choice prompt")
    parser.add_argument("--n_per_class", type=int, default=10, help="correctly coded images scored per class")
    parser.add_argument("--class_seed", type=int, default=754068, help="seed of the class shuffle")
    parser.add_argument("--max_images", type=int, default=None, help="stop after this many images (quick runs)")
    parser.add_argument("--min_pixels", type=int, default=56 * 56, help="smallest processed image area")
    parser.add_argument("--max_pixels", type=int, default=512 * 512, help="largest processed image area")
    parser.add_argument(
        "--attn", default="eager", choices=["eager", "sdpa"], help="attention kernel (eager: as published)"
    )
    parser.add_argument("--steps", type=int, default=20, help="SRG occlusion steps")
    parser.add_argument("--batch_size", type=int, default=16, help="occlusion variants per forward")
    parser.add_argument("--seed", type=int, default=0, help="torch seed")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    parser.add_argument("--out", default="vlm_eval.json", help="output JSON path")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
