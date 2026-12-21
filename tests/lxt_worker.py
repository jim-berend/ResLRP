"""Apply LXT patch maps in a fresh process (LXT patches classes process-wide), attribute, save the relevance.

    python -m tests.lxt_worker <family> <out.pt> <map> [<map> ...]

`family` is `tv_vit` (small torchvision ViT) or `qwen2_5_vl` (tiny Qwen2.5-VL). Each map is `native` (LXT's
own torchvision CP-LRP map) or `<method>:<input_rule>` (reslrp.lxt), applied in order.
"""

import importlib
import sys

import torch
from lxt.efficient import monkey_patch

from tests.toy import QWEN_ANSWER, TARGET, small_tv_vit, tiny_qwen2_5_vl, toy_input, unit_init


def tv_vit_relevance() -> torch.Tensor:
    model, x = unit_init(small_tv_vit()), toy_input().requires_grad_()
    model(x)[:, TARGET].sum().backward()
    return (x * x.grad).detach()


def qwen2_5_vl_relevance() -> torch.Tensor:
    from reslrp.models import qwen2_5_vl as qwen

    model, inputs = tiny_qwen2_5_vl()
    (pixels, embeddings), forward = qwen.attribution_inputs(model, inputs)
    pixels, embeddings = pixels.requires_grad_(), embeddings.requires_grad_()
    forward(model, pixels, embeddings)[0, -1, QWEN_ANSWER].backward()
    return torch.cat([(pixels * pixels.grad).flatten(), (embeddings * embeddings.grad).flatten()]).detach()


#: family -> (module LXT patches, reslrp.lxt map builder name, extra map kwargs, relevance of the toy model)
FAMILIES = {
    "tv_vit": ("torchvision.models.vision_transformer", "torchvision_vit", {}, tv_vit_relevance),
    "qwen2_5_vl": (
        "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl",
        "qwen2_5_vl",
        {"gamma_text": 1.0},
        qwen2_5_vl_relevance,
    ),
}


def lxt_map(family: str, spec: str) -> dict:
    if spec == "native":
        from lxt.efficient.models.vit_torch import cp_LRP

        return cp_LRP
    import reslrp.lxt

    _, builder, kwargs, _ = FAMILIES[family]
    method, input_rule = spec.split(":")
    return getattr(reslrp.lxt, builder)(method, input_rule=input_rule, **kwargs)


def main(family: str, out: str, *specs: str) -> None:
    module_name, _, _, relevance = FAMILIES[family]
    for spec in specs:
        monkey_patch(importlib.import_module(module_name), lxt_map(family, spec))
    torch.save(relevance(), out)


if __name__ == "__main__":
    main(*sys.argv[1:])
