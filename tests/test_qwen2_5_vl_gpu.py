"""Qwen2.5-VL-3B on a real image and question (GPU, checkpoint download; opt in with `-m gpu`)."""

from pathlib import Path

import pytest
import torch
from PIL import Image

from reslrp import Patcher, check_conservation, find_rule_sites, zero_biases

transformers = pytest.importorskip("transformers", reason="needs the vlm extra")
qwen = pytest.importorskip("reslrp.models.qwen2_5_vl")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]
CHECKPOINT, REVISION = "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"
IMAGE = Path(__file__).parents[1] / "assets" / "springer.jpg"


@pytest.fixture(scope="module")
def vlm():
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    processor = transformers.AutoProcessor.from_pretrained(CHECKPOINT, revision=REVISION)
    model = (
        transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
            CHECKPOINT, revision=REVISION, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .to("cuda")
        .eval()
    )
    model.requires_grad_(False)
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What animal is this? One word."}]}
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    size = {"shortest_edge": 56 * 56, "longest_edge": 448 * 448}  # image area in pixels
    inputs = processor(text=[prompt], images=[Image.open(IMAGE).convert("RGB")], size=size, return_tensors="pt")
    inputs = inputs.to("cuda")
    with torch.no_grad():
        answer = model(**inputs, use_cache=False).logits[0, -1].argmax().item()
    return model, inputs, answer


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("method", ["inputxgradient", "attn_lrp", "cp_lrp", "reslrp", "cp_reslrp"])
def test_patched_forward_is_bit_exact_in_bf16(vlm, attn, method):
    model, inputs, _ = vlm
    model.set_attn_implementation(attn)
    try:
        with torch.no_grad():
            expected = model(**inputs, use_cache=False).logits
            with Patcher(model, qwen.patch_map(method, gamma_text=1.0)):
                patched = model(**inputs, use_cache=False).logits
    finally:
        model.set_attn_implementation("eager")
    assert torch.equal(patched, expected)


def test_patch_map_covers_every_rule_site(vlm):
    model, _, _ = vlm
    assert [site.name for site in find_rule_sites(model, qwen.patch_map("reslrp")) if not site.covered] == []


@pytest.mark.parametrize("method", ["cp_lrp", "cp_reslrp"])
def test_cp_methods_conserve_in_fp32(vlm, method):
    model, inputs, answer = vlm
    model.float()  # bf16 -> fp32 -> bf16 round-trips exactly
    try:
        x, forward = qwen.attribution_inputs(model, inputs)
        with zero_biases(model, additive=qwen.ADDITIVE):
            relevance, logit = check_conservation(
                model, x, qwen.answer_target(answer), qwen.patch_map(method, gamma_text=1.0), forward=forward
            )
    finally:
        model.to(torch.bfloat16)
    torch.testing.assert_close(relevance, logit, rtol=1e-3, atol=1e-3)
