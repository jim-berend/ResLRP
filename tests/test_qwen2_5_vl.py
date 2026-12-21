"""Qwen2.5-VL: rules keep the forward, cover every site, conserve (CP) from logit to pixels + prompt tokens."""

import pytest
import torch

from reslrp import Patcher, attribute, check_conservation, find_rule_sites, zero_biases
from tests.toy import QWEN_ANSWER as ANSWER
from tests.toy import tiny_qwen2_5_vl

transformers = pytest.importorskip("transformers", reason="needs the vlm extra")
qwen = pytest.importorskip("reslrp.models.qwen2_5_vl")

METHODS = ["inputxgradient", "attn_lrp", "cp_lrp", "reslrp", "cp_reslrp"]


@pytest.fixture
def tiny():
    return tiny_qwen2_5_vl()


@pytest.mark.parametrize("method", METHODS)
def test_patched_forward_keeps_the_logits(tiny, method):
    model, inputs = tiny
    with torch.no_grad():
        expected = model(**inputs, use_cache=False).logits
        with Patcher(model, qwen.patch_map(method, gamma_text=1.0)):
            patched = model(**inputs, use_cache=False).logits
    assert torch.equal(patched, expected)


@pytest.mark.parametrize("method", METHODS[1:])
def test_patch_map_covers_every_rule_site(tiny, method):
    model, _ = tiny
    sites = find_rule_sites(model, qwen.patch_map(method))
    assert {site.kind for site in sites} == {"norm", "act", "attn", "block"}
    assert [site.name for site in sites if not site.covered] == []


@pytest.mark.parametrize("gammas", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], ids=["cp_lrp", "cp_reslrp", "cp_reslrp_all"])
@pytest.mark.parametrize("input_rule", ["zplus", "gradient"])
def test_cp_methods_conserve_from_logit_to_pixels_and_prompt(tiny, gammas, input_rule):
    model, inputs = tiny
    x, forward = qwen.attribution_inputs(model, inputs)
    patch_map = qwen.patch_map("cp_lrp", gamma_vision=gammas[0], gamma_text=gammas[1], input_rule=input_rule)
    with zero_biases(model, additive=qwen.ADDITIVE):
        relevance, logit = check_conservation(model, x, qwen.answer_target(ANSWER), patch_map, forward=forward)
    torch.testing.assert_close(relevance, logit, rtol=1e-4, atol=1e-4)


def test_reslrp_defaults_to_the_vision_tower_and_reduces_to_attnlrp(tiny):
    model, inputs = tiny
    x, forward = qwen.attribution_inputs(model, inputs)
    target = qwen.answer_target(ANSWER)

    def pixels(patch_map):
        return attribute(model, x, target, patch_map, forward=forward)[0][0]

    attn_lrp = pixels(qwen.patch_map("attn_lrp"))
    assert torch.equal(pixels(qwen.patch_map("reslrp", gamma_vision=0.0)), attn_lrp)
    assert torch.equal(pixels(qwen.patch_map("reslrp")), pixels(qwen.patch_map("reslrp", 1.0, 0.0)))
    assert (pixels(qwen.patch_map("reslrp")) - attn_lrp).norm() > 1e-2 * attn_lrp.norm()


@pytest.mark.parametrize("axis", ["columns", "rows"])
def test_patch_heatmap_inverts_the_image_processor(axis):
    # an image whose pixel value is its patch column (or row): after patchify + inversion each cell holds it again
    processor = transformers.Qwen2VLImageProcessor(min_pixels=56 * 56, max_pixels=56 * 56 * 4)
    cells = torch.arange(112).div(14, rounding_mode="floor").float()  # 8 patches along 112 pixels
    pattern = cells.repeat(56, 1) if axis == "columns" else cells[:, None].repeat(1, 56)  # 56x112 or 112x56 pixels
    image = (pattern / 7 * 255).round().to(torch.uint8).repeat(3, 1, 1)
    out = processor(images=[image], return_tensors="pt", do_normalize=False, do_rescale=False)
    rows = out["pixel_values"].float()
    heat = qwen.patch_heatmap(rows / rows.shape[-1], out["image_grid_thw"], spatial_merge_size=2)  # row means
    expected = (torch.arange(8) / 7 * 255).round()
    expected = expected.repeat(4, 1) if axis == "columns" else expected[:, None].repeat(1, 4)
    torch.testing.assert_close(heat, expected, atol=1.0, rtol=0)


def test_attribution_inputs_refuses_a_batch(tiny):
    model, inputs = tiny
    batch = {
        **inputs,
        "input_ids": inputs["input_ids"].repeat(2, 1),
        "attention_mask": inputs["attention_mask"].repeat(2, 1),
    }
    with pytest.raises(ValueError, match="one prompt"):
        qwen.attribution_inputs(model, batch)
