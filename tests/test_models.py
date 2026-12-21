"""Model families: each `patch_map` keeps the forward, covers every rule site, and conserves (CP methods)."""

import pytest
import torch
from timm.models.vision_transformer import VisionTransformer as TimmViT
from torch import nn

from reslrp import Patcher, attribute, check_conservation, find_rule_sites, zero_biases
from reslrp.models import timm_vit, tv_vit
from tests.toy import small_tv_vit, unit_init

METHODS = ["inputxgradient", "attn_lrp", "cp_lrp", "reslrp", "cp_reslrp"]


def small_timm(**kw):
    return TimmViT(img_size=32, patch_size=8, embed_dim=32, depth=2, num_heads=2, num_classes=5, **kw)


FAMILIES = {
    "timm": (timm_vit, small_timm),
    # DINOv2-style: register tokens, LayerScale, q/k norm
    "timm_reg": (timm_vit, lambda: small_timm(reg_tokens=2, no_embed_class=True, init_values=0.1, qk_norm=True)),
    "timm_avgpool": (timm_vit, lambda: small_timm(global_pool="avg", class_token=False, fc_norm=True)),
    "torchvision": (tv_vit, small_tv_vit),
}


@pytest.fixture(params=list(FAMILIES))
def family(request):
    module, build = FAMILIES[request.param]
    model = unit_init(build())
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 32, 32))
    assert not torch.allclose(logits[0], logits[1], rtol=1e-2), "the logits must depend on the input"
    return module, model


@pytest.fixture
def image():
    return torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("method", METHODS)
def test_patched_forward_keeps_the_logits(family, image, method):
    module, model = family

    with torch.no_grad():
        expected = model(image)
        with Patcher(model, module.patch_map(method)):
            patched = model(image)
    torch.testing.assert_close(patched, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("method", METHODS[1:])
def test_patch_map_covers_every_rule_site(family, method):
    module, model = family
    sites = find_rule_sites(model, module.patch_map(method))
    assert {site.kind for site in sites} == {"norm", "act", "attn", "block"}
    assert [site.name for site in sites if not site.covered] == []


@pytest.mark.parametrize("input_rule", ["zplus", "gradient"])
@pytest.mark.parametrize("method", ["cp_lrp", "cp_reslrp"])
def test_cp_methods_conserve_with_zero_biases(family, image, method, input_rule):
    module, model = family
    with zero_biases(model, additive=module.ADDITIVE):
        relevance, logit = check_conservation(model, image, 3, module.patch_map(method, input_rule=input_rule))
    # atol: the gamma / z+ stabilizer (1e-6, as in zennit) leaves an absolute error ~1e-5 at this activation
    # scale, which matters when a logit is near 0; a missing rule leaves a gap of 3e-3 or more here
    torch.testing.assert_close(relevance, logit, rtol=1e-4, atol=1e-4)


def test_reslrp_at_gamma_zero_is_attnlrp_and_gamma_changes_the_map(family, image):
    module, model = family
    attn_lrp, _ = attribute(model, image, 3, module.patch_map("attn_lrp"))
    reslrp_0, _ = attribute(model, image, 3, module.patch_map("reslrp", gamma=0.0))
    reslrp_1, _ = attribute(model, image, 3, module.patch_map("reslrp"))
    assert torch.equal(reslrp_0, attn_lrp)
    assert (reslrp_1 - attn_lrp).norm() > 1e-2 * attn_lrp.norm()


@pytest.mark.parametrize("input_rule", ["zplus", "gradient"])
def test_attribution_runs_in_bfloat16(family, image, input_rule):
    module, model = family
    relevance, score = attribute(
        model.bfloat16(), image.bfloat16(), 3, module.patch_map("reslrp", input_rule=input_rule)
    )
    assert relevance.dtype == score.dtype == torch.bfloat16
    assert torch.isfinite(relevance).all()


def test_invalid_names_are_rejected():
    with pytest.raises(ValueError, match="method"):
        timm_vit.patch_map("lrp")
    with pytest.raises(ValueError, match="input_rule"):
        timm_vit.patch_map("inputxgradient", input_rule="zplsu")


def test_torchvision_attention_refuses_masks():
    mha = nn.MultiheadAttention(8, 2, batch_first=True)
    h = torch.randn(1, 3, 8)
    with Patcher(mha, tv_vit.patch_map("cp_lrp", input_rule="gradient")), pytest.raises(NotImplementedError):
        mha(h, h, h, attn_mask=torch.zeros(3, 3, dtype=torch.bool))
