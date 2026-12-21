import math

import pytest
import timm
import torch
from einops import rearrange
from torch import nn
from torchvision.transforms.functional import to_pil_image

from reslrp.eval import finite_or_none
from reslrp.eval.imagenet_s import decode_ids, label_to_mask_id, mask_transform
from reslrp.eval.localization import mass_ratio
from reslrp.eval.srg import srg
from reslrp.eval.vit import METRICS, evaluate
from reslrp.models import tv_vit
from tests.toy import small_tv_vit, toy_input, unit_init


def test_mass_ratio_matches_worked_example():
    relevance = torch.tensor([[[1.0, 2.0], [3.0, -4.0]]])
    mask = torch.tensor([[[True, False], [False, False]]])
    assert mass_ratio(relevance, mask, "relu").item() == pytest.approx(1 / 6)  # negatives dropped
    assert mass_ratio(relevance, mask, "abs").item() == pytest.approx(1 / 10)  # negatives count as mass


def test_mass_ratio_is_nan_for_an_empty_mask():
    assert math.isnan(mass_ratio(torch.ones(1, 2, 2), torch.zeros(1, 2, 2, dtype=torch.bool), "relu").item())


class CellSum(nn.Module):
    """Linear 'classifier': logit 0 is the sum of the input, so occluding a cell (with 0) removes its value."""

    def forward(self, x):
        return torch.stack([x.sum((1, 2, 3)), torch.zeros(x.shape[0])], dim=1)


def test_srg_matches_worked_example():
    # 2x2 grid of 1-pixel cells with values 4, 3, 2, 1; the attribution ranks them exactly.
    # MoRF logits after removing 0..4 cells: 10, 6, 3, 1, 0 -> trapezoid area 15
    # LeRF logits: 10, 9, 7, 4, 0 -> area 25; SRG = (25 - 15) / 5 = 2
    x = rearrange(torch.tensor([[4.0, 3.0], [2.0, 1.0]]), "h w -> 1 1 h w")
    out = srg(CellSum(), x, x.clone(), torch.tensor([0]), grid=2, steps=4, fill=0.0)
    assert out["srg_logit"].item() == pytest.approx(2.0)


def test_srg_flips_sign_with_the_attribution():
    x = torch.randn(3, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    r = torch.randn(3, 3, 8, 8, generator=torch.Generator().manual_seed(1))
    model, target = CellSum(), torch.zeros(3, dtype=torch.long)
    pos = srg(model, x, r, target, grid=4, steps=4)["srg_logit"]
    neg = srg(model, x, -r, target, grid=4, steps=4)["srg_logit"]
    torch.testing.assert_close(pos, -neg)


def test_imagenet_s_label_map():
    mapped = [label for label in range(1000) if label_to_mask_id(label) is not None]
    assert len(mapped) == 924  # 76 ImageNet-1k classes are not in ImageNet-S-919
    assert label_to_mask_id(0) == 1  # tench, n01440764, first ImageNet-S wnid alphabetically


def test_decode_ids_reads_red_plus_256_green():
    rgb = torch.tensor([[[5]], [[2]], [[9]]], dtype=torch.uint8)  # (3, 1, 1): R=5, G=2, B ignored
    assert decode_ids(rgb).item() == 5 + 2 * 256


def test_evaluate_scores_every_method():
    model, x = unit_init(small_tv_vit()), toy_input(batch=3)
    masks = torch.zeros(3, 32, 32, dtype=torch.bool)
    masks[:, 8:24, 8:24] = True
    methods = {m: tv_vit.patch_map(m) for m in ("inputxgradient", "reslrp")}
    result = evaluate(model, x, torch.tensor([0, 1, 2]), masks, methods, grid=4, steps=4)
    for method in methods:
        for metric in METRICS:
            assert len(result[method][metric]) == 3
            assert all(math.isfinite(v) for v in result[method][metric])


def label_map(width, height):
    """RGB label map whose id (R + 256 G) is the column index, so geometry can be read off the ids."""
    ids = torch.arange(width).repeat(height, 1)
    return to_pil_image(torch.stack([ids % 256, ids // 256, torch.zeros_like(ids)]).to(torch.uint8))


def test_mask_transform_follows_a_squash_resize():
    # squash: the whole 20-wide image is resized to 8 columns (NEAREST samples column centres 1.25, 3.75, ...)
    squash = timm.data.create_transform(input_size=(3, 8, 8), crop_mode="squash", crop_pct=1.0)
    ids = mask_transform(squash)(label_map(20, 10))
    assert ids.shape == (8, 8) and ids[0, 0] == 1 and ids[0, -1] == 18


def test_mask_transform_follows_resize_and_center_crop():
    # shorter side 10 -> 9 (width 18), center crop 8 of 18 columns: only the middle columns 5..12 remain
    center = timm.data.create_transform(input_size=(3, 8, 8), crop_mode="center", crop_pct=8 / 9)
    ids = mask_transform(center)(label_map(20, 10))
    assert ids.shape == (8, 8) and ids[0, 0] >= 5 and ids[0, -1] <= 14


def test_evaluate_does_not_depend_on_batch_size():
    model, x = unit_init(small_tv_vit()), toy_input(batch=3)
    masks = torch.ones(3, 32, 32, dtype=torch.bool)
    methods = {"reslrp": tv_vit.patch_map("reslrp")}
    whole = evaluate(model, x, torch.tensor([0, 1, 2]), masks, methods, grid=4, steps=4, batch_size=3)
    single = evaluate(model, x, torch.tensor([0, 1, 2]), masks, methods, grid=4, steps=4, batch_size=1)
    for metric in METRICS:
        assert whole["reslrp"][metric] == pytest.approx(single["reslrp"][metric], rel=1e-5, abs=1e-6)


def test_report_values_are_valid_json():
    assert finite_or_none([1.0, math.nan, math.inf]) == [1.0, None, None]
