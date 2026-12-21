import math

import pytest
import torch

transformers = pytest.importorskip("transformers", reason="needs the vlm extra")
vlm = pytest.importorskip("reslrp.eval.vlm")
from reslrp.models import qwen2_5_vl as qwen
from tests.toy import QWEN_ANSWER, tiny_qwen2_5_vl


class LetterTokenizer:
    """Single letters are one token, except 'B'; two-letter codes are two tokens."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text] if text != "B" else [66, 66]


def test_codes_are_single_distinct_tokens():
    codes = vlm.class_codes([5, 2, 9], LetterTokenizer())
    assert codes == {5: ("A", 65), 2: ("C", 67), 9: ("D", 68)}


def test_candidate_classes_have_enough_images_and_are_seeded():
    labels = [0] * 12 + [1] * 3 + [2] * 10 + [3] * 11 + [4] * 10
    picked = vlm.candidate_classes(labels, n_classes=3, n_per_class=10, seed=0)
    assert len(picked) == 3 and 1 not in picked and len(set(picked)) == 3
    assert picked == vlm.candidate_classes(labels, n_classes=3, n_per_class=10, seed=0)


def test_selection_keeps_the_first_correct_images_and_drops_short_classes():
    by_class = {7: [0, 1, 2, 3], 9: [4, 5, 6]}
    predictions = {0: 1, 1: 0, 2: 1, 3: 1, 4: 2, 5: 0, 6: 0}  # image -> predicted token
    picked = vlm.select_samples(predictions.get, by_class, {7: ("A", 1), 9: ("C", 2)}, n_per_class=2)
    assert [(s["idx"], s["cls"]) for s in picked] == [(0, 7), (2, 7)]  # class 9 has one hit only: dropped


def test_pixel_heatmap_inverts_the_image_processor():
    # pixel value = its column index (0..55): after patchify + inversion every pixel holds its column again
    processor = transformers.Qwen2VLImageProcessor(min_pixels=56 * 56, max_pixels=56 * 56)
    image = torch.arange(56).repeat(56, 1).to(torch.uint8).repeat(3, 1, 1)
    out = processor(images=[image], return_tensors="pt", do_normalize=False, do_rescale=False)
    config = transformers.Qwen2_5_VLConfig().vision_config  # patch 14, temporal 2, merge 2
    pixels = qwen.pixel_heatmap(out["pixel_values"].float(), out["image_grid_thw"], config)
    torch.testing.assert_close(pixels, torch.arange(56).float().repeat(56, 1) * 6)  # 3 channels x 2 frames


def test_vlm_srg_flips_sign_with_the_relevance():
    model, inputs = tiny_qwen2_5_vl()
    rows = torch.randn(inputs["pixel_values"].shape[0], generator=torch.Generator().manual_seed(0))
    pos = vlm.vlm_srg(model, inputs, rows, QWEN_ANSWER, steps=4, fill=torch.tensor(0.0))["srg_logit"]
    neg = vlm.vlm_srg(model, inputs, -rows, QWEN_ANSWER, steps=4, fill=torch.tensor(0.0))["srg_logit"]
    assert pos == pytest.approx(-neg, rel=1e-5)


def test_score_image_returns_every_metric():
    model, inputs = tiny_qwen2_5_vl()
    mask = torch.zeros(16, 16, dtype=torch.bool)  # 8x8 patches of 2 px
    mask[4:12, 4:12] = True
    methods = {m: qwen.patch_map(m) for m in ("inputxgradient", "reslrp")}
    scores = vlm.score_image(model, inputs, QWEN_ANSWER, mask, methods, fill=torch.tensor(0.0), steps=4)
    for method in methods:
        assert set(scores[method]) == set(vlm.METRICS)
        assert all(math.isfinite(v) for v in scores[method].values())
