"""reslrp.lxt: the same rules installed through LXT's class-level monkey_patch give the Patcher's relevance."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from reslrp import attribute
from reslrp.models import tv_vit
from tests.toy import QWEN_ANSWER, TARGET, small_tv_vit, tiny_qwen2_5_vl, toy_input, unit_init

pytest.importorskip("lxt", reason="needs the lxt extra")
ROOT = Path(__file__).parents[1]


def run_worker(tmp_path, *specs, family="tv_vit"):
    out = tmp_path / "relevance.pt"
    proc = subprocess.run(
        [sys.executable, "-m", "tests.lxt_worker", family, str(out), *specs],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return (torch.load(out) if proc.returncode == 0 else None), proc.stderr


def patcher_relevance(method, input_rule="zplus"):
    return attribute(unit_init(small_tv_vit()), toy_input(), TARGET, tv_vit.patch_map(method, input_rule=input_rule))[0]


@pytest.mark.parametrize(
    "method,input_rule",
    [("reslrp", "zplus"), ("cp_reslrp", "zplus"), ("attn_lrp", "zplus"), ("cp_lrp", "zplus"), ("reslrp", "gradient")],
)
def test_lxt_map_matches_patcher(tmp_path, method, input_rule):
    relevance, stderr = run_worker(tmp_path, f"{method}:{input_rule}")
    assert relevance is not None, stderr
    torch.testing.assert_close(relevance, patcher_relevance(method, input_rule), rtol=1e-5, atol=1e-9)


def test_cp_lrp_matches_lxt_native_map(tmp_path):
    # LXT's own CP-LRP for torchvision ViT (stop-gradient on the MHA query / key inputs, plain-gradient input layer)
    native, stderr = run_worker(tmp_path, "native")
    assert native is not None, stderr
    torch.testing.assert_close(patcher_relevance("cp_lrp", input_rule="gradient"), native, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("first", ["native", "attn_lrp:gradient"], ids=["after_lxt_map", "after_reslrp_map"])
def test_refuses_to_patch_over_an_existing_lxt_patch(tmp_path, first):
    relevance, stderr = run_worker(tmp_path, first, "reslrp:zplus")
    assert relevance is None
    assert "already patched" in stderr and "fresh process" in stderr


def test_refuses_to_patch_over_an_own_map():
    # own rule functions come from neither lxt nor reslrp: the kept original_forward marks the class as patched
    from reslrp.lxt import to_lxt

    # local class, so the class-level patch stays inside this test; it inherits nn.Identity's forward, because
    # LXT's patch_method skips (with a warning) a rule defined in the same module as the forward it replaces
    class Toy(torch.nn.Identity):
        pass

    def double(self, x):
        return 2 * x

    def triple(self, x):
        return 3 * x

    assert to_lxt({Toy: double})[Toy](Toy)
    assert to_lxt({Toy: double})[Toy](Toy)  # the identical rule again: a no-op
    with pytest.raises(RuntimeError, match="already patched"):
        to_lxt({Toy: triple})[Toy](Toy)
    assert Toy()(torch.ones(1)).item() == 2


@pytest.mark.parametrize("method", ["reslrp", "cp_lrp"])
def test_qwen2_5_vl_lxt_map_matches_patcher(tmp_path, method):
    qwen = pytest.importorskip("reslrp.models.qwen2_5_vl")
    relevance, stderr = run_worker(tmp_path, f"{method}:zplus", family="qwen2_5_vl")
    assert relevance is not None, stderr
    model, inputs = tiny_qwen2_5_vl()
    x, forward = qwen.attribution_inputs(model, inputs)
    patch_map = qwen.patch_map(method, gamma_text=1.0)
    (r_pixels, r_text), _ = attribute(model, x, qwen.answer_target(QWEN_ANSWER), patch_map, forward=forward)
    torch.testing.assert_close(relevance, torch.cat([r_pixels.flatten(), r_text.flatten()]), rtol=1e-5, atol=1e-9)


def test_maps_of_two_families_share_identical_class_patches():
    # torchvision ViT and Qwen2.5-VL both patch nn.GELU with the same rule: allowed, a different rule is not
    pytest.importorskip("reslrp.models.qwen2_5_vl")
    script = (
        "from lxt.efficient import monkey_patch\n"
        "from torchvision.models import vision_transformer\n"
        "from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl\n"
        "import reslrp.lxt\n"
        "monkey_patch(vision_transformer, reslrp.lxt.torchvision_vit('reslrp'))\n"
        "monkey_patch(modeling_qwen2_5_vl, reslrp.lxt.qwen2_5_vl('reslrp'))\n"
        "print('ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0 and "ok" in proc.stdout, proc.stderr
