"""A toy pre-norm ViT (random init, CPU-sized) and its LRP patch maps, shared by the tests."""

import torch
from einops import einsum, rearrange, repeat
from torch import nn
from torchvision.models.vision_transformer import VisionTransformer

from reslrp.rules import attention_qkv_rule, layer_norm_forward, non_linear_forward, residual_gamma

ADDITIVE = ("pos_embed", "cls_token")  # additive parameters besides biases


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        q, k, v = rearrange(self.qkv(x), "b n (three h d) -> three b h n d", three=3, h=self.heads)
        attn = (einsum(q, k, "b h i d, b h j d -> b h i j") * q.shape[-1] ** -0.5).softmax(dim=-1)
        return self.proj(rearrange(einsum(attn, v, "b h i j, b h j d -> b h i d"), "b h n d -> b n (h d)"))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ToyViT(nn.Module):
    def __init__(self, image_size=16, patch=4, dim=32, depth=2, heads=4, classes=5):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, (image_size // patch) ** 2 + 1, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, classes)

    def forward(self, img):
        x = rearrange(self.patch_embed(img), "b d h w -> b (h w) d")
        x = torch.cat([repeat(self.cls_token, "1 1 d -> b 1 d", b=x.shape[0]), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])


# ---- LRP patch maps for the toy model ----


def attention_forward(cp: bool):
    def forward(self, x):
        q, k, v = rearrange(self.qkv(x), "b n (three h d) -> three b h n d", three=3, h=self.heads)
        q, k, v = attention_qkv_rule(q, k, v, cp)
        attn = (einsum(q, k, "b h i d, b h j d -> b h i j") * q.shape[-1] ** -0.5).softmax(dim=-1)
        return self.proj(rearrange(einsum(attn, v, "b h i j, b h j d -> b h i d"), "b h n d -> b n (h d)"))

    return forward


def block_forward(gamma: float):
    def forward(self, x):
        x = residual_gamma(x, self.attn(self.norm1(x)), gamma)
        return residual_gamma(x, self.mlp(self.norm2(x)), gamma)

    return forward


def toy_map(cp: bool, gamma: float) -> dict:
    return {
        nn.LayerNorm: layer_norm_forward,
        nn.GELU: non_linear_forward,
        Attention: attention_forward(cp),
        Block: block_forward(gamma),
    }


# ---- small real-architecture models (random init) ----


def small_tv_vit() -> nn.Module:
    return VisionTransformer(
        image_size=32, patch_size=8, num_layers=2, num_heads=2, hidden_dim=32, mlp_dim=64, num_classes=5
    )


def unit_init(model: nn.Module, seed: int = 0) -> nn.Module:
    """Unit-scale weights and non-trivial biases (torchvision zero-inits its head), in eval mode."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.1 if p.dim() == 1 else p[0].numel() ** -0.5)
    return model.eval()


TARGET = 3  # class explained in the small-model tests
QWEN_ANSWER = 11  # vocabulary id whose next-token logit is explained in the tiny Qwen2.5-VL tests


def toy_input(batch: int = 2) -> torch.Tensor:
    return torch.randn(batch, 3, 32, 32, generator=torch.Generator().manual_seed(0))


# ---- a tiny random Qwen2.5-VL (all module types of the real one: windowed + full vision blocks, merger, M-RoPE) ----


def tiny_qwen2_5_vl(attn: str = "eager") -> tuple[nn.Module, dict]:
    """A ~65k-parameter Qwen2.5-VL and inputs for one 8x8-patch image inside a short prompt."""
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "window_size": 4,
            "fullatt_block_indexes": [1],
            "out_hidden_size": 32,
            "hidden_act": "silu",
        },
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 128,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
        },
        image_token_id=60,
        vision_start_token_id=61,
        vision_end_token_id=62,
        video_token_id=63,
    )
    config.text_config._attn_implementation = config.vision_config._attn_implementation = attn
    torch.manual_seed(0)
    model = Qwen2_5_VLForConditionalGeneration(config).eval()
    with torch.no_grad():  # unit-scale signal: norms near 1, fan-in scaled weights, non-trivial biases
        for name, p in model.named_parameters():
            if p.dim() > 1:
                p.normal_(std=p[0].numel() ** -0.5)
            elif "norm" in name or "ln_q" in name:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(std=0.1)
    grid = 8
    ids = torch.tensor([[1, 5, 61] + [60] * (grid * grid // 4) + [62, 7, 9]])
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "image_grid_thw": torch.tensor([[1, grid, grid]]),
        "pixel_values": torch.randn(grid * grid, 3 * 2 * 2 * 2, generator=torch.Generator().manual_seed(0)),
    }
    return model, inputs
