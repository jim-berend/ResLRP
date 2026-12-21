import pytest
import torch
from torch import nn

from tests.toy import ToyViT


@pytest.fixture
def toy_vit():
    torch.manual_seed(0)
    model = ToyViT().eval()
    for p in model.parameters():  # non-trivial biases and norm affines, so zero_biases has work to do
        if p.dim() == 1:
            nn.init.normal_(p, std=0.1)
    return model


@pytest.fixture
def image():
    return torch.randn(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))
