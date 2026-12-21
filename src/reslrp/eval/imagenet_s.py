"""ImageNet-S validation samples with target-class masks, from HF `braceletboy/imagenet-s` (`eval` extra).

ImageNet-S (Gao et al., TPAMI 2022, https://github.com/LUSSeg/ImageNet-S) annotates ImageNet images with
semantic masks. A mask is an RGB label map, pixel id = `R + 256 * G`: 0 is background, 1000 is "ignore",
and 1..919 are classes, numbered by the alphabetical rank of their WordNet id among the 919 ImageNet-S
classes (`imagenet_s_919_wnids.txt`, from `ImageNetS_categories_im919.txt`). The sample `label` is the
ImageNet-1k index, a different numbering: :func:`label_to_mask_id` translates. 924 of the 1000
ImageNet-1k classes have a mask id (5 of them through class merges); the other 76 are not in ImageNet-S.
"""

from collections.abc import Callable
from functools import cache
from pathlib import Path

import timm
import torch
from torch import Tensor
from torchvision.transforms import CenterCrop, InterpolationMode, Resize
from torchvision.transforms.functional import pil_to_tensor

DATASET = "braceletboy/imagenet-s"
REVISION = "fa14dd4258b7e2c25c489bacc7e644b29ee3fbc2"

#: ImageNet-1k wnids that ImageNet-S merges into another class (from the dataset card).
MERGES = {
    "n04356056": "n04355933",
    "n04493381": "n02808440",
    "n03642806": "n03832673",
    "n04008634": "n03773504",
    "n03887697": "n15075141",
}


@cache
def mask_ids() -> dict[str, int]:
    """ImageNet-S wnid -> mask id (1-based alphabetical rank)."""
    wnids = (Path(__file__).parent / "imagenet_s_919_wnids.txt").read_text().split()
    return {wnid: i + 1 for i, wnid in enumerate(sorted(wnids))}


@cache
def imagenet_wnids() -> list[str]:
    """ImageNet-1k wnids in label order (from timm)."""
    info = timm.data.ImageNetInfo()
    return [info.index_to_label_name(i) for i in range(1000)]


def label_to_mask_id(label: int) -> int | None:
    """Mask id of ImageNet-1k class `label`, or None if ImageNet-S does not annotate it."""
    wnid = imagenet_wnids()[label]
    return mask_ids().get(MERGES.get(wnid, wnid))


def decode_ids(rgb: Tensor) -> Tensor:
    """`(3, h, w)` uint8 RGB label map -> `(h, w)` int id map (`R + 256 * G`)."""
    rgb = rgb.long()
    return rgb[0] + 256 * rgb[1]


def mask_transform(preprocess: Callable) -> Callable:
    """The resize + center crop of `preprocess`, applied to an RGB label map (PIL) with NEAREST -> `(h, w)` ids.

    `preprocess` is a torchvision `Compose` (timm's eval transforms) or torchvision's `weights.transforms()`.
    NEAREST keeps ids intact (interpolation would invent ids at boundaries); sizes are taken as they are, so
    a squash resize (`(h, w)`, no crop) and a shorter-side resize + crop both line up with the image.
    """
    if hasattr(preprocess, "resize_size"):  # torchvision weights.transforms()
        size, crop = preprocess.resize_size, preprocess.crop_size
    else:
        steps = getattr(preprocess, "transforms", [])
        size = next((t.size for t in steps if isinstance(t, Resize)), None)
        crop = next((t.size for t in steps if isinstance(t, CenterCrop)), None)
        if size is None or crop is None:
            raise ValueError(f"cannot read a Resize + CenterCrop geometry from {preprocess}")
    resize_t, crop_t = Resize(size, interpolation=InterpolationMode.NEAREST), CenterCrop(crop)
    return lambda mask: decode_ids(pil_to_tensor(crop_t(resize_t(mask.convert("RGB")))))


def load_samples(preprocess: Callable, n: int, seed: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    """`n` seeded-random validation samples whose target class has a non-empty mask.

    Args:
        preprocess: The model's PIL -> tensor transform; masks get the same geometry.
        n: Number of samples.
        seed: Seed of the random order the samples are drawn in.

    Returns:
        A tuple `(images, labels, masks)` of `(n, c, h, w)` preprocessed images, `(n,)` ImageNet-1k labels and
            `(n, h, w)` boolean target masks.
    """
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError("the ImageNet-S eval needs the eval extra: pip install 'reslrp[eval]'") from e

    ds = load_dataset(DATASET, revision=REVISION, split="validation")
    to_ids = mask_transform(preprocess)
    all_labels = ds["label"]  # the label column alone, without decoding images
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed)).tolist()
    images, labels, masks = [], [], []
    for i in order:
        mask_id = label_to_mask_id(all_labels[i])
        if mask_id is None:  # class not annotated in ImageNet-S
            continue
        sample = ds[i]
        mask = to_ids(sample["mask"]) == mask_id
        if not mask.any():  # annotated with another class (label noise) or cropped away
            continue
        images.append(preprocess(sample["image"].convert("RGB")))
        labels.append(all_labels[i])
        masks.append(mask)
        if len(images) == n:
            break
    return torch.stack(images), torch.tensor(labels), torch.stack(masks)
