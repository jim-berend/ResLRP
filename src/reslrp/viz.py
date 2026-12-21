"""Turn input relevance into a heatmap and plot a row of them (matplotlib from the `notebooks` extra)."""

from typing import Any

from einops import reduce
from torch import Tensor


def heatmap(relevance: Tensor) -> Tensor:
    """`(h, w)` map or `([1,] c, h, w)` input relevance -> `(h, w)` map, summed over channels, scaled to [-1, 1]."""
    r = relevance.detach().float().cpu()
    r = r if r.dim() == 2 else reduce(r, "... c h w -> h w", "sum")
    return r / r.abs().max().clamp(min=1e-12)


def round_frame(ax: Any, radius: float = 0.04) -> None:
    """Replace the square spines of `ax` by a frame with rounded corners (`radius` in axes fraction), clipping its images."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    frame = FancyBboxPatch(
        (0, 0),
        1,
        1,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        transform=ax.transAxes,
        facecolor="none",
        edgecolor=plt.rcParams["axes.edgecolor"],
        linewidth=plt.rcParams["axes.linewidth"],
        clip_on=False,
        zorder=3,
    )
    ax.add_patch(frame)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for image in ax.images:
        image.set_clip_path(frame)


def plot_heatmaps(image: Any, maps: dict[str, Tensor], size: float = 3.0, radius: float = 0.04) -> Any:
    """Plot `image` (PIL / array) next to one heatmap per entry of `maps` (red positive, blue negative); returns the figure.

    Panels have no ticks and a frame with rounded corners of `radius` (axes fraction; 0 for square corners).
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(maps) + 1, figsize=(size * (len(maps) + 1), size))
    axes[0].imshow(image)
    axes[0].set_title("input")
    for ax, (title, relevance) in zip(axes[1:], maps.items()):
        ax.imshow(heatmap(relevance), cmap="bwr", vmin=-1, vmax=1)
        ax.set_title(title)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        if radius:
            round_frame(ax, radius)
    fig.tight_layout()
    return fig
