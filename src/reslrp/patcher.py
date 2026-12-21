"""Scoped, per-instance forward patching: the model is only a patched model inside the `with` block.

LRP rules for attention, norms and residual merges change what a module's forward *computes*
(detached statistics, rescaled gradients), so they are installed as replacement forwards. Unlike
LXT's `monkey_patch`, which rewrites classes process-wide and cannot be undone, :class:`Patcher`
binds the replacements on the model's own module instances and restores them on exit. That is what
lets you patch, check, unpatch and compare rules in one process.
"""

import fnmatch
import types
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

PatchMap = dict[type | str, Callable]
Target = int | Callable[[Tensor], Tensor]
Inputs = Tensor | tuple[Tensor, ...]
# forward(model, *inputs) -> output; default model(*inputs)
Forward = Callable[..., Tensor]


def find_patch(patch_map: PatchMap, name: str, module: nn.Module) -> Callable | None:
    """The patch for one module: a matching name glob wins over its exact class."""
    for key, fn in patch_map.items():
        if isinstance(key, str) and fnmatch.fnmatchcase(name, key):
            return fn
    return patch_map.get(type(module))


class Patcher:
    """Context manager that swaps module forwards for the duration of the block.

    Args:
        model: Model to patch in place.
        patch_map: Keys are module classes (exact type, every instance) or glob patterns over qualified module
            names from `model.named_modules()`. Values are replacement forwards with the module as
            first argument, `fn(self, *args, **kwargs)` (the signature LXT patch functions use).
    """

    def __init__(self, model: nn.Module, patch_map: PatchMap) -> None:
        self.model = model
        self.patch_map = patch_map
        self.saved: list[tuple[nn.Module, Callable | None]] = []
        self.active = False

    def __enter__(self) -> nn.Module:
        if self.active:
            raise RuntimeError("this Patcher is already active; it cannot be entered twice")
        names = [name for name, _ in self.model.named_modules()]
        for key in self.patch_map:
            if isinstance(key, str) and not fnmatch.filter(names, key):
                raise ValueError(f"patch_map key {key!r} matches no module name")

        for name, module in self.model.named_modules():
            fn = find_patch(self.patch_map, name, module)
            if fn is not None:
                self.saved.append((module, module.__dict__.get("forward")))
                module.forward = types.MethodType(fn, module)

        self.active = True

        return self.model

    def __exit__(self, *exc) -> None:
        for module, original in reversed(self.saved):
            if original is None:
                del module.forward
            else:
                module.forward = original
        self.saved.clear()
        self.active = False


def as_tuple(x: Inputs) -> tuple[Tensor, ...]:
    """One input or several, as a tuple."""
    return x if isinstance(x, tuple) else (x,)


def target_score(output: Tensor, target: Target) -> Tensor:
    """Per-sample scalar to explain: a class index into `(b, classes)` logits, or a callable."""
    return output[:, target] if isinstance(target, int) else target(output)


def patched_backward(
    model: nn.Module,
    x: Inputs,
    target: Target,
    patch_map: PatchMap,
    wrt: Callable[[tuple[Tensor, ...]], Sequence[Tensor]],
    forward: Forward | None = None,
) -> tuple[Tensor, list[Tensor], tuple[Tensor | None, ...]]:
    """One patched forward from the inputs `x` and one backward from the target score.

    `wrt(inputs)` is called after the forward and returns the tensors to differentiate (the inputs
    themselves, or activations captured during the forward (cf. checks.py)). Returns the score,
    those tensors and their grads.
    """
    xs = tuple(t.detach().clone().requires_grad_() for t in as_tuple(x))
    with Patcher(model, patch_map):
        output = model(*xs) if forward is None else forward(model, *xs)
        score = target_score(output, target)
        tensors = list(wrt(xs))
        grads = torch.autograd.grad(score.sum(), tensors, allow_unused=True)
    return score.detach(), tensors, grads


def attribute(
    model: nn.Module, x: Inputs, target: Target, patch_map: PatchMap, forward: Forward | None = None
) -> tuple[Inputs, Tensor]:
    """LRP relevance of the input(s) `x` for `target`, in one patched forward and backward.

    Relevance is Gradient x Input on the patched graph: the rules in `patch_map` shape the gradient,
    the target score is the relevance injected at the output.

    Args:
        model: The model to explain; patched only for the duration of the call.
        x: The input, or several inputs (e.g. pixels and prompt-token embeddings of a VLM).
        target: A class index into `(b, classes)` logits, or a callable `output -> (b,)` score.
        patch_map: The rules, as for `Patcher`.
        forward: `forward(model, *x) -> output` when the model is not called as `model(*x)`.

    Returns:
        A tuple `(relevance, score)`, where `relevance` has the structure and shapes of `x` and `score` is the
            explained per-sample scalar, shape `(b,)`.
    """
    score, xs, grads = patched_backward(model, x, target, patch_map, wrt=lambda xs: xs, forward=forward)
    relevance = tuple(torch.zeros_like(t) if g is None else (t * g).detach() for t, g in zip(xs, grads))
    return (relevance if isinstance(x, tuple) else relevance[0]), score
