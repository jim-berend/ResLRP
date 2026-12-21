"""Basic attribution evals: SRG faithfulness and ImageNet-S localization (`python -m reslrp.eval.vit|vlm`).

Needs the `eval` extra for the dataset; the metric functions themselves are plain torch.
"""

import math


def finite_or_none(values: list[float]) -> list[float | None]:
    """NaN / inf -> None, so a report is valid JSON (`null`)."""
    return [v if math.isfinite(v) else None for v in values]


def summary(values: list[float]) -> dict[str, float | int | None]:
    """Mean over the finite values and how many there are (NaN: empty mask or a map without mass)."""
    kept = [v for v in values if math.isfinite(v)]
    return {"mean": sum(kept) / len(kept) if kept else None, "n": len(kept)}


def method_report(results: dict[str, dict[str, list[float]]]) -> dict:
    """`{method: {metric: [scores]}}` -> `{method: {"summary": {metric: mean, n}, "per_sample": {metric: [scores]}}}`."""
    return {
        method: {
            "summary": {metric: summary(values) for metric, values in scores.items()},
            "per_sample": {metric: finite_or_none(values) for metric, values in scores.items()},
        }
        for method, scores in results.items()
    }


def print_table(methods: dict, metrics: tuple[str, ...]) -> None:
    """Print one row of metric means per method of a :func:`method_report`."""
    print(f"{'method':16s}" + "".join(f"{metric:>17s}" for metric in metrics))
    for method, report in methods.items():
        means = [report["summary"][metric]["mean"] for metric in metrics]
        print(f"{method:16s}" + "".join(f"{v:17.4f}" if v is not None else f"{'n/a':>17s}" for v in means))
