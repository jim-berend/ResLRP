"""Smoke-run the tutorial notebooks end to end (downloads checkpoints; opt in with `-m notebook`)."""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat", reason="needs the notebooks extra")
nbconvert = pytest.importorskip("nbconvert", reason="needs the notebooks extra")

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb"))


@pytest.mark.notebook
@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_runs(path):
    import torch

    nb = nbformat.read(path, as_version=4)
    if nb.metadata.get("reslrp", {}).get("needs_gpu") and not torch.cuda.is_available():
        pytest.skip(f"{path.name} needs a GPU")
    nbconvert.preprocessors.ExecutePreprocessor(timeout=900).preprocess(nb, {"metadata": {"path": str(path.parent)}})
