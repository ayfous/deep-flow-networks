# Deep Flow Networks

This repository contains the code and experiment artifacts for the paper **Deep Flow Networks**.

## Install

```bash
conda env create -f environment.yml
conda activate dfn
pip install -e .
python -m ipykernel install --user --name dfn --display-name "Python (dfn)"
```

This creates the conda environment with the required dependencies and registers the Jupyter kernel used by the notebooks.

## Layout

- `dfn/`: reusable DFN package
- `notebooks/quickstart.ipynb`: minimal usage example
- `ICML_experiments/`: ICML experiment notebooks, scripts, data, and results

## Quickstart

Open:

```bash
jupyter lab notebooks/quickstart.ipynb
```

When Jupyter opens, select the `Python (dfn)` kernel created by the installation commands above.

The quickstart trains a small DFN on a synthetic quadratic dataset.

## ICML Experiments

Notebook:

```bash
jupyter lab ICML_experiments/run_icml_experiments.ipynb
```

The notebook runs the experiment scripts and displays the ICML paper tables. If the committed artifacts are present, the scripts reuse them; if artifacts are removed, the same scripts retrain and rerun optimization.

The code is released under MIT. Third-party data and dependencies have their own terms; see `THIRD_PARTY_NOTICES.md`.
