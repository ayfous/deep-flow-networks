from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[3]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from dfn.datasets import make_quadratic_dataset
from dfn.model import DFN, build_model, count_parameters, dfn_boundary_rows, identity_like_A
from dfn.optimization import solve_budget_problem
from dfn.training import load_trained_model, load_training_checkpoint, prepare_data, raw_mse, set_determinism, train_model

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

DEFAULT_N_SEEDS = 3
DEFAULT_TIME_LIMIT = 3600.0
DEFAULT_NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]
DEFAULT_A_CHECKPOINTS = list(range(100, 1001, 100))
DEFAULT_A_INIT_MODES = ["baseline", "random_ab", "random_c", "random_u"]
DEFAULT_DATASET = {"K": 2000, "dim": 16, "eigen_min": 1.0, "eigen_max": 15.0, "x_min": -50, "x_max": 50}
DEFAULT_TRAINING = {"epochs": 1000, "batch_size": 8, "val_frac": 0.15, "test_frac": 0.15, "eps": 1e-8, "device": "cpu", "weight_decay": 0.0, "train_mse_mode": "batch"}
DEFAULT_MODELS = {
    "DFN": {"input_dim": 16, "layer_sizes": [32, 100, 32], "alpha": 5e-3, "beta": -2.0, "big_cost": 1e6, "big_cap": 1e6},
    "MLP": {"in_dim": 16, "hidden_dims": [150, 150]},
    "LSET": {"in_dim": 16, "n_pieces": 1570, "T": 0.05},
}
DEFAULT_MODEL_LR = {"DFN": 1e-2, "MLP": 1e-3, "LSET": 1e-3}
DEFAULT_SCALES = {
    "small": {"K": 1000, "dim": 8, "target_params": 5000},
    "medium": {"K": 2000, "dim": 16, "target_params": 25000},
    "large": {"K": 4000, "dim": 24, "target_params": 50000},
    "xlarge": {"K": 6000, "dim": 32, "target_params": 100000},
}


def dataset_cfg(seed: int, dataset: dict = DEFAULT_DATASET, **overrides) -> dict:
    cfg = dict(dataset)
    cfg["seed"] = int(seed)
    cfg.update(overrides)
    return cfg


def train_cfg(seed: int, training: dict = DEFAULT_TRAINING, **overrides) -> dict:
    cfg = dict(training)
    cfg["seed"] = int(seed)
    cfg.update(overrides)
    cfg.setdefault("train_mse_mode", "batch")
    return cfg


def sample_budget(seed: int, dim: int, x_min: int, x_max: int) -> int:
    rng = np.random.default_rng(int(seed))
    lo = max(int(x_min), -30)
    hi = min(int(x_max), 30)
    return int(rng.integers(lo, hi + 1, size=int(dim)).sum())


def make_data(seed: int, *, dataset: dict = DEFAULT_DATASET, training: dict = DEFAULT_TRAINING, data_overrides: dict | None = None, train_overrides: dict | None = None):
    dc = dataset_cfg(seed, dataset, **(data_overrides or {}))
    tc = train_cfg(seed, training, **(train_overrides or {}))
    X, y, gt = make_quadratic_dataset(**dc)
    return dc, tc, prepare_data(X, y, tc), gt


def base_model_cfg(model_type: str, dim: int, models: dict = DEFAULT_MODELS) -> dict:
    if model_type == "DFN":
        cfg = dict(models["DFN"])
        cfg.update({"input_dim": int(dim)})
        return cfg
    if model_type == "MLP":
        cfg = dict(models["MLP"])
        cfg["in_dim"] = int(dim)
        return cfg
    if model_type == "LSET":
        cfg = dict(models["LSET"])
        cfg["in_dim"] = int(dim)
        return cfg
    raise ValueError(model_type)


def fit_case(
    model_type: str,
    seed: int,
    *,
    dataset: dict = DEFAULT_DATASET,
    training: dict = DEFAULT_TRAINING,
    models: dict = DEFAULT_MODELS,
    model_lr: dict = DEFAULT_MODEL_LR,
    data_overrides: dict | None = None,
    train_overrides: dict | None = None,
    model_cfg: dict | None = None,
    checkpoint_epochs: list[int] | None = None,
    artifact_dir: str | Path | None = None,
    verbose: bool = True,
):
    dc, tc, data, gt = make_data(seed, dataset=dataset, training=training, data_overrides=data_overrides, train_overrides=train_overrides)
    dim = int(dc["dim"])
    cfg = dict(model_cfg or base_model_cfg(model_type, dim, models))
    set_determinism(seed)
    model = build_model("DFN" if model_type == "DFN-fixedA" else model_type, cfg)
    lr_key = "DFN" if model_type == "DFN-fixedA" else model_type
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
    checkpoint_path = artifact_dir / "checkpoint.pt" if artifact_dir is not None else None
    final_model_path = artifact_dir / "model.pt" if artifact_dir is not None else None
    needed_checkpoints = {int(e) for e in (checkpoint_epochs or [])}
    checkpoint_payload = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_payload = load_training_checkpoint(checkpoint_path, map_location=str(tc.get("device", "cpu")))
    saved_checkpoints = {int(k): v for k, v in dict(checkpoint_payload.get("checkpoints", {})).items()}
    can_load = final_model_path is not None and final_model_path.exists() and needed_checkpoints.issubset(saved_checkpoints)
    if can_load:
        if verbose:
            print(f"loading trained model from {final_model_path}", flush=True)
        run = load_trained_model(model, data, tc, final_model_path)
        run["checkpoints"] = saved_checkpoints
    else:
        run = train_model(
            model,
            data,
            tc,
            model_lr[lr_key],
            checkpoint_epochs=checkpoint_epochs,
            checkpoint_path=checkpoint_path,
            final_model_path=final_model_path,
            verbose=verbose,
            log_every=50,
        )
    row = {"train_time_s": run["elapsed_s"], "test_mse_norm": run["test_mse_norm"]}
    return dc, tc, data, gt, run, row


def solve_case(model_type: str, model, scaler: dict, gt: dict, dc: dict, seed: int, time_limit: float, solver_verbose: bool = False, log_dir=None, solver_log_factory=None, log_label: str | None = None) -> dict:
    dim = int(dc["dim"])
    x_min = np.full(dim, int(dc["x_min"]), dtype=int)
    x_max = np.full(dim, int(dc["x_max"]), dtype=int)
    budget = sample_budget(seed, dim, int(dc["x_min"]), int(dc["x_max"]))
    return solve_budget_problem("DFN" if model_type == "DFN-fixedA" else model_type, model, scaler, gt, x_min, x_max, budget, time_limit=time_limit, seed=seed, verbose=solver_verbose, log_dir=log_dir, live_log_factory=solver_log_factory, log_label=log_label)


def dfn_A_metrics(model: DFN) -> dict:
    A_raw = model.A.detach().cpu()
    A_ref = model.A_reference.detach().cpu()
    A_rounded = torch.round(A_raw)
    diff = A_rounded - A_ref
    raw_diff = A_raw - A_ref
    singular_vals = torch.linalg.svdvals(A_rounded.to(dtype=torch.float64))
    positive = singular_vals[singular_vals > 1e-10]
    return {
        "A_rows": int(A_raw.shape[0]),
        "A_cols": int(A_raw.shape[1]),
        "A_entries": int(A_raw.numel()),
        "A_nnz_delta": int((diff != 0).sum().item()),
        "A_l1_delta": float(diff.abs().sum().item()),
        "A_raw_l1_delta": float(raw_diff.abs().sum().item()),
        "A_log_pdet": float(torch.log(positive).sum().item()) if positive.numel() else float("nan"),
    }


def apply_init(model: DFN, init_mode: str, seed: int) -> None:
    if init_mode == "baseline":
        model.A_reference.copy_(model.A.detach())
        return
    rng = np.random.default_rng(int(seed) + 104729)
    rows, cols = model.A.shape
    if init_mode == "random_ab":
        A0 = torch.tensor(rng.integers(-5, 6, size=(rows, cols)), dtype=torch.float32)
        b0 = torch.tensor(rng.integers(-5, 6, size=(int(model.b_raw.numel()),)), dtype=torch.float32)
        model.A.data.copy_(A0)
        model.A_reference.copy_(A0)
        model.b_raw.data.copy_(b0)
        return
    if init_mode == "random_c":
        model.cost_raw.data.copy_(torch.tensor(rng.uniform(-5.0, 5.0, size=(int(model.cost_raw.numel()),)), dtype=torch.float32))
        model.A_reference.copy_(model.A.detach())
        return
    if init_mode == "random_u":
        u_eff = torch.tensor(rng.integers(1, 6, size=(int(model.cap_raw.numel()),)), dtype=torch.float32)
        model.cap_raw.data.copy_(torch.log(torch.expm1(u_eff)))
        model.A_reference.copy_(model.A.detach())
        return
    raise ValueError(init_mode)


def mlp_param_count(dim: int, hidden: int) -> int:
    return int(dim * hidden + hidden + hidden * hidden + hidden + hidden + 1)


def lset_param_count(dim: int, n_pieces: int) -> int:
    return int(n_pieces * (dim + 1))


def match_mlp_hidden(dim: int, target_params: int) -> int:
    disc = max(0.0, float((dim + 3) ** 2 - 4 * (1 - target_params)))
    guess = max(1, int(round((-(dim + 3) + math.sqrt(disc)) / 2.0)))
    return min(range(max(1, guess - 8), guess + 9), key=lambda h: abs(mlp_param_count(dim, h) - target_params))


def match_lset_pieces(dim: int, target_params: int) -> int:
    guess = max(1, int(round(target_params / max(1, dim + 1))))
    return min(range(max(1, guess - 16), guess + 17), key=lambda n: abs(lset_param_count(dim, n) - target_params))


def match_dfn_layers(dim: int, target_params: int, models: dict = DEFAULT_MODELS) -> list[int]:
    best = None
    for hidden in range(max(dim, 4), max(dim + 1, 4 * dim + 401)):
        cfg = dict(models["DFN"])
        cfg.update({"input_dim": dim, "layer_sizes": [2 * dim, hidden, 2 * dim]})
        params = count_parameters(build_model("DFN", cfg))["n_params_total"]
        candidate = (abs(params - int(target_params)), params, hidden)
        if best is None or candidate < best:
            best = candidate
    return [2 * dim, int(best[2]), 2 * dim]


def scaled_model_cfg(model_type: str, dim: int, target_params: int, models: dict = DEFAULT_MODELS) -> dict:
    layers = match_dfn_layers(dim, target_params, models)
    dfn_cfg = dict(models["DFN"])
    dfn_cfg.update({"input_dim": dim, "layer_sizes": layers})
    dfn_params = count_parameters(build_model("DFN", dfn_cfg))["n_params_total"]
    if model_type == "DFN":
        return dfn_cfg
    if model_type == "DFN-fixedA":
        cfg = dict(dfn_cfg)
        cfg["A_fixed"] = identity_like_A(dfn_boundary_rows(layers), dim)
        return cfg
    if model_type == "MLP":
        hidden = match_mlp_hidden(dim, dfn_params)
        return {"in_dim": dim, "hidden_dims": [hidden, hidden]}
    if model_type == "LSET":
        return {"in_dim": dim, "n_pieces": match_lset_pieces(dim, dfn_params), "T": models["LSET"]["T"]}
    raise ValueError(model_type)
