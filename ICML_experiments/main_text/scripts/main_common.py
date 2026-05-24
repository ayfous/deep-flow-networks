from __future__ import annotations

from pathlib import Path

import numpy as np

from dfn.datasets import make_dataset
from dfn.experiment import artifact_dir as run_dir
from dfn.experiment import load_completed_result, save_metadata, save_result, save_tables_from_artifacts, stable_run_id
from dfn.model import build_model
from dfn.optimization import eval_true_obj, solve_model_ip, solve_true_opt
from dfn.training import load_trained_model, prepare_data, set_determinism, train_model


def sample_budget(seed: int, dim: int, lo: int, hi: int) -> int:
    rng = np.random.default_rng(int(seed))
    return int(rng.integers(int(lo), int(hi), size=int(dim), dtype=int).sum())


def model_config(model_type: str, dim: int, models: dict, dfn_alpha: float) -> dict:
    if model_type == "DFN":
        cfg = dict(models["DFN"])
        cfg.update({"input_dim": int(dim), "alpha": float(dfn_alpha)})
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


def infer_config_dim(models: dict) -> int | None:
    for model_name, key in (("DFN", "input_dim"), ("MLP", "in_dim"), ("LSET", "in_dim")):
        value = models.get(model_name, {}).get(key)
        if value is not None:
            return int(value)
    return None


def run_experiment(
    *,
    name: str,
    label: str,
    dataset_type: str,
    dataset_cfg: dict,
    x_min: int,
    x_max: int,
    budget_range: tuple[int, int],
    dfn_alpha: float,
    training: dict,
    models: dict,
    model_lr: dict,
    n_seeds: int,
    time_limit: float,
    output_dir: str | Path,
    data_dir: str | Path | None = None,
    verbose: bool = True,
    solver_verbose: bool = False,
    solver_log_factory=None,
):
    output_dir = Path(output_dir)
    group_cols = ["dataset", "model", "time_limit_s"]
    metrics = ["test_mse_norm", "solve_time_s", "solution_quality_ratio"]
    current_run_ids = []
    for seed in range(int(n_seeds)):
        dc = dict(dataset_cfg)
        dc["seed"] = int(seed)
        tc = dict(training)
        tc["seed"] = int(seed)
        tc["train_mse_mode"] = "loader"
        dim = infer_config_dim(models)
        X = y = gt = data = None
        if dim is None:
            X, y, gt = make_dataset(dataset_type, dc, data_dir=data_dir)
            dim = int(X.shape[1])
        jobs = []
        for model_type in ["DFN", "MLP", "LSET"]:
            mc = model_config(model_type, dim, models, dfn_alpha)
            run_payload = {
                "dataset_type": dataset_type,
                "dataset_params": dc,
                "model_type": model_type,
                "model_params": mc,
                "optimization_params": {
                    "x_min": int(x_min),
                    "x_max": int(x_max),
                    "budget_range": [int(budget_range[0]), int(budget_range[1])],
                    "time_limit": float(time_limit),
                },
                "train_params": {k: tc[k] for k in ["epochs", "batch_size", "eps", "seed", "test_frac", "val_frac", "weight_decay", "train_mse_mode"]} | {"lr": model_lr[model_type]},
            }
            run_id = stable_run_id(run_payload)
            current_run_ids.append(run_id)
            existing = load_completed_result(output_dir, run_id)
            if existing is not None:
                if verbose:
                    print(f"using saved artifact for {name} seed={seed} model={model_type}", flush=True)
                continue
            jobs.append((model_type, mc, run_id, run_dir(output_dir, run_id), run_payload))
        if not jobs:
            continue
        if X is None:
            X, y, gt = make_dataset(dataset_type, dc, data_dir=data_dir)
            actual_dim = int(X.shape[1])
            if actual_dim != dim:
                raise ValueError(f"Configured input dimension {dim} does not match dataset dimension {actual_dim}.")
        lower = np.full(dim, int(x_min), dtype=int)
        upper = np.full(dim, int(x_max), dtype=int)
        budget = sample_budget(seed, dim, *budget_range)
        data = prepare_data(X, y, tc)
        for _, _, run_id, _, run_payload in jobs:
            save_metadata(output_dir, run_id, run_payload)
        gt_log_file = output_dir / "solver_logs" / f"{name}_seed{seed}_ground_truth.log" if solver_verbose else None
        gt_live_log = solver_log_factory(f"{name} seed={seed} ground-truth solve", gt_log_file) if solver_verbose and solver_log_factory is not None else None
        _, y_true, _ = solve_true_opt(gt, lower, upper, budget, time_limit=time_limit, seed=seed, verbose=solver_verbose, log_file=gt_log_file, live_log=gt_live_log)

        for model_type, mc, run_id, artifacts, _ in jobs:
            row = {"run_id": run_id, "dataset": label, "seed": seed, "model": model_type, "time_limit_s": float(time_limit), "run_ok": False}
            try:
                if verbose:
                    print(f"{name} seed={seed} model={model_type}", flush=True)
                set_determinism(seed)
                model = build_model(model_type, mc)
                final_model_path = artifacts / "model.pt"
                if final_model_path.exists():
                    if verbose:
                        print(f"loading trained model from {final_model_path}", flush=True)
                    trained = load_trained_model(model, data, tc, final_model_path)
                else:
                    trained = train_model(
                        model,
                        data,
                        tc,
                        model_lr[model_type],
                        checkpoint_path=artifacts / "checkpoint.pt",
                        final_model_path=final_model_path,
                        verbose=verbose,
                        log_every=50,
                    )
                row["test_mse_norm"] = trained["test_mse_norm"]
                model_log_file = artifacts / "solver_logs" / "model_gurobi.log" if solver_verbose else None
                model_live_log = solver_log_factory(f"{name} seed={seed} model={model_type} solve", model_log_file) if solver_verbose and solver_log_factory is not None else None
                x_model, _, info = solve_model_ip(model_type, trained["model"], trained.get("scaler", data["scaler"]), lower, upper, budget, time_limit=time_limit, seed=seed, verbose=solver_verbose, log_file=model_log_file, live_log=model_live_log)
                true_at_model = eval_true_obj(gt, x_model) if x_model is not None else float("nan")
                row.update(
                    {
                        "solve_time_s": float(info.get("runtime", np.nan)),
                        "true_at_model_solution": true_at_model,
                        "true_opt": float(y_true),
                        "solution_quality_ratio": float(true_at_model / (float(y_true) + 1e-12)) if np.isfinite(y_true) else float("nan"),
                        "run_ok": True,
                    }
                )
            except Exception as exc:
                row["run_error"] = repr(exc)
            save_result(output_dir, row)
            save_tables_from_artifacts(output_dir, name=name, group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)

    return save_tables_from_artifacts(output_dir, name=name, group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)
