from __future__ import annotations

import argparse
from pathlib import Path

import torch

from appendix_common import (
    DEFAULT_A_CHECKPOINTS,
    DEFAULT_A_INIT_MODES,
    DEFAULT_DATASET,
    DEFAULT_MODEL_LR,
    DEFAULT_MODELS,
    DEFAULT_N_SEEDS,
    DEFAULT_TIME_LIMIT,
    DEFAULT_TRAINING,
    OUTPUT_DIR,
    apply_init,
    base_model_cfg,
    dataset_cfg,
    dfn_A_metrics,
    fit_case,
    make_data,
    solve_case,
    train_cfg,
)
from dfn.experiment import artifact_dir as run_dir
from dfn.experiment import load_completed_result, save_metadata, save_result, save_tables_from_artifacts, stable_run_id
from dfn.model import build_model
from dfn.training import load_trained_model, save_model_artifact, set_determinism, train_model


def _load_or_train(model, data, train_cfg, lr, artifacts, verbose):
    final_model_path = artifacts / "model.pt"
    if final_model_path.exists():
        if verbose:
            print(f"loading trained model from {final_model_path}", flush=True)
        return load_trained_model(model, data, train_cfg, final_model_path)
    return train_model(model, data, train_cfg, lr, checkpoint_path=artifacts / "checkpoint.pt", final_model_path=final_model_path, verbose=verbose)


def run_a_evolution(
    n_seeds: int = DEFAULT_N_SEEDS,
    time_limit: float = DEFAULT_TIME_LIMIT,
    output_dir=OUTPUT_DIR / "a_evolution",
    dataset: dict = DEFAULT_DATASET,
    training: dict = DEFAULT_TRAINING,
    models: dict = DEFAULT_MODELS,
    model_lr: dict = DEFAULT_MODEL_LR,
    checkpoints: list[int] = DEFAULT_A_CHECKPOINTS,
    verbose: bool = True,
    solver_verbose: bool = False,
    solver_log_factory=None,
):
    output_dir = Path(OUTPUT_DIR / "a_evolution" if output_dir is None else output_dir)
    group_cols = ["checkpoint_epoch"]
    metrics = ["A_l1_delta", "A_log_pdet", "solve_time_s"]
    current_run_ids = []
    for seed in range(int(n_seeds)):
        dc0 = dataset_cfg(seed, dataset)
        tc0 = train_cfg(seed, training)
        model_cfg = base_model_cfg("DFN", int(dc0["dim"]), models)
        missing_epochs = []
        for epoch in checkpoints:
            payload = {"experiment": "a_evolution", "seed": seed, "checkpoint_epoch": int(epoch), "dataset_cfg": dc0, "train_cfg": tc0, "model_cfg": model_cfg, "time_limit": float(time_limit)}
            run_id = stable_run_id(payload)
            current_run_ids.append(run_id)
            if load_completed_result(output_dir, run_id) is None:
                missing_epochs.append((int(epoch), run_id, payload))
            elif verbose:
                print(f"using saved artifact for A-evolution seed={seed} epoch={epoch}", flush=True)
        if not missing_epochs:
            continue

        dc, tc, data, gt = make_data(seed, dataset=dataset, training=training)
        train_cache = output_dir / "training_cache" / f"seed_{seed}"
        _, _, _, _, run, _ = fit_case(
            "DFN",
            seed,
            dataset=dataset,
            training=training,
            model_cfg=model_cfg,
            models=models,
            model_lr=model_lr,
            checkpoint_epochs=list(checkpoints),
            artifact_dir=train_cache,
            verbose=verbose,
        )
        final_state = {k: v.detach().cpu().clone() for k, v in run["model"].state_dict().items()}

        for epoch, run_id, payload in missing_epochs:
            artifacts = run_dir(output_dir, run_id)
            save_metadata(output_dir, run_id, payload)
            row = {"run_id": run_id, "seed": seed, "checkpoint_epoch": int(epoch), "run_ok": False}
            try:
                if (artifacts / "model.pt").exists():
                    model = build_model("DFN", model_cfg)
                    model = load_trained_model(model, data, tc, artifacts / "model.pt")["model"]
                else:
                    frozen_state = {k: v.clone() if torch.is_tensor(v) else v for k, v in final_state.items()}
                    frozen_state["A"] = run["checkpoints"][epoch]["state_dict"]["A"].detach().cpu().clone()
                    model = build_model("DFN", model_cfg)
                    model.load_state_dict(frozen_state, strict=False)
                    save_model_artifact(model, data, tc, model_lr["DFN"], artifacts / "model.pt", elapsed_s=run["elapsed_s"], best_epoch=epoch)
                row.update(dfn_A_metrics(model))
                solve_row = solve_case("DFN", model, data["scaler"], gt, dc, seed, time_limit, solver_verbose=solver_verbose, log_dir=artifacts / "solver_logs" if solver_verbose else None, solver_log_factory=solver_log_factory, log_label=f"A-evolution seed={seed} epoch={epoch}")
                row["solve_time_s"] = solve_row["solve_time_s"]
                row["run_ok"] = True
            except Exception as exc:
                row["run_error"] = repr(exc)
            save_result(output_dir, row)
            save_tables_from_artifacts(output_dir, name="a_evolution", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)
    return save_tables_from_artifacts(output_dir, name="a_evolution", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)


def run_a_init_sensitivity(
    n_seeds: int = DEFAULT_N_SEEDS,
    output_dir=OUTPUT_DIR / "init_sensitivity",
    dataset: dict = DEFAULT_DATASET,
    training: dict = DEFAULT_TRAINING,
    models: dict = DEFAULT_MODELS,
    model_lr: dict = DEFAULT_MODEL_LR,
    init_modes: list[str] = DEFAULT_A_INIT_MODES,
    verbose: bool = True,
):
    output_dir = Path(OUTPUT_DIR / "init_sensitivity" if output_dir is None else output_dir)
    group_cols = ["init_mode"]
    metrics = ["test_mse_norm"]
    current_run_ids = []
    for seed in range(int(n_seeds)):
        dc, tc, data, _ = make_data(seed, dataset=dataset, training=training)
        for init_mode in init_modes:
            model_cfg = base_model_cfg("DFN", int(dc["dim"]), models)
            payload = {"experiment": "init_sensitivity", "seed": seed, "init_mode": init_mode, "dataset_cfg": dc, "train_cfg": tc, "model_cfg": model_cfg}
            run_id = stable_run_id(payload)
            current_run_ids.append(run_id)
            if load_completed_result(output_dir, run_id) is not None:
                if verbose:
                    print(f"using saved artifact for init sensitivity seed={seed} init={init_mode}", flush=True)
                continue
            save_metadata(output_dir, run_id, payload)
            row = {"run_id": run_id, "seed": seed, "init_mode": init_mode, "run_ok": False}
            try:
                set_determinism(seed)
                model = build_model("DFN", model_cfg)
                apply_init(model, init_mode, seed)
                run = _load_or_train(model, data, tc, model_lr["DFN"], run_dir(output_dir, run_id), verbose)
                row["test_mse_norm"] = run["test_mse_norm"]
                row["run_ok"] = True
            except Exception as exc:
                row["run_error"] = repr(exc)
            save_result(output_dir, row)
            save_tables_from_artifacts(output_dir, name="init_sensitivity", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)
        for model_type in ["MLP", "LSET"]:
            model_cfg = base_model_cfg(model_type, int(dc["dim"]), models)
            payload = {"experiment": "init_sensitivity", "seed": seed, "init_mode": model_type.lower(), "dataset_cfg": dc, "train_cfg": tc, "model_cfg": model_cfg}
            run_id = stable_run_id(payload)
            current_run_ids.append(run_id)
            if load_completed_result(output_dir, run_id) is not None:
                if verbose:
                    print(f"using saved artifact for init sensitivity seed={seed} model={model_type}", flush=True)
                continue
            save_metadata(output_dir, run_id, payload)
            row = {"run_id": run_id, "seed": seed, "init_mode": model_type.lower(), "run_ok": False}
            try:
                set_determinism(seed)
                model = build_model(model_type, model_cfg)
                run = _load_or_train(model, data, tc, model_lr[model_type], run_dir(output_dir, run_id), verbose)
                row["test_mse_norm"] = run["test_mse_norm"]
                row["run_ok"] = True
            except Exception as exc:
                row["run_error"] = repr(exc)
            save_result(output_dir, row)
            save_tables_from_artifacts(output_dir, name="init_sensitivity", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)
    return save_tables_from_artifacts(output_dir, name="init_sensitivity", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)


def run_all(n_seeds: int = DEFAULT_N_SEEDS, time_limit: float = DEFAULT_TIME_LIMIT, verbose: bool = True):
    run_a_evolution(n_seeds=n_seeds, time_limit=time_limit, verbose=verbose)
    return run_a_init_sensitivity(n_seeds=n_seeds, verbose=verbose)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    _, summary = run_all(n_seeds=args.seeds, time_limit=args.time_limit, verbose=not args.quiet)
    print(summary.to_string(index=False))
