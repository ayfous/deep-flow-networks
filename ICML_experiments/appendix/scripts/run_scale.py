from __future__ import annotations

import argparse
from pathlib import Path

from appendix_common import DEFAULT_DATASET, DEFAULT_MODEL_LR, DEFAULT_MODELS, DEFAULT_N_SEEDS, DEFAULT_SCALES, DEFAULT_TIME_LIMIT, DEFAULT_TRAINING, OUTPUT_DIR, dataset_cfg, fit_case, scaled_model_cfg, solve_case, train_cfg
from dfn.experiment import artifact_dir as run_dir
from dfn.experiment import load_completed_result, save_metadata, save_result, save_tables_from_artifacts, stable_run_id


def run_scale(n_seeds: int = DEFAULT_N_SEEDS, time_limit: float = DEFAULT_TIME_LIMIT, output_dir=OUTPUT_DIR / "scale", scales: dict = DEFAULT_SCALES, dataset: dict = DEFAULT_DATASET, training: dict = DEFAULT_TRAINING, models: dict = DEFAULT_MODELS, model_lr: dict = DEFAULT_MODEL_LR, verbose: bool = True, solver_verbose: bool = False, solver_log_factory=None):
    output_dir = Path(OUTPUT_DIR / "scale" if output_dir is None else output_dir)
    group_cols = ["scale", "dim", "K", "target_params", "model", "time_limit_s", "epochs"]
    metrics = ["train_time_s", "solve_time_s", "test_mse_norm"]
    current_run_ids = []
    for seed in range(int(n_seeds)):
        for scale, scale_cfg in scales.items():
            data_overrides = {k: scale_cfg[k] for k in ["K", "dim"]}
            dc0 = dataset_cfg(seed, dataset, **data_overrides)
            tc0 = train_cfg(seed, training)
            dim = int(scale_cfg["dim"])
            target_params = int(scale_cfg["target_params"])
            for model_type in ["DFN", "DFN-fixedA", "MLP", "LSET"]:
                model_cfg = scaled_model_cfg(model_type, dim, target_params, models)
                payload = {"experiment": "scale", "seed": seed, "scale": scale, "model": model_type, "dataset_cfg": dc0, "train_cfg": tc0, "model_cfg": model_cfg, "time_limit": time_limit}
                run_id = stable_run_id(payload)
                current_run_ids.append(run_id)
                existing = load_completed_result(output_dir, run_id)
                if existing is not None:
                    if verbose:
                        print(f"using saved artifact for scale seed={seed} scale={scale} model={model_type}", flush=True)
                    continue
                save_metadata(output_dir, run_id, payload)
                row = {"run_id": run_id, "seed": seed, "scale": scale, "dim": dim, "K": int(dc0["K"]), "target_params": target_params, "model": model_type, "time_limit_s": float(time_limit), "epochs": int(tc0["epochs"]), "run_ok": False}
                try:
                    artifacts = run_dir(output_dir, run_id)
                    dc, tc, data, gt, run, fit_row = fit_case(model_type, seed, dataset=dataset, training=training, data_overrides=data_overrides, model_cfg=model_cfg, models=models, model_lr=model_lr, artifact_dir=artifacts, verbose=verbose)
                    row["train_time_s"] = fit_row["train_time_s"]
                    row["test_mse_norm"] = fit_row["test_mse_norm"]
                    solve_row = solve_case(model_type, run["model"], data["scaler"], gt, dc, seed, time_limit, solver_verbose=solver_verbose, log_dir=artifacts / "solver_logs" if solver_verbose else None, solver_log_factory=solver_log_factory, log_label=f"scale seed={seed} scale={scale} model={model_type}")
                    row["solve_time_s"] = solve_row["solve_time_s"]
                    row["run_ok"] = True
                except Exception as exc:
                    row["run_error"] = repr(exc)
                save_result(output_dir, row)
                save_tables_from_artifacts(output_dir, name="scale", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)
    return save_tables_from_artifacts(output_dir, name="scale", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    _, summary = run_scale(n_seeds=args.seeds, time_limit=args.time_limit, verbose=not args.quiet)
    print(summary.to_string(index=False))
