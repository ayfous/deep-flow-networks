from __future__ import annotations

import argparse
from pathlib import Path

from appendix_common import DEFAULT_DATASET, DEFAULT_MODEL_LR, DEFAULT_MODELS, DEFAULT_N_SEEDS, DEFAULT_NOISE_LEVELS, DEFAULT_TRAINING, OUTPUT_DIR, base_model_cfg, dataset_cfg, fit_case, train_cfg
from dfn.datasets import make_quadratic_dataset
from dfn.experiment import artifact_dir as run_dir
from dfn.experiment import load_completed_result, save_metadata, save_result, save_tables_from_artifacts, stable_run_id


def run_noise(n_seeds: int = DEFAULT_N_SEEDS, noise_levels: list[float] = DEFAULT_NOISE_LEVELS, output_dir=OUTPUT_DIR / "noise", dataset: dict = DEFAULT_DATASET, training: dict = DEFAULT_TRAINING, models: dict = DEFAULT_MODELS, model_lr: dict = DEFAULT_MODEL_LR, verbose: bool = True):
    output_dir = Path(OUTPUT_DIR / "noise" if output_dir is None else output_dir)
    group_cols = ["model", "noise_ratio", "epochs"]
    metrics = ["test_mse_norm"]
    current_run_ids = []
    for seed in range(int(n_seeds)):
        clean_cfg = dict(dataset)
        clean_cfg.update({"noise_std": 0.0, "seed": seed})
        _, y_clean, _ = make_quadratic_dataset(**clean_cfg)
        base_noise_std = float(y_clean.std(unbiased=False).item())
        for noise_ratio in noise_levels:
            data_overrides = {"noise_std": float(noise_ratio) * base_noise_std}
            dc0 = dataset_cfg(seed, dataset, **data_overrides)
            tc0 = train_cfg(seed, training)
            for model_type in ["DFN", "MLP", "LSET"]:
                model_cfg = base_model_cfg(model_type, int(dc0["dim"]), models)
                payload = {"experiment": "noise", "seed": seed, "noise_ratio": noise_ratio, "model": model_type, "dataset_cfg": dc0, "train_cfg": tc0, "model_cfg": model_cfg}
                run_id = stable_run_id(payload)
                current_run_ids.append(run_id)
                existing = load_completed_result(output_dir, run_id)
                if existing is not None:
                    if verbose:
                        print(f"using saved artifact for noise seed={seed} noise={noise_ratio} model={model_type}", flush=True)
                    continue
                save_metadata(output_dir, run_id, payload)
                row = {"run_id": run_id, "seed": seed, "model": model_type, "noise_ratio": float(noise_ratio), "noise_std": float(dc0["noise_std"]), "epochs": int(tc0["epochs"]), "run_ok": False}
                try:
                    _, _, _, _, _, fit_row = fit_case(model_type, seed, dataset=dataset, training=training, data_overrides=data_overrides, models=models, model_lr=model_lr, artifact_dir=run_dir(output_dir, run_id), verbose=verbose)
                    row["test_mse_norm"] = fit_row["test_mse_norm"]
                    row["run_ok"] = True
                except Exception as exc:
                    row["run_error"] = repr(exc)
                save_result(output_dir, row)
                save_tables_from_artifacts(output_dir, name="noise", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)
    return save_tables_from_artifacts(output_dir, name="noise", group_cols=group_cols, metric_cols=metrics, run_ids=current_run_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    _, summary = run_noise(n_seeds=args.seeds, verbose=not args.quiet)
    print(summary.to_string(index=False))
