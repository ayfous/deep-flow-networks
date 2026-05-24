from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[3]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from main_common import run_experiment

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "mdvsp"
N_SEEDS = 5
TIME_LIMIT = 3600.0
TRAINING = {"epochs": 1000, "batch_size": 8, "val_frac": 0.15, "test_frac": 0.15, "eps": 1e-8, "device": "cpu", "weight_decay": 0.0}
MODEL_LR = {"DFN": 1e-2, "MLP": 1e-3, "LSET": 1e-3}
MODELS = {
    "DFN": {"input_dim": 16, "layer_sizes": [32, 100, 32], "alpha": 1e-2, "beta": -2.0, "big_cost": 1e6, "big_cap": 1e6},
    "MLP": {"in_dim": 16, "hidden_dims": [150, 150]},
    "LSET": {"in_dim": 16, "n_pieces": 1570, "T": 0.05},
}
DATASET = {"K": 2000, "filename": "RN-16-3000-05.dat", "max_trips": 2000, "max_succ": 50, "x_min": 0, "x_max": 50}


def run_mdvsp(*, n_seeds=N_SEEDS, time_limit=TIME_LIMIT, output_dir=OUTPUT_DIR, dataset=DATASET, training=TRAINING, models=MODELS, model_lr=MODEL_LR, dfn_alpha=1e-2, verbose=True, solver_verbose=False, solver_log_factory=None):
    return run_experiment(
        name="mdvsp",
        label="MDVSP",
        dataset_type="mdvsp",
        dataset_cfg=dataset,
        x_min=0,
        x_max=50,
        budget_range=(0, 15),
        dfn_alpha=dfn_alpha,
        training=training,
        models=models,
        model_lr=model_lr,
        n_seeds=n_seeds,
        time_limit=time_limit,
        output_dir=output_dir,
        data_dir=DATA_DIR,
        verbose=verbose,
        solver_verbose=solver_verbose,
        solver_log_factory=solver_log_factory,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    _, summary = run_mdvsp(n_seeds=args.seeds, time_limit=args.time_limit, verbose=not args.quiet)
    print(summary.to_string(index=False))
