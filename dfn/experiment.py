from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def json_ready(obj):
    if isinstance(obj, (str, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        if not math.isfinite(value):
            return None
        return int(value) if value.is_integer() else value
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "tolist"):
        return json_ready(obj.detach().cpu().tolist())
    return str(obj)


def stable_run_id(config: dict) -> str:
    blob = json.dumps(json_ready(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def artifact_dir(output_dir: str | Path, run_id: str) -> Path:
    return Path(output_dir) / "artifacts" / str(run_id)


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def save_metadata(output_dir: str | Path, run_id: str, config: dict) -> Path:
    path = artifact_dir(output_dir, run_id) / "metadata.json"
    write_json(path, config)
    return path


def save_result(output_dir: str | Path, row: dict) -> Path:
    path = artifact_dir(output_dir, str(row["run_id"])) / "result.json"
    write_json(path, row)
    return path


def load_result(output_dir: str | Path, run_id: str) -> dict | None:
    path = artifact_dir(output_dir, run_id) / "result.json"
    return read_json(path) if path.exists() else None


def load_completed_result(output_dir: str | Path, run_id: str) -> dict | None:
    row = load_result(output_dir, run_id)
    if row is not None and bool(row.get("run_ok", False)):
        return row
    return None


def load_results(output_dir: str | Path, run_ids: list[str] | None = None) -> pd.DataFrame:
    selected = {str(run_id) for run_id in run_ids} if run_ids is not None else None
    rows = []
    root = Path(output_dir) / "artifacts"
    if root.exists():
        for path in sorted(root.glob("*/result.json")):
            if selected is None or path.parent.name in selected:
                rows.append(read_json(path))
    return pd.DataFrame(rows)


def mean_se(values) -> tuple[float, float]:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    se = 0.0 if arr.size == 1 else float(arr.std(ddof=1) / math.sqrt(arr.size))
    return float(arr.mean()), se


def summarize(raw: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    if raw.empty:
        cols = list(group_cols) + ["n_runs", "n_success", "n_failed"]
        cols += [f"{metric}_{suffix}" for metric in metric_cols for suffix in ("mean", "se")]
        return pd.DataFrame(columns=cols)
    work = raw.copy()
    if "run_ok" not in work.columns:
        work["run_ok"] = True
    counts = (
        work.groupby(group_cols, dropna=False)["run_ok"]
        .agg(
            n_runs="size",
            n_success=lambda s: int(pd.Series(s).fillna(False).astype(bool).sum()),
            n_failed=lambda s: int((~pd.Series(s).fillna(False).astype(bool)).sum()),
        )
        .reset_index()
    )
    rows = []
    success = work[work["run_ok"].fillna(False).astype(bool)]
    for keys, sub in success.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        for metric in metric_cols:
            row[f"{metric}_mean"], row[f"{metric}_se"] = mean_se(sub[metric])
        rows.append(row)
    metrics = pd.DataFrame(rows) if rows else pd.DataFrame(columns=group_cols)
    return counts.merge(metrics, on=group_cols, how="left")


def save_tables(raw: pd.DataFrame, output_dir: str | Path, *, name: str, group_cols: list[str], metric_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if raw.empty:
        raw = pd.DataFrame(columns=list(group_cols) + ["run_id", "run_ok"])
    summary = summarize(raw, group_cols, metric_cols)
    raw.to_csv(output_dir / f"{name}_raw.csv", index=False)
    summary.to_csv(output_dir / f"{name}_summary.csv", index=False)
    failed = raw[~raw.get("run_ok", pd.Series([True] * len(raw))).fillna(False).astype(bool)].copy()
    failed.to_csv(output_dir / f"{name}_errors.csv", index=False)
    return raw, summary


def save_tables_from_artifacts(output_dir: str | Path, *, name: str, group_cols: list[str], metric_cols: list[str], run_ids: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_results(output_dir, run_ids=run_ids)
    sort_cols = [col for col in ["dataset", "model", "seed", "scale", "noise_ratio", "checkpoint_epoch", "init_mode", "run_id"] if col in raw.columns]
    if sort_cols:
        raw = raw.sort_values(sort_cols).reset_index(drop=True)
    return save_tables(raw, output_dir, name=name, group_cols=group_cols, metric_cols=metric_cols)
