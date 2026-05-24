from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .model import load_lemon


def _scalar(value) -> float:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size != 1:
        raise ValueError(f"expected one scalar value, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def _require_lemon_optimal(result: dict, context: str) -> None:
    if "status" not in result:
        raise RuntimeError(f"{context} did not return a LEMON status")
    status = np.asarray(result["status"], dtype=int).reshape(-1)
    if status.size == 0 or not np.all(status == 1):
        raise RuntimeError(f"{context} failed with LEMON status {status.tolist()}")


def make_quadratic_dataset(
    K: int,
    dim: int,
    eigen_min: float,
    eigen_max: float,
    x_min,
    x_max,
    noise_std: float = 0.0,
    seed: int = 0,
):
    rng = np.random.default_rng(int(seed))
    basis, r = np.linalg.qr(rng.standard_normal((int(dim), int(dim))))
    basis *= np.sign(np.diag(r) + 1e-12)
    Q = basis @ np.diag(rng.uniform(float(eigen_min), float(eigen_max), int(dim))) @ basis.T
    x_star = rng.integers(x_min, x_max + 1, size=int(dim))
    X = rng.integers(x_min, x_max + 1, size=(int(K), int(dim))).astype(np.float32)
    d = X - x_star
    y = np.einsum("bi,ij,bj->b", d, Q, d)
    if float(noise_std) != 0.0:
        y = y + float(noise_std) * rng.normal(size=int(K))
    gt = {"type": "quadratic", "Q": Q.astype(np.float32), "x_star": x_star.astype(np.int64)}
    return torch.as_tensor(X), torch.as_tensor(y.astype(np.float32)), gt


def make_resource_allocation_dataset(
    K: int,
    num_nodes: int,
    c_min: int,
    c_max: int,
    x_max: int,
    seed: int = 0,
):
    rng = np.random.default_rng(int(seed))
    n = int(num_nodes)
    C = rng.integers(int(c_min), int(c_max) + 1, size=(n, n)).astype(np.float32)
    X = rng.integers(0, int(x_max) + 1, size=(int(K), n), dtype=np.int32)
    y = np.zeros((int(K),), dtype=np.float32)
    col_map = np.repeat(np.arange(n), int(x_max))
    C_cols = C[:, col_map]
    R = int(col_map.size)
    for k in range(int(K)):
        x = X[k]
        while x.sum() == 0:
            x = rng.integers(0, int(x_max) + 1, size=n, dtype=np.int32)
            X[k] = x
        row_idx = np.repeat(np.arange(n), x)
        m = int(row_idx.size)
        cost_rect = C_cols[row_idx, :]
        cost_sq = np.vstack([cost_rect, np.zeros((R - m, R), dtype=np.float32)]) if m < R else cost_rect
        rows, cols = linear_sum_assignment(cost_sq)
        real = rows < m
        y[k] = cost_sq[rows[real], cols[real]].sum()
    gt = {"type": "resource_allocation", "C": C.astype(np.float32), "x_max": int(x_max)}
    return torch.as_tensor(X.astype(np.float32)), torch.as_tensor(y), gt


def make_mdvsp_dataset(
    K: int,
    filename: str | Path,
    x_min,
    x_max,
    seed: int = 0,
    max_trips=None,
    max_succ=None,
):
    rng = np.random.default_rng(int(seed))
    lemon = load_lemon()
    with open(filename) as handle:
        m, n, l = map(int, handle.readline().split())
        handle.readline()
        trips = np.loadtxt(handle, max_rows=n, dtype=np.int64)[:max_trips]
        D = np.loadtxt(handle, max_rows=l, dtype=np.int64)

    p, s, q, e = trips.T
    ntr = len(trips)
    SS = 0
    depS = 1 + np.arange(m)
    depT = 1 + m + np.arange(m)
    trS = 1 + 2 * m + np.arange(ntr)
    trT = 1 + 2 * m + ntr + np.arange(ntr)
    TT = 1 + 2 * m + 2 * ntr
    N = TT + 1
    src, dst, cost, cap = [], [], [], []

    for d in range(m):
        src += [SS, int(depT[d])]
        dst += [int(depS[d]), TT]
        cost += [0.0, 0.0]
        cap += [0.0, 0.0]
    idxSS = np.arange(0, 2 * m, 2)
    idxTT = np.arange(1, 2 * m, 2)

    src += trS.tolist()
    dst += trT.tolist()
    cost += [0.0] * ntr
    cap += [1.0] * ntr
    for d in range(m):
        src += [int(depS[d])] * ntr
        dst += trS.tolist()
        cost += (5000 + 10 * D[d, p]).astype(float).tolist()
        cap += [1.0] * ntr
        src += trT.tolist()
        dst += [int(depT[d])] * ntr
        cost += (5000 + 10 * D[q, d]).astype(float).tolist()
        cap += [1.0] * ntr

    order = np.argsort(s)
    p2, s2 = p[order], s[order]
    max_succ_eff = ntr if max_succ is None else int(max_succ)
    for i in range(ntr):
        travel = D[q[i], p2]
        feas = np.flatnonzero(s2 >= e[i] + travel)[:max_succ_eff]
        j = order[feas]
        if j.size:
            src += [int(trT[i])] * int(j.size)
            dst += trS[j].tolist()
            cost += (8 * travel[feas] + 2 * (s[j] - e[i])).astype(float).tolist()
            cap += [1.0] * int(j.size)

    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    cost = np.asarray(cost, dtype=np.float64)
    cap0 = np.asarray(cap, dtype=np.float64)
    X = rng.integers(x_min, np.asarray(x_max) + 1, size=(int(K), m)).astype(np.float64)
    y = np.empty(int(K), dtype=np.float64)
    for k in range(int(K)):
        cap_k = cap0.copy()
        cap_k[idxSS] = X[k]
        cap_k[idxTT] = X[k]
        Fmax = lemon.max_flow(N, src, dst, cap_k, SS, TT)["value"]
        supply = np.zeros(N, dtype=np.float64)
        supply[SS] = Fmax
        supply[TT] = -Fmax
        result = lemon.solve_mcf(N, src, dst, cost, cap_k, supply)
        _require_lemon_optimal(result, "MDVSP dataset solve")
        y[k] = _scalar(result["total_cost"])
    gt = {"type": "mdvsp", "N": int(N), "SS": int(SS), "TT": int(TT), "src": src, "dst": dst, "cost": cost, "cap0": cap0, "idxSS": idxSS, "idxTT": idxTT}
    return torch.as_tensor(X.astype(np.float32)), torch.as_tensor(y.astype(np.float32)), gt


def make_dataset(dataset_type: str, dataset_cfg: dict, *, data_dir: str | Path | None = None):
    cfg = dict(dataset_cfg)
    kind = str(dataset_type).lower()
    if kind == "quadratic":
        return make_quadratic_dataset(**cfg)
    if kind in {"assignment", "resource_allocation", "ra"}:
        return make_resource_allocation_dataset(**cfg)
    if kind == "mdvsp":
        filename = Path(cfg["filename"])
        if not filename.exists() and data_dir is not None:
            filename = Path(data_dir) / filename.name
        cfg["filename"] = filename
        return make_mdvsp_dataset(**cfg)
    raise ValueError(f"unknown dataset_type={dataset_type}")
