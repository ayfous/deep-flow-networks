from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import DFN, LSET, MLP, load_lemon


def _scalar(value) -> float:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size != 1:
        raise ValueError(f"expected one scalar value, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def _integer_solution(x, lower=None, upper=None, dtype=float):
    arr = np.rint(np.asarray(x, dtype=float).reshape(-1))
    if lower is not None:
        arr = np.maximum(arr, np.asarray(lower, dtype=float))
    if upper is not None:
        arr = np.minimum(arr, np.asarray(upper, dtype=float))
    return arr.astype(dtype)


def _require_lemon_optimal(result: dict, context: str) -> None:
    if "status" not in result:
        raise RuntimeError(f"{context} did not return a LEMON status")
    status = np.asarray(result["status"], dtype=int).reshape(-1)
    if status.size == 0 or not np.all(status == 1):
        raise RuntimeError(f"{context} failed with LEMON status {status.tolist()}")


def _gurobi():
    import gurobipy as gp
    from gurobipy import GRB

    return gp, GRB


def _new_gurobi_model(gp, name: str):
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model(name, env=env)
    model._dfn_gurobi_env = env
    return model


def _configure_gurobi_logging(model, verbose: bool, log_file=None, live_log=None) -> Path | None:
    if log_file is None and live_log is None:
        model.Params.OutputFlag = int(bool(verbose))
        return None
    log_path = Path(log_file) if log_file is not None else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    model.Params.LogToConsole = 0
    model.Params.OutputFlag = 1
    return log_path


def _result_path(path, base_dir):
    if path is None:
        return None
    path = Path(path)
    try:
        return str(path.relative_to(Path(base_dir)))
    except ValueError:
        return str(path)


def _optimize(model, GRB, *, log_file=None, live_log=None) -> None:
    log_handle = None
    if log_file is not None:
        log_handle = Path(log_file).open("w")

    def callback(gurobi_model, where):
        if where != GRB.Callback.MESSAGE:
            return
        message = gurobi_model.cbGet(GRB.Callback.MSG_STRING)
        if log_handle is not None:
            log_handle.write(message)
            log_handle.flush()
        if live_log is not None:
            live_log(message)

    try:
        if log_handle is not None or live_log is not None:
            model.optimize(callback)
        else:
            model.optimize()
    finally:
        if hasattr(live_log, "finish"):
            live_log.finish()
        if log_handle is not None:
            log_handle.close()


def scaler_np(scaler: dict):
    x_mean = scaler["x_mean"].detach().cpu().numpy().reshape(-1)
    x_std = scaler["x_std"].detach().cpu().numpy().reshape(-1)
    y_mean = float(scaler["y_mean"].detach().cpu())
    y_std = float(scaler["y_std"].detach().cpu())
    return x_mean, x_std, y_mean, y_std


def eval_true_obj(gt: dict, x) -> float:
    kind = gt.get("type")
    x = np.asarray(x, dtype=float).reshape(-1)
    if kind == "quadratic":
        Q = np.asarray(gt["Q"], dtype=float)
        x_star = np.asarray(gt["x_star"], dtype=float).reshape(-1)
        d = x - x_star
        return float(d @ Q @ d)
    if kind == "resource_allocation":
        C = np.asarray(gt["C"], dtype=float)
        x_max = int(gt["x_max"])
        x_int = _integer_solution(x, lower=0, upper=x_max, dtype=int)
        col_map = np.repeat(np.arange(C.shape[1]), x_max)
        C_cols = C[:, col_map]
        row_idx = np.repeat(np.arange(C.shape[0]), x_int)
        if row_idx.size == 0:
            return 0.0
        cost_rect = C_cols[row_idx, :]
        R = int(col_map.size)
        cost_sq = np.vstack([cost_rect, np.zeros((R - row_idx.size, R))]) if row_idx.size < R else cost_rect
        rows, cols = __import__("scipy.optimize").optimize.linear_sum_assignment(cost_sq)
        real = rows < row_idx.size
        return float(cost_sq[rows[real], cols[real]].sum())
    if kind == "mdvsp":
        lemon = load_lemon()
        N = int(gt["N"])
        SS = int(gt["SS"])
        TT = int(gt["TT"])
        src = np.asarray(gt["src"], np.int64)
        dst = np.asarray(gt["dst"], np.int64)
        cost = np.asarray(gt["cost"], float)
        cap = np.asarray(gt["cap0"], float).copy()
        idxSS = np.asarray(gt["idxSS"], np.int64)
        idxTT = np.asarray(gt["idxTT"], np.int64)
        x_int = _integer_solution(x, lower=0, dtype=float)
        if x_int.size != idxSS.size:
            raise ValueError(f"expected MDVSP decision vector of length {idxSS.size}, got {x_int.size}")
        cap[idxSS] = x_int
        cap[idxTT] = x_int
        Fmax = _scalar(lemon.max_flow(N, src, dst, cap, SS, TT)["value"])
        supply = np.zeros(N, dtype=np.float64)
        supply[SS] = Fmax
        supply[TT] = -Fmax
        result = lemon.solve_mcf(N, src, dst, cost, cap, supply)
        _require_lemon_optimal(result, "MDVSP true-objective solve")
        return _scalar(result["total_cost"])
    raise ValueError(f"unknown ground truth type={kind}")


def solve_true_opt_quadratic(gt: dict, x_min, x_max, sum_eq: int, *, time_limit: float | None = None, seed: int | None = None, verbose: bool = False, log_file=None, live_log=None):
    gp, GRB = _gurobi()
    Q = np.asarray(gt["Q"], dtype=float)
    x_star = np.asarray(gt["x_star"], dtype=float).reshape(-1)
    dim = int(x_star.shape[0])
    model = _new_gurobi_model(gp, "gt_quadratic")
    log_path = _configure_gurobi_logging(model, verbose, log_file, live_log)
    model.Params.Threads = 1
    if seed is not None:
        model.Params.Seed = int(seed)
    if time_limit is not None:
        model.Params.TimeLimit = float(time_limit)
    x = model.addVars(dim, vtype=GRB.INTEGER, name="x")
    for i in range(dim):
        x[i].LB = int(x_min[i])
        x[i].UB = int(x_max[i])
    model.addConstr(gp.quicksum(x[i] for i in range(dim)) == int(sum_eq))
    obj = gp.quicksum(float(Q[i, j]) * (x[i] - float(x_star[i])) * (x[j] - float(x_star[j])) for i in range(dim) for j in range(dim))
    model.setObjective(obj, GRB.MINIMIZE)
    _optimize(model, GRB, log_file=log_path, live_log=live_log)
    if model.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        raise RuntimeError(f"ground-truth quadratic solve failed with status {model.Status}")
    if model.SolCount == 0:
        return None, float("nan"), {"status": int(model.Status), "runtime": float(model.Runtime), "has_solution": False}
    x_sol = np.array([int(round(x[i].X)) for i in range(dim)], dtype=int)
    return x_sol, float(model.ObjVal), {"status": int(model.Status), "runtime": float(model.Runtime), "has_solution": True}


def solve_true_opt_resource_allocation(gt: dict, x_min, x_max, sum_eq: int, *, time_limit: float | None = None, seed: int | None = None, verbose: bool = False, log_file=None, live_log=None):
    gp, GRB = _gurobi()
    C = np.asarray(gt["C"], float)
    n_rows, n_cols = C.shape
    right_cap = int(gt.get("x_max", int(np.max(x_max))))
    model = _new_gurobi_model(gp, "gt_resource_allocation")
    log_path = _configure_gurobi_logging(model, verbose, log_file, live_log)
    model.Params.Threads = 1
    if seed is not None:
        model.Params.Seed = int(seed)
    if time_limit is not None:
        model.Params.TimeLimit = float(time_limit)
    f = model.addVars(n_rows, n_cols, vtype=GRB.INTEGER, lb=0.0, name="f")
    for i in range(n_rows):
        model.addConstr(gp.quicksum(f[i, j] for j in range(n_cols)) >= int(x_min[i]))
        model.addConstr(gp.quicksum(f[i, j] for j in range(n_cols)) <= int(x_max[i]))
    for j in range(n_cols):
        model.addConstr(gp.quicksum(f[i, j] for i in range(n_rows)) <= right_cap)
    model.addConstr(gp.quicksum(f[i, j] for i in range(n_rows) for j in range(n_cols)) == int(sum_eq))
    model.setObjective(gp.quicksum(float(C[i, j]) * f[i, j] for i in range(n_rows) for j in range(n_cols)), GRB.MINIMIZE)
    _optimize(model, GRB, log_file=log_path, live_log=live_log)
    if model.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        raise RuntimeError(f"ground-truth resource-allocation solve failed with status {model.Status}")
    x_sol = np.array([int(round(sum(f[i, j].X for j in range(n_cols)))) for i in range(n_rows)], dtype=int)
    return x_sol, float(model.ObjVal), {"status": int(model.Status), "runtime": float(model.Runtime), "has_solution": model.SolCount > 0}


def solve_true_opt_mdvsp(gt: dict, x_min, x_max, sum_eq: int, *, time_limit: float | None = None, seed: int | None = None, verbose: bool = False, log_file=None, live_log=None):
    gp, GRB = _gurobi()
    N = int(gt["N"])
    SS = int(gt["SS"])
    TT = int(gt["TT"])
    src = np.asarray(gt["src"], np.int64)
    dst = np.asarray(gt["dst"], np.int64)
    cost = np.asarray(gt["cost"], float)
    cap0 = np.asarray(gt["cap0"], float)
    idxSS = np.asarray(gt["idxSS"], np.int64)
    idxTT = np.asarray(gt["idxTT"], np.int64)
    E = int(src.shape[0])
    k = int(idxSS.shape[0])
    out_edges = [[] for _ in range(N)]
    in_edges = [[] for _ in range(N)]
    for e in range(E):
        out_edges[int(src[e])].append(e)
        in_edges[int(dst[e])].append(e)
    var_arc_to_i = {int(idxSS[i]): i for i in range(k)}
    var_arc_to_i.update({int(idxTT[i]): i for i in range(k)})
    model = _new_gurobi_model(gp, "gt_mdvsp")
    log_path = _configure_gurobi_logging(model, verbose, log_file, live_log)
    model.Params.Threads = 1
    model.Params.NonConvex = 2
    if seed is not None:
        model.Params.Seed = int(seed)
    if time_limit is not None:
        model.Params.TimeLimit = float(time_limit)
    x = model.addVars(k, vtype=GRB.INTEGER, name="x")
    for i in range(k):
        x[i].LB = int(x_min[i])
        x[i].UB = int(x_max[i])
    model.addConstr(gp.quicksum(x[i] for i in range(k)) == int(sum_eq))
    f = model.addVars(E, vtype=GRB.CONTINUOUS, lb=0.0, name="f")
    for e in range(E):
        if e in var_arc_to_i:
            model.addConstr(f[e] <= x[var_arc_to_i[e]])
        else:
            model.addConstr(f[e] <= float(cap0[e]))
    F = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="F")
    for v in range(N):
        rhs = F if v == SS else (-F if v == TT else 0.0)
        model.addConstr(gp.quicksum(f[e] for e in out_edges[v]) - gp.quicksum(f[e] for e in in_edges[v]) == rhs)
    y = model.addVars(N, vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="y")
    model.addConstr(y[SS] == 1.0)
    model.addConstr(y[TT] == 0.0)
    z = model.addVars(E, vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="z")
    for e in range(E):
        model.addConstr(z[e] >= y[int(src[e])] - y[int(dst[e])])
    dual_obj = gp.QuadExpr()
    for e in range(E):
        dual_obj += x[var_arc_to_i[e]] * z[e] if e in var_arc_to_i else float(cap0[e]) * z[e]
    model.addConstr(F == dual_obj)
    model.setObjective(gp.quicksum(float(cost[e]) * f[e] for e in range(E)), GRB.MINIMIZE)
    _optimize(model, GRB, log_file=log_path, live_log=live_log)
    if model.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        raise RuntimeError(f"ground-truth MDVSP solve failed with status {model.Status}")
    x_sol = np.array([int(round(x[i].X)) for i in range(k)], dtype=int)
    return x_sol, float(model.ObjVal), {"status": int(model.Status), "runtime": float(model.Runtime), "F": float(F.X), "has_solution": model.SolCount > 0}


def solve_true_opt(gt: dict, x_min, x_max, sum_eq: int, **kwargs):
    kind = gt.get("type")
    if kind == "quadratic":
        return solve_true_opt_quadratic(gt, x_min, x_max, sum_eq, **kwargs)
    if kind == "resource_allocation":
        return solve_true_opt_resource_allocation(gt, x_min, x_max, sum_eq, **kwargs)
    if kind == "mdvsp":
        return solve_true_opt_mdvsp(gt, x_min, x_max, sum_eq, **kwargs)
    raise ValueError(f"unknown ground truth type={kind}")


def solve_dfn_ip(model: DFN, scaler: dict, x_min, x_max, sum_eq: int, *, time_limit: float | None = None, seed: int | None = None, verbose: bool = False, log_file=None, live_log=None):
    gp, GRB = _gurobi()
    x_min = np.asarray(x_min, dtype=float).ravel()
    x_max = np.asarray(x_max, dtype=float).ravel()
    dim = int(x_min.size)
    x_mean, x_std, y_mean, y_std = scaler_np(scaler)
    cost = np.r_[model.cost_raw.detach().cpu().numpy(), model.cost_fixed.detach().cpu().numpy()]
    cap = np.r_[torch.round(F.softplus(model.cap_raw.detach())).cpu().numpy(), model.cap_fixed.detach().cpu().numpy()]
    A = model.A.detach().cpu().numpy()
    if isinstance(model.A, torch.nn.Parameter):
        A = np.round(A)
    b = np.round(model.b_raw.detach().cpu().numpy())
    src = model.src.detach().cpu().numpy().astype(int)
    dst = model.dst.detach().cpu().numpy().astype(int)
    boundary = model.boundary.detach().cpu().numpy().astype(int)
    fix_node = int(model.fix_node)
    n_nodes = int(model.n)
    n_arcs = int(src.size)
    outgoing = [[] for _ in range(n_nodes)]
    incoming = [[] for _ in range(n_nodes)]
    for e in range(n_arcs):
        outgoing[src[e]].append(e)
        incoming[dst[e]].append(e)
    mip = _new_gurobi_model(gp, "dfn_ip")
    log_path = _configure_gurobi_logging(mip, verbose, log_file, live_log)
    mip.Params.Threads = 1
    if seed is not None:
        mip.Params.Seed = int(seed)
    if time_limit is not None:
        mip.Params.TimeLimit = float(time_limit)
    x = mip.addVars(dim, lb=x_min.tolist(), ub=x_max.tolist(), vtype=GRB.INTEGER, name="x")
    f = mip.addVars(n_arcs, lb=0.0, ub=cap.tolist(), vtype=GRB.CONTINUOUS, name="f")
    mip.addConstr(gp.quicksum(x[i] for i in range(dim)) == int(sum_eq))
    xm_over_xs = x_mean / x_std
    supply = [0] * n_nodes
    boundary_exprs = []
    for row, node in enumerate(boundary):
        const = float(b[row] - (A[row] * xm_over_xs).sum())
        expr = const + gp.quicksum((A[row, j] / x_std[j]) * x[j] for j in range(dim) if A[row, j] != 0)
        supply[node] = expr
        boundary_exprs.append(expr)
    supply[fix_node] = -gp.quicksum(boundary_exprs)
    for node in range(n_nodes):
        mip.addConstr(gp.quicksum(f[e] for e in outgoing[node]) - gp.quicksum(f[e] for e in incoming[node]) == supply[node])
    flow_cost = gp.quicksum(float(cost[e]) * f[e] for e in range(n_arcs))
    mip.setObjective((float(model.alpha) * flow_cost + float(model.beta)) * y_std + y_mean, GRB.MINIMIZE)
    _optimize(mip, GRB, log_file=log_path, live_log=live_log)
    if mip.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        raise RuntimeError(f"DFN IP solve failed with status {mip.Status}")
    if mip.SolCount == 0:
        return None, float("nan"), {"status": int(mip.Status), "runtime": float(mip.Runtime), "gap": getattr(mip, "MIPGap", None), "has_solution": False}
    x_sol = _integer_solution([x[i].X for i in range(dim)], lower=x_min, upper=x_max, dtype=int)
    return x_sol, float(mip.ObjVal), {"status": int(mip.Status), "runtime": float(mip.Runtime), "gap": getattr(mip, "MIPGap", None), "has_solution": True}


def solve_mlp_ip(model: MLP, scaler: dict, x_min, x_max, sum_eq: int, *, time_limit: float | None = None, seed: int | None = None, verbose: bool = False, log_file=None, live_log=None):
    gp, GRB = _gurobi()
    x_min = np.asarray(x_min, dtype=float).ravel()
    x_max = np.asarray(x_max, dtype=float).ravel()
    dim = int(x_min.size)
    x_mean, x_std, y_mean, y_std = scaler_np(scaler)
    linears = [layer for layer in model.net if isinstance(layer, torch.nn.Linear)]
    W = [layer.weight.detach().cpu().numpy().astype(float) for layer in linears]
    b = [layer.bias.detach().cpu().numpy().astype(float) for layer in linears]
    W[0] = W[0] / x_std[None, :]
    b[0] = b[0] - W[0] @ x_mean
    u = np.maximum(np.abs(x_min), np.abs(x_max))
    bounds = []
    for k in range(len(W) - 1):
        U = np.abs(W[k]) @ u + np.abs(b[k])
        bounds.append((-U, U))
        u = np.maximum(0.0, U)
    mip = _new_gurobi_model(gp, "mlp_ip")
    log_path = _configure_gurobi_logging(mip, verbose, log_file, live_log)
    mip.Params.Threads = 1
    if seed is not None:
        mip.Params.Seed = int(seed)
    if time_limit is not None:
        mip.Params.TimeLimit = float(time_limit)
    x = mip.addVars(dim, lb=x_min.tolist(), ub=x_max.tolist(), vtype=GRB.INTEGER, name="x")
    mip.addConstr(gp.quicksum(x[i] for i in range(dim)) == int(sum_eq))
    prev = [x[i] for i in range(dim)]
    for k in range(len(W) - 1):
        lower, upper = bounds[k]
        width = W[k].shape[0]
        a = [mip.addVar(lb=float(lower[j]), ub=float(upper[j]), name=f"a{k}_{j}") for j in range(width)]
        z = [mip.addVar(lb=0.0, ub=float(max(0.0, upper[j])), name=f"z{k}_{j}") for j in range(width)]
        for j in range(width):
            mip.addConstr(a[j] == b[k][j] + gp.quicksum(W[k][j, i] * prev[i] for i in range(len(prev))))
            Lj, Uj = float(lower[j]), float(upper[j])
            if Uj <= 0.0:
                mip.addConstr(z[j] == 0.0)
            elif Lj >= 0.0:
                mip.addConstr(z[j] == a[j])
            else:
                s = mip.addVar(vtype=GRB.BINARY, name=f"s{k}_{j}")
                mip.addConstr(z[j] >= a[j])
                mip.addConstr(z[j] >= 0.0)
                mip.addConstr(z[j] <= Uj * s)
                mip.addConstr(z[j] <= a[j] - Lj * (1 - s))
        prev = z
    y_norm = mip.addVar(lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="y_norm")
    mip.addConstr(y_norm == b[-1][0] + gp.quicksum(W[-1][0, i] * prev[i] for i in range(len(prev))))
    mip.setObjective(y_std * y_norm + y_mean, GRB.MINIMIZE)
    _optimize(mip, GRB, log_file=log_path, live_log=live_log)
    if mip.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        raise RuntimeError(f"MLP IP solve failed with status {mip.Status}")
    if mip.SolCount == 0:
        return None, float("nan"), {"status": int(mip.Status), "runtime": float(mip.Runtime), "gap": getattr(mip, "MIPGap", None), "has_solution": False}
    x_sol = _integer_solution([x[i].X for i in range(dim)], lower=x_min, upper=x_max, dtype=int)
    return x_sol, float(mip.ObjVal), {"status": int(mip.Status), "runtime": float(mip.Runtime), "gap": getattr(mip, "MIPGap", None), "has_solution": True}


def solve_lset_ip(model: LSET, scaler: dict, x_min, x_max, sum_eq: int, *, time_limit: float | None = None, seed: int | None = None, verbose: bool = False, log_file=None, live_log=None):
    gp, GRB = _gurobi()
    x_min = np.asarray(x_min, dtype=float).ravel()
    x_max = np.asarray(x_max, dtype=float).ravel()
    dim = int(x_min.size)
    x_mean, x_std, y_mean, y_std = scaler_np(scaler)
    A = model.A.detach().cpu().numpy().astype(float)
    b = model.b.detach().cpu().numpy().astype(float)
    T = float(model.T)
    A_eff = A / x_std[None, :]
    b_eff = b - (A_eff @ x_mean)
    pieces = int(A_eff.shape[0])
    lin_lo = np.empty(pieces, dtype=float)
    lin_hi = np.empty(pieces, dtype=float)
    for k in range(pieces):
        a = A_eff[k]
        lo = b_eff[k]
        hi = b_eff[k]
        pos = a >= 0
        lo += (a[pos] * x_min[pos]).sum() + (a[~pos] * x_max[~pos]).sum()
        hi += (a[pos] * x_max[pos]).sum() + (a[~pos] * x_min[~pos]).sum()
        lin_lo[k] = lo
        lin_hi[k] = hi
    z_lo = lin_lo / T
    z_hi = lin_hi / T
    m_lo = float(np.max(z_lo))
    m_hi = float(np.max(z_hi))
    w_lo = float(np.min(z_lo - m_hi))
    s_lo = max(1e-12, pieces * float(np.exp(max(-700.0, w_lo))))
    s_hi = float(pieces)
    v_lo = float(np.log(s_lo))
    v_hi = float(np.log(s_hi))
    y_norm_lo = float(T * (m_lo + v_lo))
    y_norm_hi = float(T * (m_hi + v_hi))
    y_lo = float(y_std * y_norm_lo + y_mean)
    y_hi = float(y_std * y_norm_hi + y_mean)
    mip = _new_gurobi_model(gp, "lset_ip")
    log_path = _configure_gurobi_logging(mip, verbose, log_file, live_log)
    mip.Params.Threads = 1
    if seed is not None:
        mip.Params.Seed = int(seed)
    if time_limit is not None:
        mip.Params.TimeLimit = float(time_limit)
    mip.Params.FuncNonlinear = 1
    mip.Params.FeasibilityTol = 1e-9
    mip.Params.OptimalityTol = 1e-9
    mip.Params.IntFeasTol = 1e-9
    mip.Params.NumericFocus = 3
    x = mip.addVars(dim, lb=x_min.tolist(), ub=x_max.tolist(), vtype=GRB.INTEGER, name="x")
    mip.addConstr(gp.quicksum(x[i] for i in range(dim)) == int(sum_eq))
    z = mip.addVars(pieces, lb=z_lo.tolist(), ub=z_hi.tolist(), vtype=GRB.CONTINUOUS, name="z")
    for k in range(pieces):
        expr = b_eff[k] + gp.quicksum(A_eff[k, j] * x[j] for j in range(dim) if A_eff[k, j] != 0.0)
        mip.addConstr(z[k] == expr / T)
    m = mip.addVar(lb=m_lo, ub=m_hi, vtype=GRB.CONTINUOUS, name="m")
    w = mip.addVars(pieces, lb=w_lo, ub=0.0, vtype=GRB.CONTINUOUS, name="w")
    for k in range(pieces):
        mip.addConstr(m >= z[k])
        mip.addConstr(w[k] == z[k] - m)
    u = mip.addVars(pieces, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="u")
    for k in range(pieces):
        mip.addGenConstrExp(w[k], u[k])
    s = mip.addVar(lb=s_lo, ub=s_hi, vtype=GRB.CONTINUOUS, name="s")
    mip.addConstr(s == gp.quicksum(u[k] for k in range(pieces)))
    v = mip.addVar(lb=v_lo, ub=v_hi, vtype=GRB.CONTINUOUS, name="v")
    mip.addGenConstrLog(s, v)
    y_norm = mip.addVar(lb=y_norm_lo, ub=y_norm_hi, vtype=GRB.CONTINUOUS, name="y_norm")
    mip.addConstr(y_norm == T * (m + v))
    y_raw = mip.addVar(lb=y_lo, ub=y_hi, vtype=GRB.CONTINUOUS, name="y_raw")
    mip.addConstr(y_raw == y_std * y_norm + y_mean)
    mip.setObjective(y_raw, GRB.MINIMIZE)
    _optimize(mip, GRB, log_file=log_path, live_log=live_log)
    if mip.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        raise RuntimeError(f"LSET IP solve failed with status {mip.Status}")
    if mip.SolCount == 0:
        return None, float("nan"), {"status": int(mip.Status), "runtime": float(mip.Runtime), "gap": getattr(mip, "MIPGap", None), "has_solution": False}
    x_sol = _integer_solution([x[i].X for i in range(dim)], lower=x_min, upper=x_max, dtype=int)
    return x_sol, float(y_raw.X), {"status": int(mip.Status), "runtime": float(mip.Runtime), "gap": getattr(mip, "MIPGap", None), "has_solution": True}


def solve_model_ip(model_type: str, model, scaler: dict, x_min, x_max, sum_eq: int, **kwargs):
    if model_type == "DFN":
        return solve_dfn_ip(model, scaler, x_min, x_max, sum_eq, **kwargs)
    if model_type == "MLP":
        return solve_mlp_ip(model, scaler, x_min, x_max, sum_eq, **kwargs)
    if model_type == "LSET":
        return solve_lset_ip(model, scaler, x_min, x_max, sum_eq, **kwargs)
    raise ValueError(model_type)


def solve_budget_problem(model_type: str, model, scaler: dict, gt: dict, x_min, x_max, sum_eq: int, *, time_limit: float | None = None, seed: int | None = None, verbose: bool = False, log_dir=None, live_log_factory=None, log_label: str | None = None) -> dict:
    log_dir = Path(log_dir) if log_dir is not None else None
    model_log = log_dir / "model_gurobi.log" if log_dir is not None else None
    gt_log = log_dir / "ground_truth_gurobi.log" if log_dir is not None else None
    log_base = log_dir.parent.parent.parent if log_dir is not None else None
    model_live_log = live_log_factory(f"{log_label or model_type} model solve", model_log) if live_log_factory is not None else None
    gt_live_log = live_log_factory(f"{log_label or model_type} ground-truth solve", gt_log) if live_log_factory is not None else None
    start = time.perf_counter()
    x_model, predicted_obj, model_info = solve_model_ip(model_type, model, scaler, x_min, x_max, sum_eq, time_limit=time_limit, seed=seed, verbose=verbose, log_file=model_log, live_log=model_live_log)
    elapsed = time.perf_counter() - start
    x_true, true_opt, gt_info = solve_true_opt(gt, x_min, x_max, sum_eq, time_limit=time_limit, seed=seed, verbose=verbose, log_file=gt_log, live_log=gt_live_log)
    true_at_model = eval_true_obj(gt, x_model) if x_model is not None else float("nan")
    ratio = float(true_at_model / (true_opt + 1e-12)) if x_model is not None and np.isfinite(true_opt) else float("nan")
    return {
        "x_model": x_model.tolist() if x_model is not None else None,
        "predicted_obj": float(predicted_obj) if predicted_obj is not None else float("nan"),
        "solve_time_s": float(elapsed),
        "solver_runtime_s": float(model_info.get("runtime", elapsed)),
        "model_solver_log": _result_path(model_log, log_base),
        "solver_gap": model_info.get("gap"),
        "model_status": model_info.get("status"),
        "model_solve_ok": bool(model_info.get("has_solution", True)),
        "gt_solver_runtime_s": float(gt_info.get("runtime", np.nan)),
        "gt_solver_log": _result_path(gt_log, log_base),
        "true_at_model_solution": float(true_at_model),
        "true_opt": float(true_opt) if true_opt is not None else float("nan"),
        "solution_quality_ratio": ratio,
        "x_true_opt": x_true.tolist() if x_true is not None else None,
        "gt_status": gt_info.get("status"),
        "gt_solve_ok": bool(gt_info.get("has_solution", True)),
    }
