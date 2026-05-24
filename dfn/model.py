from __future__ import annotations

import inspect
import math
import os
import sys
from pathlib import Path

import cppimport
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_TOL = 1e-9
_LEMON = None
def _patch_cppimport_copy_file() -> None:
    try:
        import distutils.file_util as dist_file_util
    except Exception:
        dist_file_util = None

    try:
        from setuptools._distutils import file_util as st_file_util
    except Exception:
        st_file_util = None

    for module in (dist_file_util, st_file_util):
        if module is None:
            continue
        if "dry_run" in inspect.signature(module.copy_file).parameters:
            continue
        original = module.copy_file

        def copy_file_compat(src, dst, preserve_mode=True, preserve_times=True, update=False, link=None, verbose=True, dry_run=False, _original=original):
            del dry_run
            return _original(src, dst, preserve_mode=preserve_mode, preserve_times=preserve_times, update=update, link=link, verbose=verbose)

        module.copy_file = copy_file_compat


def _find_lemon_include_dir() -> Path:
    candidates = [
        os.environ.get("LEMON_INCLUDE_DIR"),
        Path(os.environ["CONDA_PREFIX"]) / "include" if os.environ.get("CONDA_PREFIX") else None,
        Path(sys.prefix) / "include",
        Path("/opt/homebrew/include"),
        Path("/usr/local/include"),
        Path("/usr/include"),
    ]
    for prefix in {os.environ.get("CONDA_PREFIX"), sys.prefix}:
        if prefix:
            candidates.extend(sorted(Path(prefix).glob("pkgs/lemon-*/include"), reverse=True))
    for candidate in candidates:
        if candidate is None:
            continue
        candidate = Path(candidate)
        if (candidate / "lemon" / "smart_graph.h").exists():
            return candidate
    raise FileNotFoundError("Could not find LEMON headers. Install LEMON or set LEMON_INCLUDE_DIR.")


def load_lemon():
    global _LEMON
    if _LEMON is not None:
        return _LEMON
    _patch_cppimport_copy_file()
    os.environ["LEMON_INCLUDE_DIR"] = str(_find_lemon_include_dir())
    module_path = Path(__file__).resolve().with_name("lemon_mcf.cpp")
    module_dir = str(module_path.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    if hasattr(cppimport, "imp_from_filepath"):
        _LEMON = cppimport.imp_from_filepath(str(module_path))
    else:
        _LEMON = cppimport.imp(module_path.stem)
    return _LEMON


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def identity_like_A(rows: int, cols: int) -> torch.Tensor:
    A = torch.zeros(int(rows), int(cols))
    idx = torch.arange(int(rows))
    A[idx, idx % int(cols)] = 1.0
    return A


def dfn_boundary_rows(layer_sizes) -> int:
    layer_sizes = [int(size) for size in layer_sizes]
    return int(layer_sizes[0]) + int(layer_sizes[-1]) - 1


def count_parameters(model: nn.Module) -> dict:
    total = 0
    trainable = 0
    for param in model.parameters():
        n = int(param.numel())
        total += n
        if param.requires_grad:
            trainable += n
    return {"n_params_total": total, "n_params_trainable": trainable}


class _MCFValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, n_nodes, src, dst, cost, cap, supply):
        n = int(n_nodes)
        src = src.to(dtype=torch.int64).contiguous()
        dst = dst.to(dtype=torch.int64).contiguous()
        cost = cost.contiguous()
        cap = cap.contiguous()
        supply = supply.to(dtype=torch.float64).contiguous()
        if supply.dim() == 1:
            supply = supply.unsqueeze(0)
        m = int(src.numel())
        if dst.numel() != m or cost.numel() != m or cap.numel() != m or supply.dim() != 2 or supply.shape[1] != n:
            raise ValueError("bad min-cost-flow tensor shapes")
        if torch.abs(supply.double().sum(dim=1)).max().item() > _TOL:
            raise ValueError("each supply row must sum to zero")

        def as_np(tensor: torch.Tensor, dtype):
            return tensor.detach().cpu().contiguous().numpy().astype(dtype, copy=False)

        out = load_lemon().solve_mcf(
            n,
            as_np(src.view(-1), np.int64),
            as_np(dst.view(-1), np.int64),
            as_np(cost.view(-1), np.float64),
            as_np(cap.view(-1), np.float64),
            as_np(supply, np.float64),
            float(_TOL),
        )
        status = np.asarray(out["status"], dtype=np.int64).reshape(-1)
        if not np.all(status == 1):
            raise RuntimeError(f"LEMON failed with status={status.tolist()}")
        ctx.flow = np.asarray(out["flow"], dtype=np.float64)
        ctx.potential = np.asarray(out["potential"], dtype=np.float64)
        ctx.reduced_cost = np.asarray(out["reduced_cost"], dtype=np.float64)
        ctx.at_capacity = np.asarray(out["at_capacity"], dtype=bool)
        return cost.new_tensor(np.asarray(out["total_cost"], dtype=np.float64)).reshape(supply.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        device = grad_output.device
        dtype = grad_output.dtype
        flow = torch.as_tensor(ctx.flow, device=device, dtype=dtype)
        potential = torch.as_tensor(ctx.potential, device=device, dtype=dtype)
        reduced_cost = torch.as_tensor(ctx.reduced_cost, device=device, dtype=dtype)
        at_capacity = torch.as_tensor(ctx.at_capacity, device=device, dtype=torch.bool)
        grad_output = grad_output.reshape(-1, 1)
        grad_cost = (flow * grad_output).sum(dim=0)
        grad_cap = (torch.where(at_capacity, reduced_cost, torch.zeros_like(reduced_cost)) * grad_output).sum(dim=0)
        grad_supply = (potential.mean(dim=1, keepdim=True) - potential) * grad_output
        return None, None, None, grad_cost, grad_cap, grad_supply


class DFN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        layer_sizes,
        A_fixed=None,
        A_init=None,
        alpha: float = 1e-6,
        beta: float = 0.0,
        big_cost: float = 1e6,
        big_cap: float = 1e6,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.layer_sizes = tuple(int(size) for size in layer_sizes)
        if len(self.layer_sizes) < 2:
            raise ValueError("Need len(layer_sizes)>=2")

        self.n = int(sum(self.layer_sizes))
        if self.n <= 0:
            raise ValueError("invalid layer sizes")

        layers = []
        offset = 0
        for size in self.layer_sizes:
            layers.append(torch.arange(offset, offset + size, dtype=torch.long))
            offset += size

        first = layers[0]
        last = layers[-1]
        self.fix_node = int(last[-1].item())
        boundary = torch.cat([first, last[:-1]], 0)
        self.register_buffer("boundary", boundary)

        def bipartite(u: torch.Tensor, v: torch.Tensor):
            return u.repeat_interleave(int(v.numel())), v.repeat(int(u.numel()))

        sf, tf, sb, tb = [], [], [], []
        for i in range(len(self.layer_sizes) - 1):
            s, t = bipartite(layers[i], layers[i + 1])
            sf.append(s)
            tf.append(t)
            s, t = bipartite(layers[i + 1], layers[i])
            sb.append(s)
            tb.append(t)

        src_param = torch.cat([torch.cat(sf, 0), torch.cat(sb, 0)], 0)
        dst_param = torch.cat([torch.cat(tf, 0), torch.cat(tb, 0)], 0)
        if src_param.numel() == 0:
            raise ValueError("no learnable arcs")

        s1, t1 = bipartite(first, last)
        s2, t2 = bipartite(last, first)
        src_fixed = torch.cat([s1, s2], 0)
        dst_fixed = torch.cat([t1, t2], 0)
        fixed_count = int(src_fixed.numel())

        self.register_buffer("src", torch.cat([src_param, src_fixed], 0))
        self.register_buffer("dst", torch.cat([dst_param, dst_fixed], 0))
        self.register_buffer("cap_fixed", torch.full((fixed_count,), float(big_cap), dtype=torch.float32))
        self.register_buffer("cost_fixed", torch.full((fixed_count,), float(big_cost), dtype=torch.float32))

        learnable_count = int(src_param.numel())
        boundary_count = int(boundary.numel())
        self.cap_raw = nn.Parameter(torch.zeros(learnable_count) + 0.542)
        self.cost_raw = nn.Parameter(torch.randn(learnable_count) + 1.0)
        self.b_raw = nn.Parameter(torch.zeros(boundary_count))

        if A_fixed is not None and A_init is not None:
            raise ValueError("pass at most one of A_fixed and A_init")
        A0 = identity_like_A(boundary_count, int(input_dim))
        if A_fixed is not None:
            A_ref = torch.as_tensor(A_fixed, dtype=torch.float32)
            if tuple(A_ref.shape) != (boundary_count, int(input_dim)):
                raise ValueError(f"A_fixed must have shape {(boundary_count, int(input_dim))}")
            self.register_buffer("A", A_ref.clone())
            self.register_buffer("A_reference", A_ref.clone())
        elif A_init is not None:
            A_ref = torch.as_tensor(A_init, dtype=torch.float32)
            if tuple(A_ref.shape) != (boundary_count, int(input_dim)):
                raise ValueError(f"A_init must have shape {(boundary_count, int(input_dim))}")
            self.A = nn.Parameter(A_ref.clone())
            self.register_buffer("A_reference", A_ref.clone())
        else:
            self.A = nn.Parameter(A0)
            self.register_buffer("A_reference", A0.clone())

    def rounded_A(self) -> torch.Tensor:
        if isinstance(self.A, nn.Parameter):
            return _ste_round(self.A)
        return self.A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_output = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze_output = True
        if x.dim() != 2:
            raise ValueError("DFN expects input shape (batch, d)")
        cap = torch.cat([_ste_round(F.softplus(self.cap_raw)), self.cap_fixed.to(device=x.device, dtype=x.dtype)], 0)
        cost = torch.cat([self.cost_raw, self.cost_fixed.to(device=x.device, dtype=x.dtype)], 0)
        b = _ste_round(self.b_raw)
        A = self.rounded_A()
        supply = torch.zeros(int(x.shape[0]), self.n, device=x.device, dtype=torch.float64)
        supply[:, self.boundary] = x.double() @ A.double().t() + b.double()
        supply[:, self.fix_node] = -supply.sum(dim=1)
        out = self.alpha * _MCFValue.apply(self.n, self.src, self.dst, cost, cap, supply) + self.beta
        return out.squeeze(0) if squeeze_output else out


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims):
        super().__init__()
        dims = [int(in_dim), *[int(h) for h in hidden_dims], 1]
        layers = []
        for fan_in, fan_out in zip(dims[:-2], dims[1:-1]):
            layers.extend([nn.Linear(fan_in, fan_out), nn.ReLU()])
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LSET(nn.Module):
    def __init__(self, in_dim: int, n_pieces: int, T: float = 0.05):
        super().__init__()
        self.T = float(T)
        if self.T == 0.0:
            raise ValueError("T must be nonzero")
        self.A = nn.Parameter(torch.randn(int(n_pieces), int(in_dim)) / math.sqrt(float(in_dim)))
        self.b = nn.Parameter(torch.zeros(int(n_pieces)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = (x @ self.A.t() + self.b) / self.T
        return self.T * torch.logsumexp(logits, dim=-1)


def build_model(model_type: str, model_cfg: dict) -> nn.Module:
    if model_type == "DFN":
        return DFN(**model_cfg)
    if model_type == "MLP":
        return MLP(**model_cfg)
    if model_type == "LSET":
        return LSET(**model_cfg)
    raise ValueError(model_type)
