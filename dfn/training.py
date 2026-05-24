from __future__ import annotations

from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def set_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def worker_seed_init(_: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def split_dataset(X: torch.Tensor, y: torch.Tensor, *, val_frac: float, test_frac: float, seed: int):
    total = int(X.shape[0])
    n_test = int(round(float(test_frac) * total))
    n_val = int(round(float(val_frac) * total))
    n_train = total - n_val - n_test
    if n_train <= 0:
        raise ValueError("validation/test split leaves no training points")
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(int(seed)))
    i_train = perm[:n_train]
    i_val = perm[n_train:n_train + n_val]
    i_test = perm[n_train + n_val:]
    return (X[i_train], y[i_train]), (X[i_val], y[i_val]), (X[i_test], y[i_test])


def fit_scaler(X_train: torch.Tensor, y_train: torch.Tensor, *, eps: float = 1e-8) -> dict:
    x_mean = X_train.mean(0, keepdim=True)
    x_std = X_train.std(0, unbiased=False, keepdim=True)
    x_std = torch.where(x_std < float(eps), torch.ones_like(x_std), x_std)
    y_mean = y_train.mean()
    y_std = y_train.std(unbiased=False).clamp_min(float(eps))
    return {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}


def apply_scaler(X: torch.Tensor, y: torch.Tensor, scaler: dict):
    return (X - scaler["x_mean"]) / scaler["x_std"], (y - scaler["y_mean"]) / scaler["y_std"]


def prepare_data(X: torch.Tensor, y: torch.Tensor, train_cfg: dict) -> dict:
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_dataset(
        X,
        y,
        val_frac=float(train_cfg["val_frac"]),
        test_frac=float(train_cfg["test_frac"]),
        seed=int(train_cfg["seed"]),
    )
    scaler = fit_scaler(Xtr, ytr, eps=float(train_cfg.get("eps", 1e-8)))
    Xtrn, ytrn = apply_scaler(Xtr, ytr, scaler)
    Xvan, yvan = apply_scaler(Xva, yva, scaler)
    Xten, yten = apply_scaler(Xte, yte, scaler)
    return {
        "Xtr_raw": Xtr,
        "ytr_raw": ytr,
        "Xva_raw": Xva,
        "yva_raw": yva,
        "Xte_raw": Xte,
        "yte_raw": yte,
        "Xtr_norm": Xtrn,
        "ytr_norm": ytrn,
        "Xva_norm": Xvan,
        "yva_norm": yvan,
        "Xte_norm": Xten,
        "yte_norm": yten,
        "scaler": scaler,
    }


@torch.no_grad()
def normalized_mse(model, loader: DataLoader, device: str) -> float:
    model.eval()
    total = 0.0
    count = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb).reshape(-1)
        total += float(F.mse_loss(pred, yb, reduction="sum").item())
        count += int(yb.numel())
    return total / max(1, count)


@torch.no_grad()
def predict(model, X_raw: torch.Tensor, scaler: dict, device: str = "cpu", *, chunk: int = 4096) -> torch.Tensor:
    model.eval()
    x_mean = scaler["x_mean"].to(device)
    x_std = scaler["x_std"].to(device)
    y_mean = scaler["y_mean"].to(device)
    y_std = scaler["y_std"].to(device)
    X_raw = X_raw.to(device=device, dtype=torch.float32)
    preds = []
    for i in range(0, int(X_raw.shape[0]), int(chunk)):
        X_batch = X_raw[i:i + chunk]
        y_norm = model((X_batch - x_mean) / x_std).reshape(-1)
        preds.append((y_norm * y_std + y_mean).detach().cpu())
    return torch.cat(preds, 0)


@torch.no_grad()
def raw_mse(model, X_raw: torch.Tensor, y_raw: torch.Tensor, scaler: dict, device: str) -> float:
    pred = predict(model, X_raw, scaler, device)
    return float(torch.mean((pred - y_raw.cpu()) ** 2).item())


def fit(model, X: torch.Tensor, y: torch.Tensor, *, epochs: int = 1000, batch_size: int = 8, lr: float = 1e-2, seed: int = 0, val_frac: float = 0.15, test_frac: float = 0.15, device: str = "cpu", weight_decay: float = 0.0, verbose: bool = False, log_every: int = 1):
    train_cfg = {"epochs": epochs, "batch_size": batch_size, "seed": seed, "val_frac": val_frac, "test_frac": test_frac, "eps": 1e-8, "device": device, "weight_decay": weight_decay}
    data = prepare_data(X, y, train_cfg)
    run = train_model(model, data, train_cfg, lr=lr, verbose=verbose, log_every=log_every)
    return run["model"], data["scaler"], run


def build_optimizer(model, *, lr: float, weight_decay: float = 0.0):
    return torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))


def _atomic_torch_save(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _torch_load(path: str | Path, *, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_training_checkpoint(path: str | Path, *, map_location="cpu") -> dict:
    return _torch_load(path, map_location=map_location)


def _cpu_state_dict(model) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def save_model_artifact(model, data: dict, train_cfg: dict, lr: float, final_model_path: str | Path, *, elapsed_s: float = 0.0, best_epoch: int = 0, train_history=None, val_history=None) -> None:
    _atomic_torch_save(
        {
            "model_state": _cpu_state_dict(model),
            "scaler": data["scaler"],
            "train_cfg": dict(train_cfg),
            "lr": float(lr),
            "best_epoch": int(best_epoch),
            "elapsed_s": float(elapsed_s),
            "train_history": list(train_history or []),
            "val_history": list(val_history or []),
        },
        final_model_path,
    )


def _optimizer_to_device(optimizer, device: str) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _save_training_checkpoint(path, *, epoch, model, optimizer, best_state, best_val, best_epoch, train_history, val_history, checkpoints, loader_generator, elapsed_s) -> None:
    _atomic_torch_save(
        {
            "epoch": int(epoch),
            "model_state": _cpu_state_dict(model),
            "optimizer_state": optimizer.state_dict(),
            "best_state": best_state,
            "best_val": float(best_val),
            "best_epoch": int(best_epoch),
            "train_history": list(train_history),
            "val_history": list(val_history),
            "checkpoints": dict(checkpoints),
            "loader_generator_state": loader_generator.get_state(),
            "elapsed_s": float(elapsed_s),
        },
        path,
    )


def train_model(
    model,
    data: dict,
    train_cfg: dict,
    lr: float,
    *,
    checkpoint_epochs: list[int] | None = None,
    checkpoint_path: str | Path | None = None,
    final_model_path: str | Path | None = None,
    resume: bool = True,
    checkpoint_every: int | None = 50,
    verbose: bool = True,
    log_every: int = 50,
) -> dict:
    device = str(train_cfg.get("device", "cpu"))
    seed = int(train_cfg["seed"])
    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    train_mse_mode = str(train_cfg.get("train_mse_mode", "batch"))
    if train_mse_mode not in {"batch", "loader"}:
        raise ValueError("train_mse_mode must be 'batch' or 'loader'")
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
    final_model_path = Path(final_model_path) if final_model_path is not None else None
    model = model.to(device)
    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(data["Xtr_norm"], data["ytr_norm"]),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        worker_init_fn=worker_seed_init,
    )
    val_loader = DataLoader(TensorDataset(data["Xva_norm"], data["yva_norm"]), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(data["Xte_norm"], data["yte_norm"]), batch_size=batch_size)
    optimizer = build_optimizer(model, lr=lr, weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    checkpoint_epochs = sorted({int(e) for e in (checkpoint_epochs or []) if 1 <= int(e) <= epochs})
    checkpoints = {}
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    train_history = []
    val_history = []
    start_epoch = 1
    elapsed_before = 0.0
    if resume and checkpoint_path is not None and checkpoint_path.exists():
        saved = _torch_load(checkpoint_path, map_location=device)
        model.load_state_dict(saved["model_state"], strict=False)
        optimizer.load_state_dict(saved["optimizer_state"])
        _optimizer_to_device(optimizer, device)
        if "loader_generator_state" in saved:
            loader_generator.set_state(saved["loader_generator_state"].cpu())
        checkpoints = dict(saved.get("checkpoints", {}))
        best_state = saved.get("best_state")
        best_val = float(saved.get("best_val", best_val))
        best_epoch = int(saved.get("best_epoch", best_epoch))
        train_history = list(saved.get("train_history", []))
        val_history = list(saved.get("val_history", []))
        elapsed_before = float(saved.get("elapsed_s", 0.0))
        start_epoch = int(saved.get("epoch", 0)) + 1
        if verbose:
            print(f"resuming from epoch={start_epoch - 1}/{epochs}", flush=True)
    start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            loss = F.mse_loss(model(xb).reshape(-1), yb)
            train_total += float(loss.detach().item()) * int(yb.numel())
            train_count += int(yb.numel())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if train_mse_mode == "batch":
            train_history.append(train_total / max(1, train_count))
        else:
            train_history.append(normalized_mse(model, train_loader, device))
        val_mse = normalized_mse(model, val_loader, device)
        val_history.append(val_mse)
        if np.isfinite(val_mse) and val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch in checkpoint_epochs:
            checkpoints[epoch] = {"state_dict": _cpu_state_dict(model), "train_mse_norm_epoch": float(train_history[-1]), "val_mse_norm_epoch": float(val_mse)}
        should_save = checkpoint_path is not None and (epoch == epochs or epoch in checkpoint_epochs or (checkpoint_every and epoch % int(checkpoint_every) == 0))
        if should_save:
            _save_training_checkpoint(
                checkpoint_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_state=best_state,
                best_val=best_val,
                best_epoch=best_epoch,
                train_history=train_history,
                val_history=val_history,
                checkpoints=checkpoints,
                loader_generator=loader_generator,
                elapsed_s=elapsed_before + time.perf_counter() - start,
            )
        if verbose and (epoch == 1 or epoch % int(log_every) == 0 or epoch == epochs):
            print(f"epoch={epoch}/{epochs} train_mse={train_history[-1]:.6g} val_mse={val_mse:.6g}", flush=True)
    elapsed = elapsed_before + time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    result = {
        "model": model,
        "elapsed_s": elapsed,
        "best_epoch": best_epoch,
        "train_mse_norm": normalized_mse(model, train_loader, device),
        "val_mse_norm": normalized_mse(model, val_loader, device),
        "best_val_mse_norm": best_val,
        "test_mse_norm": normalized_mse(model, test_loader, device),
        "train_mse_raw": raw_mse(model, data["Xtr_raw"], data["ytr_raw"], data["scaler"], device),
        "val_mse_raw": raw_mse(model, data["Xva_raw"], data["yva_raw"], data["scaler"], device),
        "test_mse_raw": raw_mse(model, data["Xte_raw"], data["yte_raw"], data["scaler"], device),
        "train_history": train_history,
        "val_history": val_history,
        "checkpoints": checkpoints,
    }
    if final_model_path is not None:
        save_model_artifact(model, data, train_cfg, lr, final_model_path, elapsed_s=elapsed, best_epoch=best_epoch, train_history=train_history, val_history=val_history)
        if checkpoint_path is not None and checkpoint_path.exists():
            checkpoint_path.unlink()
    return result


def load_trained_model(model, data: dict, train_cfg: dict, final_model_path: str | Path) -> dict:
    device = str(train_cfg.get("device", "cpu"))
    batch_size = int(train_cfg["batch_size"])
    saved = _torch_load(final_model_path, map_location=device)
    model = model.to(device)
    model.load_state_dict(saved["model_state"], strict=False)
    scaler = saved.get("scaler", data["scaler"])
    Xtrn, ytrn = apply_scaler(data["Xtr_raw"], data["ytr_raw"], scaler)
    Xvan, yvan = apply_scaler(data["Xva_raw"], data["yva_raw"], scaler)
    Xten, yten = apply_scaler(data["Xte_raw"], data["yte_raw"], scaler)
    train_loader = DataLoader(TensorDataset(Xtrn, ytrn), batch_size=batch_size)
    val_loader = DataLoader(TensorDataset(Xvan, yvan), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(Xten, yten), batch_size=batch_size)
    val_history = list(saved.get("val_history", []))
    best_val = float(min(val_history)) if val_history else normalized_mse(model, val_loader, device)
    return {
        "model": model,
        "scaler": scaler,
        "elapsed_s": float(saved.get("elapsed_s", 0.0)),
        "best_epoch": int(saved.get("best_epoch", 0)),
        "train_mse_norm": normalized_mse(model, train_loader, device),
        "val_mse_norm": normalized_mse(model, val_loader, device),
        "best_val_mse_norm": best_val,
        "test_mse_norm": normalized_mse(model, test_loader, device),
        "train_mse_raw": raw_mse(model, data["Xtr_raw"], data["ytr_raw"], scaler, device),
        "val_mse_raw": raw_mse(model, data["Xva_raw"], data["yva_raw"], scaler, device),
        "test_mse_raw": raw_mse(model, data["Xte_raw"], data["yte_raw"], scaler, device),
        "train_history": list(saved.get("train_history", [])),
        "val_history": val_history,
        "checkpoints": dict(saved.get("checkpoints", {})),
    }
