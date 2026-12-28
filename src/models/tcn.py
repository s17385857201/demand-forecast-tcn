"""Temporal Convolutional Network (TCN) for one-step demand forecasting.

Architecture
------------
Input sequence (batch, lookback, n_features)
  -> 1x1 channel projection
  -> N temporal residual blocks
       causal dilated Conv1d -> ReLU -> Dropout
       causal dilated Conv1d -> ReLU -> Dropout
       + residual connection -> ReLU
  -> 1x1 output convolution -> last time step -> one-step forecast

The convolution is *causal*: the left side is padded by
``(kernel_size - 1) * dilation`` and the right side is never padded, so the
value at time t only depends on inputs at time t and earlier.  This is the key
property that prevents future-information leakage in the rolling forecast.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    DataLoader = None  # type: ignore
    TensorDataset = None  # type: ignore
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Window construction
# ---------------------------------------------------------------------------
def make_windows(
    X: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn rows into sliding windows ending at each target index.

    ``X`` contains features observable at row t and ``y[t]`` is the appliance
    demand at t+1.  A window ending at row t therefore contains only
    information available at the forecast origin t.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    indices = np.asarray(indices, dtype=int)
    indices = indices[indices >= lookback - 1]
    n = len(indices)
    X_seq = np.empty((n, lookback, X.shape[1]), dtype=np.float32)
    y_seq = np.empty(n, dtype=np.float32)
    for k, i in enumerate(indices):
        X_seq[k] = X[i - lookback + 1:i + 1]
        y_seq[k] = y[i]
    return X_seq, y_seq, indices


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
if HAS_TORCH:

    class CausalConv1d(nn.Module):
        """Conv1d with left-only padding (causal)."""

        def __init__(self, in_channels: int, out_channels: int,
                     kernel_size: int, dilation: int) -> None:
            super().__init__()
            self.padding = (kernel_size - 1) * dilation
            self.conv = nn.Conv1d(
                in_channels, out_channels, kernel_size,
                dilation=dilation, padding=0,
            )
            nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

        def forward(self, x):
            if self.padding > 0:
                x = nn.functional.pad(x, (self.padding, 0))
            return self.conv(x)

    class TemporalBlock(nn.Module):
        """Two causal dilated convolutions plus a residual connection."""

        def __init__(self, in_channels: int, out_channels: int,
                     kernel_size: int, dilation: int, dropout: float) -> None:
            super().__init__()
            self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size,
                                      dilation)
            self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size,
                                      dilation)
            self.dropout = nn.Dropout(dropout)
            self.relu = nn.ReLU()
            self.residual = (
                nn.Conv1d(in_channels, out_channels, 1)
                if in_channels != out_channels else nn.Identity()
            )

        def forward(self, x):
            out = self.relu(self.conv1(x))
            out = self.dropout(out)
            out = self.relu(self.conv2(out))
            out = self.dropout(out)
            return self.relu(out + self.residual(x))

    class TCNet(nn.Module):
        """Temporal Convolutional Network regressor."""

        def __init__(self, n_features: int, hidden_channels: int = 64,
                     kernel_size: int = 3,
                     dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
                     dropout: float = 0.1) -> None:
            super().__init__()
            self.n_features = int(n_features)
            self.hidden_channels = int(hidden_channels)
            self.kernel_size = int(kernel_size)
            self.dilations = tuple(int(d) for d in dilations)
            self.dropout = float(dropout)

            self.input_proj = nn.Conv1d(n_features, hidden_channels, 1)
            self.blocks = nn.Sequential(*[
                TemporalBlock(hidden_channels, hidden_channels, kernel_size,
                              dilation, dropout)
                for dilation in self.dilations
            ])
            self.head = nn.Conv1d(hidden_channels, 1, 1)

        def forward(self, x):
            # x: (batch, lookback, n_features)
            x = x.transpose(1, 2)
            x = self.input_proj(x)
            x = self.blocks(x)
            x = self.head(x)[:, :, -1]
            return x.squeeze(-1)

        @property
        def n_parameters(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))

        def receptive_field(self) -> int:
            return 1 + 2 * (self.kernel_size - 1) * sum(self.dilations)


else:  # pragma: no cover

    class TCNet:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to train the TCN model")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class TCNHistory:
    epoch: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_rmse: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    best_epoch: int = 0
    stopped_epoch: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_rmse": self.val_rmse,
            "learning_rate": self.learning_rate,
            "best_epoch": self.best_epoch,
            "stopped_epoch": self.stopped_epoch,
            "seconds": self.seconds,
        }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict_array(model, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.asarray(X[start:start + batch_size],
                                             dtype=np.float32))
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds) if preds else np.empty((0,), dtype=np.float32)


def build_tcn(n_features: int, cfg: dict, seed: int = 42):
    _set_seed(seed)
    model = TCNet(
        n_features=n_features,
        hidden_channels=int(cfg.get("hidden_channels", 64)),
        kernel_size=int(cfg.get("kernel_size", 3)),
        dilations=tuple(int(d) for d in cfg.get("dilations", (1, 2, 4, 8, 16, 32))),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    return model


def train_tcn_single(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict,
    seed: int = 42,
    verbose: bool = False,
):
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch is not installed. Install the CPU wheel with: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )
    _set_seed(seed)
    model = build_tcn(X_train.shape[2], cfg, seed)
    train_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_train, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_train, dtype=np.float32)),
    )
    loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("batch_size", 128)),
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5,
        patience=int(cfg.get("scheduler_patience", 5)), min_lr=1e-5,
    )
    history = TCNHistory()
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    wait = 0
    t0 = time.perf_counter()

    for epoch in range(1, int(cfg.get("epochs", 100)) + 1):
        model.train()
        running = 0.0
        seen = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item()) * len(xb)
            seen += len(xb)
        train_loss = running / max(seen, 1)

        val_pred = _predict_array(model, X_val)
        val_loss = float(np.mean((val_pred - y_val) ** 2))
        val_rmse = float(np.sqrt(val_loss))
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)

        history.epoch.append(epoch)
        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_rmse.append(val_rmse)
        history.learning_rate.append(current_lr)

        if val_rmse < best_val - 1e-7:
            best_val = val_rmse
            best_state = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
            wait = 0
        else:
            wait += 1

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"  [TCN seed {seed}] epoch {epoch:3d} | train {train_loss:.5f} "
                  f"| val {val_loss:.5f} | val RMSE {val_rmse:.5f} "
                  f"| lr {current_lr:.2e}", flush=True)

        if wait >= int(cfg.get("patience", 20)):
            break

    model.load_state_dict(best_state)
    history.stopped_epoch = len(history.epoch)
    history.seconds = time.perf_counter() - t0
    return model, history


def train_tcn_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict,
    seeds: tuple[int, ...] | list[int] | None = None,
    verbose: bool = False,
):
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for the TCN model")
    if torch is not None:
        try:
            torch.set_num_threads(int(cfg.get("num_threads", 4)))
        except Exception:
            pass
    seeds = tuple(seeds or cfg.get("seeds", (42, 2024, 7)))
    models = []
    histories = []
    for k, seed in enumerate(seeds, start=1):
        if verbose:
            print(f"[TCN] training seed {seed} ({k}/{len(seeds)})", flush=True)
        model, history = train_tcn_single(
            X_train, y_train, X_val, y_val, cfg, seed=seed, verbose=verbose
        )
        models.append(model)
        histories.append(history)
        if verbose:
            print(f"[TCN] seed {seed} done: best epoch {history.best_epoch}, "
                  f"val RMSE {min(history.val_rmse):.5f}, {history.seconds:.1f}s",
                  flush=True)
    return models, histories


def ensemble_predict(models, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    preds = np.column_stack([_predict_array(model, X) for model in models])
    return preds.mean(axis=1), preds.std(axis=1)


def save_ensemble(models, path) -> None:
    if not HAS_TORCH:
        raise ImportError("PyTorch is required")
    torch.save([model.state_dict() for model in models], str(path))


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
