"""A from-scratch BP neural network (multilayer perceptron) in NumPy.

The implementation contains the full training stack used in the report:

* He-initialised fully connected layers with ReLU activations;
* mini-batch forward/backward propagation;
* Adam with bias correction;
* L2 weight decay and inverted dropout;
* global-norm gradient clipping;
* early stopping on a chronological validation set;
* a learning-rate step decay;
* seed ensembling for a stable final prediction.

No deep-learning framework is required, which makes every step of the BP
algorithm visible and reproducible for a course project.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrainHistory:
    epoch: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_rmse: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    best_epoch: int = 0
    stopped_epoch: int = 0

    def to_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_rmse": self.val_rmse,
            "learning_rate": self.learning_rate,
            "best_epoch": self.best_epoch,
            "stopped_epoch": self.stopped_epoch,
        }


class BPNeuralNetwork:
    """Fully connected BP network for one-dimensional regression."""

    def __init__(
        self,
        layer_sizes: tuple[int, ...] | list[int],
        learning_rate: float = 1e-3,
        l2: float = 1e-4,
        dropout: float = 0.1,
        seed: int = 42,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain input and output sizes")
        self.layer_sizes = tuple(int(v) for v in layer_sizes)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.dropout = float(dropout)
        self.seed = int(seed)

        self._init_rng = np.random.default_rng(self.seed)
        self.rng = np.random.default_rng(self.seed + 1)
        self.params: list[list[np.ndarray]] = self._init_params()
        self._init_adam()

        self.history = TrainHistory()
        self.best_params: list[list[np.ndarray]] | None = None
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _init_params(self) -> list[list[np.ndarray]]:
        params: list[list[np.ndarray]] = []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # He initialisation for ReLU layers.
            W = self._init_rng.normal(
                loc=0.0, scale=np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)
            )
            b = np.zeros((1, fan_out), dtype=np.float64)
            params.append([W.astype(np.float64), b])
        return params

    def _init_adam(self) -> None:
        self.adam_m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.params]
        self.adam_v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.params]
        self.adam_t = 0

    @property
    def n_parameters(self) -> int:
        return int(sum(W.size + b.size for W, b in self.params))

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------
    def _forward(
        self, X: np.ndarray, training: bool = False
    ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        A = np.asarray(X, dtype=np.float64)
        cache: list[dict] = []
        for W, b in self.params[:-1]:
            Z = A @ W + b
            A_prev = A
            A = np.maximum(Z, 0.0)
            mask = None
            if training and self.dropout > 0.0:
                # Inverted dropout: scale at training time so that no scaling
                # is required during inference.
                mask = (self.rng.random(A.shape) >= self.dropout).astype(np.float64)
                A = A * mask / (1.0 - self.dropout)
            cache.append({"A_prev": A_prev, "Z": Z, "mask": mask, "A": A})

        W_out, b_out = self.params[-1]
        y_hat = A @ W_out + b_out
        return y_hat, A, cache

    def _backward(
        self,
        y: np.ndarray,
        y_hat: np.ndarray,
        A_out: np.ndarray,
        cache: list[dict],
    ) -> list[list[np.ndarray]]:
        m = y.shape[0]
        dY = 2.0 * (y_hat - y) / m
        grads: list[list[np.ndarray]] = [[None, None] for _ in self.params]  # type: ignore

        W_out, _ = self.params[-1]
        grads[-1] = [A_out.T @ dY + self.l2 * W_out, dY.sum(axis=0, keepdims=True)]

        dA = dY @ W_out.T
        for i in range(len(cache) - 1, -1, -1):
            c = cache[i]
            if c["mask"] is not None:
                dA = dA * c["mask"] / (1.0 - self.dropout)
            dZ = dA * (c["Z"] > 0.0)
            W, _ = self.params[i]
            grads[i] = [
                c["A_prev"].T @ dZ + self.l2 * W,
                dZ.sum(axis=0, keepdims=True),
            ]
            dA = dZ @ W.T
        return grads

    # ------------------------------------------------------------------
    # Optimiser
    # ------------------------------------------------------------------
    def _clip_gradients(self, grads: list[list[np.ndarray]], max_norm: float = 5.0) -> None:
        total = 0.0
        for gW, gb in grads:
            total += float(np.sum(gW * gW) + np.sum(gb * gb))
        norm = float(np.sqrt(total))
        if norm > max_norm:
            scale = max_norm / (norm + 1e-12)
            for gW, gb in grads:
                gW *= scale
                gb *= scale

    def _adam_step(self, grads: list[list[np.ndarray]], beta1: float = 0.9,
                   beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.adam_t += 1
        t = self.adam_t
        for i, (gW, gb) in enumerate(grads):
            for j, g in enumerate((gW, gb)):
                self.adam_m[i][j] = beta1 * self.adam_m[i][j] + (1.0 - beta1) * g
                self.adam_v[i][j] = beta2 * self.adam_v[i][j] + (1.0 - beta2) * (g * g)
                m_hat = self.adam_m[i][j] / (1.0 - beta1 ** t)
                v_hat = self.adam_v[i][j] / (1.0 - beta2 ** t)
                self.params[i][j] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _loss(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = self.predict(X)
        mse = float(np.mean((pred - y.ravel()) ** 2))
        penalty = 0.5 * self.l2 * sum(float(np.sum(W * W)) for W, _ in self.params)
        return mse + penalty

    def _copy_params(self) -> list[list[np.ndarray]]:
        return [[W.copy(), b.copy()] for W, b in self.params]

    def _restore_params(self, params: list[list[np.ndarray]]) -> None:
        self.params = [[W.copy(), b.copy()] for W, b in params]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 300,
        batch_size: int = 128,
        patience: int = 30,
        lr_decay: float = 0.5,
        decay_every: int = 60,
        verbose: bool = False,
    ) -> TrainHistory:
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
        X_val = np.asarray(X_val, dtype=np.float64)
        y_val = np.asarray(y_val, dtype=np.float64).reshape(-1, 1)

        n = X_train.shape[0]
        if n == 0:
            raise ValueError("Training set is empty")

        best_val = np.inf
        best_params = self._copy_params()
        wait = 0
        self.history = TrainHistory()

        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                batch = order[start:start + batch_size]
                y_hat, A_out, cache = self._forward(X_train[batch], training=True)
                grads = self._backward(y_train[batch], y_hat, A_out, cache)
                self._clip_gradients(grads)
                self._adam_step(grads)

            train_loss = self._loss(X_train, y_train)
            val_pred = self.predict(X_val)
            val_loss = float(np.mean((val_pred - y_val.ravel()) ** 2))
            val_rmse = float(np.sqrt(val_loss))

            self.history.epoch.append(epoch)
            self.history.train_loss.append(train_loss)
            self.history.val_loss.append(val_loss)
            self.history.val_rmse.append(val_rmse)
            self.history.learning_rate.append(self.learning_rate)

            if val_rmse < best_val - 1e-7:
                best_val = val_rmse
                best_params = self._copy_params()
                self.history.best_epoch = epoch
                wait = 0
            else:
                wait += 1

            if verbose and (epoch == 1 or epoch % 20 == 0):
                print(f"  epoch {epoch:3d} | train {train_loss:.5f} | "
                      f"val {val_loss:.5f} | val RMSE {val_rmse:.5f}")

            if wait >= patience:
                break
            if decay_every > 0 and epoch % decay_every == 0:
                self.learning_rate *= lr_decay

        self._restore_params(best_params)
        self.history.stopped_epoch = len(self.history.epoch)
        self.is_fitted = True
        return self.history

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        y_hat, _, _ = self._forward(X, training=False)
        return np.asarray(y_hat, dtype=np.float64).ravel()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def state_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i, (W, b) in enumerate(self.params):
            out[f"{prefix}W{i}"] = W
            out[f"{prefix}b{i}"] = b
        return out


def build_ann(n_features: int, config: dict, seed: int) -> BPNeuralNetwork:
    hidden = tuple(int(v) for v in config["hidden_layers"])
    layer_sizes = (n_features, *hidden, 1)
    return BPNeuralNetwork(
        layer_sizes=layer_sizes,
        learning_rate=float(config["learning_rate"]),
        l2=float(config["l2"]),
        dropout=float(config["dropout"]),
        seed=seed,
    )


def train_ann_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: dict,
    seeds: tuple[int, ...] | list[int] | None = None,
    verbose: bool = False,
) -> tuple[list[BPNeuralNetwork], list[TrainHistory]]:
    seeds = tuple(seeds or config.get("seeds", (42,)))
    models: list[BPNeuralNetwork] = []
    histories: list[TrainHistory] = []
    for k, seed in enumerate(seeds, start=1):
        if verbose:
            print(f"[ANN] training seed {seed} ({k}/{len(seeds)})")
        model = build_ann(X_train.shape[1], config, seed)
        history = model.fit(
            X_train, y_train, X_val, y_val,
            epochs=int(config.get("epochs", 300)),
            batch_size=int(config.get("batch_size", 128)),
            patience=int(config.get("patience", 30)),
            lr_decay=float(config.get("lr_decay", 0.5)),
            decay_every=int(config.get("decay_every", 60)),
            verbose=verbose,
        )
        models.append(model)
        histories.append(history)
    return models, histories


def ensemble_predict(models: list[BPNeuralNetwork], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and standard deviation of the seed ensemble."""
    preds = np.column_stack([model.predict(X) for model in models])
    return preds.mean(axis=1), preds.std(axis=1)
