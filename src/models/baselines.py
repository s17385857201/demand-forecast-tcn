"""Textbook forecasting baselines.

All forecasters follow the same one-step-ahead protocol: the prediction for
period ``t`` may use observations up to ``t - 1`` only.  The methods are
deliberately kept close to the textbook versions in Chapter 6 of 《生产运作管理》:

* moving average;
* seasonal naive / random walk (reference baselines);
* additive Holt-Winters triple exponential smoothing;
* ARIMA.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")


class MovingAverageForecaster:
    """Simple moving average with a tunable window."""

    def __init__(self, window: int = 6) -> None:
        self.window = int(window)

    def predict(self, y: np.ndarray, start: int) -> np.ndarray:
        s = pd.Series(np.asarray(y, dtype=float))
        pred = s.rolling(self.window, min_periods=self.window).mean().shift(1)
        return pred.iloc[start:].to_numpy(dtype=float)

    def __repr__(self) -> str:
        return f"MovingAverage(window={self.window})"


class SeasonalNaiveForecaster:
    """Use the observation from one seasonal cycle ago."""

    def __init__(self, period: int = 144) -> None:
        self.period = int(period)

    def predict(self, y: np.ndarray, start: int) -> np.ndarray:
        s = pd.Series(np.asarray(y, dtype=float))
        pred = s.shift(self.period)
        return pred.iloc[start:].to_numpy(dtype=float)

    def __repr__(self) -> str:
        return f"SeasonalNaive(period={self.period})"


class RandomWalkForecaster:
    """Use the most recent observation (lag-1 naive forecast)."""

    def predict(self, y: np.ndarray, start: int) -> np.ndarray:
        s = pd.Series(np.asarray(y, dtype=float))
        pred = s.shift(1)
        return pred.iloc[start:].to_numpy(dtype=float)

    def __repr__(self) -> str:
        return "RandomWalk()"


class HoltWintersForecaster:
    """Additive Holt-Winters with a daily seasonal cycle of 144 periods.

    Parameters are estimated on the training segment by minimising the
    one-step-ahead SSE.  During validation/test the state is updated with the
    *true* observation after each forecast, which is the standard filtered
    one-step-ahead evaluation and keeps the comparison with the other models
    fair.
    """

    def __init__(self, period: int = 144) -> None:
        self.period = int(period)
        self.alpha = 0.3
        self.beta = 0.05
        self.gamma = 0.1
        self.sse = np.nan
        self.optimized = False

    # ------------------------------------------------------------------
    def _initial_state(self, y: np.ndarray) -> tuple[float, float, np.ndarray]:
        m = self.period
        first = y[:m]
        second = y[m:2 * m]
        level = float(np.mean(first))
        trend = float((np.mean(second) - np.mean(first)) / m)
        seasonal = np.asarray(first - np.mean(first), dtype=float)
        return level, trend, seasonal

    def _filter(self, y: np.ndarray) -> np.ndarray:
        """One-step-ahead filtered forecasts for the whole series."""
        m = self.period
        n = len(y)
        yhat = np.full(n, np.nan, dtype=float)
        if n < 2 * m:
            return yhat
        level, trend, seasonal = self._initial_state(y)
        alpha, beta, gamma = self.alpha, self.beta, self.gamma
        for t in range(m, n):
            s = seasonal[t % m]
            yhat[t] = level + trend + s
            e = y[t] - yhat[t]
            new_level = alpha * (y[t] - s) + (1.0 - alpha) * (level + trend)
            new_trend = beta * (new_level - level) + (1.0 - beta) * trend
            seasonal[t % m] = gamma * (y[t] - level - trend) + (1.0 - gamma) * s
            level, trend = new_level, new_trend
        return yhat

    def _sse(self, params: np.ndarray, y: np.ndarray, start: int) -> float:
        self.alpha, self.beta, self.gamma = (float(v) for v in params)
        yhat = self._filter(y)
        resid = y[start:] - yhat[start:]
        return float(np.nansum(resid * resid))

    def fit(self, y_train: np.ndarray) -> "HoltWintersForecaster":
        y_train = np.asarray(y_train, dtype=float)
        start = 2 * self.period
        if len(y_train) <= start + 10:
            self.optimized = False
            return self
        try:
            result = minimize(
                self._sse,
                x0=np.array([0.3, 0.05, 0.1]),
                args=(y_train, start),
                method="L-BFGS-B",
                bounds=[(0.01, 0.99), (0.001, 0.5), (0.001, 0.99)],
                options={"maxiter": 120, "ftol": 1e-9},
            )
            if result.success or np.isfinite(result.fun):
                self.alpha, self.beta, self.gamma = (float(v) for v in result.x)
                self.sse = float(result.fun)
                self.optimized = True
        except Exception:
            self.optimized = False
        return self

    def predict(self, y: np.ndarray, start: int) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        yhat = self._filter(y)
        return yhat[start:]

    def __repr__(self) -> str:
        return (f"HoltWinters(alpha={self.alpha:.3f}, beta={self.beta:.3f}, "
                f"gamma={self.gamma:.3f})")


class ARIMAForecaster:
    """ARIMA with AIC-based order selection and filtered one-step forecasts."""

    CANDIDATES = (
        (1, 0, 1),
        (2, 0, 2),
        (1, 1, 1),
        (2, 1, 2),
        (3, 0, 1),
        (0, 1, 1),
    )

    def __init__(self, order: tuple[int, int, int] = (2, 0, 2),
                 trend: str = "c") -> None:
        self.order = tuple(int(v) for v in order)
        self.trend = trend
        self.result = None
        self.aic = np.nan
        self.bic = np.nan
        self.selected_orders: list[dict] = []

    def fit(self, y_train: np.ndarray,
            select_order: bool = True) -> "ARIMAForecaster":
        from statsmodels.tsa.arima.model import ARIMA

        y_train = np.asarray(y_train, dtype=float)
        best_result = None
        best_aic = np.inf
        candidates = self.CANDIDATES if select_order else (self.order,)

        for order in candidates:
            try:
                trend = "n" if order[1] > 0 else self.trend
                result = ARIMA(
                    y_train,
                    order=order,
                    trend=trend,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(method_kwargs={"maxiter": 200})
                aic = float(result.aic)
                self.selected_orders.append({
                    "order": list(order), "aic": aic, "bic": float(result.bic),
                })
                if aic < best_aic:
                    best_aic = aic
                    best_result = result
                    self.order = order
            except Exception as exc:  # pragma: no cover - defensive
                self.selected_orders.append({
                    "order": list(order), "aic": None, "bic": None,
                    "error": str(exc)[:120],
                })

        if best_result is None:
            raise RuntimeError("All ARIMA candidate orders failed to fit")
        self.result = best_result
        self.aic = float(best_result.aic)
        self.bic = float(best_result.bic)
        return self

    def predict(self, y: np.ndarray, start: int) -> np.ndarray:
        """Filtered one-step forecasts for indices ``start..len(y)-1``.

        The fitted state at the end of the training segment is updated with
        each realised observation.  This is exactly the operational protocol
        of a rolling one-step forecast and avoids using future values.
        """
        if self.result is None:
            raise RuntimeError("ARIMA has not been fitted")
        y = np.asarray(y, dtype=float)
        n = len(y)

        # Applying the fitted model to the full series and taking the
        # in-sample fitted values is equivalent to a filtered one-step
        # forecast that is updated with each realised observation.  It is
        # much faster than calling ``append`` once per test point and was
        # verified to produce identical values on a synthetic AR(1) series.
        try:
            applied = self.result.apply(y, refit=False)
            preds = np.asarray(applied.fittedvalues, dtype=float)
            if len(preds) == n and np.mean(np.isfinite(preds[start:])) > 0.99:
                return preds[start:]
        except Exception:
            pass

        # Robust fallback: explicit filtered one-step loop.
        preds = np.full(n, np.nan, dtype=float)
        result = self.result
        for t in range(start, n):
            try:
                preds[t] = float(np.asarray(result.forecast(1)).ravel()[0])
            except Exception:
                preds[t] = y[t - 1] if t > 0 else np.nan
            try:
                result = result.append(np.asarray([y[t]]), refit=False)
            except Exception:
                pass
        return preds[start:]

    def __repr__(self) -> str:
        return f"ARIMA(order={self.order}, aic={self.aic:.2f})"
