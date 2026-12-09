"""Small, interpretable safety and health layer for local policy execution."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class FilterDecision:
    action: np.ndarray
    status: str
    reason: str
    health: float


class HealthEstimator:
    def __init__(self, joints: int, window: int = 100):
        self.errors = []
        self.joints = joints
        self.window = window

    def update(self, target: np.ndarray, measured: np.ndarray) -> np.ndarray:
        error = np.abs(target - measured)
        self.errors.append(error)
        self.errors = self.errors[-self.window:]
        rms = np.sqrt(np.mean(np.square(self.errors), axis=0)) if self.errors else np.zeros(self.joints)
        # Per-joint capability proxy. Calibration with hardware comes later.
        return np.clip(1.0 - rms / 0.5, 0.0, 1.0)


class TorqueResidualHealthEstimator:
    """Convert effort residuals into a per-joint capability estimate."""

    def __init__(self, joints: int, threshold: float, window: int = 20):
        self.threshold = max(float(threshold), 1e-9)
        self.window = window
        self.residuals = []
        self.joints = joints

    def update(self, residual: np.ndarray) -> np.ndarray:
        residual = np.asarray(residual, dtype=float)
        self.residuals.append(np.abs(residual))
        self.residuals = self.residuals[-self.window:]
        rms = np.sqrt(np.mean(np.square(self.residuals), axis=0))
        ratio = rms / self.threshold
        # Conservative smooth capability proxy; calibration comes from healthy runs.
        return np.clip(1.0 / (1.0 + ratio), 0.0, 1.0)


class PredictiveSafetyFilter:
    """Checks a proposed target against position, step, and capability limits."""

    def __init__(self, lower, upper, max_step, capability=None):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.max_step = np.asarray(max_step, dtype=float)
        self.capability = np.ones_like(self.lower) if capability is None else np.asarray(capability, dtype=float)

    def filter(self, current: np.ndarray, proposed: np.ndarray, health: np.ndarray) -> FilterDecision:
        current = np.asarray(current, dtype=float)
        proposed = np.asarray(proposed, dtype=float)
        if np.any(proposed < self.lower) or np.any(proposed > self.upper):
            return FilterDecision(current.copy(), "reject", "joint position limit", health)
        delta = proposed - current
        # Health is now the runtime capability estimate; hard YAML limits remain absolute.
        self.capability = np.asarray(health, dtype=float)
        allowed = self.max_step * np.clip(self.capability, 0.1, 1.0)
        if np.any(np.abs(delta) > allowed):
            scaled = current + np.clip(delta, -allowed, allowed)
            return FilterDecision(scaled, "retime", "step exceeds capability margin", health)
        return FilterDecision(proposed.copy(), "execute", "within limits", health)
