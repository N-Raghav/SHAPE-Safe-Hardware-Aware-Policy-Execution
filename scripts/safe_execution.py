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

    def __init__(self, joints: int, threshold, window: int = 20):
        self.threshold = np.maximum(np.asarray(threshold, dtype=float), 1e-9)
        self.window = window
        self.residuals = []
        self.joints = joints

    def update(self, residual: np.ndarray) -> np.ndarray:
        residual = np.asarray(residual, dtype=float)
        self.residuals.append(np.abs(residual))
        self.residuals = self.residuals[-self.window:]
        rms = np.sqrt(np.mean(np.square(self.residuals), axis=0))
        ratio = rms / self.threshold
        # Residuals within the calibrated healthy band must not throttle the
        # robot. Only excess residual above the threshold reduces capability.
        capability = np.ones_like(ratio)
        abnormal = ratio > 1.0
        capability[abnormal] = 1.0 / ratio[abnormal]
        return np.clip(capability, 0.0, 1.0)


class CompositeResidualDetector:
    """Track calibrated multi-signal residual ratios and persistent alarms."""

    def __init__(self, effort_threshold, velocity_threshold, acceleration_threshold, passive_threshold, persistence=3):
        self.thresholds = {
            "effort": np.maximum(np.asarray(effort_threshold, dtype=float), 1e-9),
            "velocity": np.maximum(np.asarray(velocity_threshold, dtype=float), 1e-9),
            "acceleration": np.maximum(np.asarray(acceleration_threshold, dtype=float), 1e-9),
            "passive": np.maximum(np.asarray(passive_threshold, dtype=float), 1e-9),
        }
        self.persistence = persistence
        self.count = np.zeros_like(self.thresholds["effort"], dtype=int)

    def update(self, effort, velocity, acceleration, passive):
        ratios = {
            "effort": np.abs(effort) / self.thresholds["effort"],
            "velocity": np.abs(velocity) / self.thresholds["velocity"],
            "acceleration": np.abs(acceleration) / self.thresholds["acceleration"],
            "passive": np.abs(passive) / self.thresholds["passive"],
        }
        abnormal = np.maximum.reduce([v > 1.0 for v in ratios.values()])
        self.count = np.where(abnormal, self.count + 1, 0)
        alarm = self.count >= self.persistence
        return ratios, alarm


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
