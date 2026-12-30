"""First-order servo thermal model for the SO-101 (Feetech STS3215-class servos).

Plant side (what the hardware does):
    C dT/dt = P - (T - T_amb) / R_th,   P = I^2 R_w,   I = |tau| / k_t
    Over-temperature protection: at T >= t_cutoff the servo drops torque (forcerange -> 0)
    until it cools below t_resume. On a real arm that means the joint goes limp mid-task.

SHAPE side (what the safety layer does with temperature telemetry):
    thermal_capability(T) = 1 below t_derate, falling linearly to c_min at t_limit. It is
    combined with the mechanical capability, so a hot joint gets a smaller speed limit and
    torque allowance. Heat goes with torque squared, so derating cools the joint and keeps
    it away from the protection cut-off.

Parameter values are engineering estimates for a 7.4 V STS3215 (stall ~2.9 Nm at ~2.7 A,
which gives k_t ~1.1 Nm/A and R_w ~2.7 ohm), with R_th and C chosen so a stalled servo hits
its cut-off in about a minute. They are not datasheet-verified; on hardware, fit R_th and C
from a logged heating/cooling run using the servo's own temperature register.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ThermalParams:
    k_t: float = 1.09          # Nm/A
    r_winding: float = 2.7     # ohm
    r_th: float = 8.0          # K/W, winding to ambient
    c_th: float = 20.0         # J/K  (time constant r_th * c_th = 160 s)
    t_amb: float = 25.0        # deg C
    t_cutoff: float = 70.0     # servo protection threshold
    t_resume: float = 60.0     # protection releases below this
    sensor_noise: float = 0.3  # deg C, plus 1 deg C quantisation like the STS3215 register


class ServoThermal:
    """Thermal state for all joints of the simulated arm (the 'real' hardware)."""

    def __init__(self, n=6, params: ThermalParams | None = None, t0=None, cooling_scale=None):
        self.p = params or ThermalParams()
        self.T = np.full(n, self.p.t_amb) if t0 is None else np.asarray(t0, float).copy()
        self.r_th = self.p.r_th * (np.ones(n) if cooling_scale is None else np.asarray(cooling_scale, float))
        self.tripped = np.zeros(n, bool)
        self.trip_events = 0

    def step(self, tau, dt):
        current = np.abs(tau) / self.p.k_t
        power = current ** 2 * self.p.r_winding
        self.T += dt * (power - (self.T - self.p.t_amb) / self.r_th) / self.p.c_th
        newly = (self.T >= self.p.t_cutoff) & ~self.tripped
        self.trip_events += int(newly.sum())
        self.tripped = (self.tripped | (self.T >= self.p.t_cutoff)) & ~(self.T < self.p.t_resume)
        return self.tripped

    def read(self, rng):
        """Temperature telemetry as the servo reports it: noisy and quantised to 1 deg C."""
        return np.round(self.T + rng.normal(0.0, self.p.sensor_noise, self.T.shape))


def thermal_capability(temp_reading, t_derate=50.0, t_limit=65.0, c_min=0.25):
    """SHAPE's thermal derating from measured temperature (1 = no derating)."""
    frac = (np.asarray(temp_reading, float) - t_derate) / max(t_limit - t_derate, 1e-6)
    return np.clip(1.0 - frac * (1.0 - c_min), c_min, 1.0)
