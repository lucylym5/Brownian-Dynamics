"""Single-chain feedback adapter for the existing FENE–WCA BD model."""

from __future__ import annotations

from copy import copy, deepcopy
from math import isfinite

import numpy as np

from module import integration, necklace_chain, parameters


class FeedbackEnvironment:
    """Advance laboratory-frame BD coordinates under a normalized voltage command."""

    # Demo calibration: command +1 adds 0.04 σ of x drift per integration step.
    # Replace this calibration with the measured voltage-to-drift map for a device.
    DRIFT_PER_STEP = 0.04
    DEMO_BEADS = 8

    def __init__(self, seed: int = 2026, initial_x: float = 3.0):
        if not isfinite(initial_x):
            raise ValueError("initial_x must be finite.")
        self._rng = np.random.default_rng(seed)
        self._positions = necklace_chain.initialize_chain(
            name="FENE",
            M=1,
            N=self.DEMO_BEADS,
            kBT=parameters.KBT,
            H=parameters.H,
            epsilon=parameters.EPSILON,
            sigma=parameters.SIGMA,
            rng=self._rng,
            Q0_square=parameters.Q02,
        )
        self._positions[0, :, 0] += initial_x * parameters.SIGMA
        self._step = 0

    def observe(self) -> dict[str, float | int]:
        """Return the chain's x centroid and span in units of the WCA length σ."""
        x_positions = self._positions[0, :, 0]
        return {
            "x": float(x_positions.mean() / parameters.SIGMA),
            "span_x": float(np.ptp(x_positions) / parameters.SIGMA),
            "step": self._step,
        }

    def fork(self, seed: int) -> "FeedbackEnvironment":
        """Copy the current conformation and clock for an independent preview."""
        branch = copy(self)
        branch._positions = self._positions.copy()
        branch._rng = np.random.default_rng(seed)
        return branch

    def advance(self, voltage: float, steps: int) -> dict[str, float | int]:
        """Apply one pulse and advance by a fixed count of integration steps."""
        if not -1.0 <= voltage <= 1.0:
            raise ValueError("voltage must be in [-1, 1].")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer.")

        drift = np.array([
            voltage * self.DRIFT_PER_STEP * parameters.SIGMA / parameters.DT,
            0.0,
            0.0,
        ])
        gradient = parameters.velocity_gradient(parameters.STRAIN_RATE)
        # Commit positions, time, and random state together after the pulse succeeds.
        positions = self._positions
        rng = deepcopy(self._rng)
        for _ in range(steps):
            positions = integration.fene_newton_step(
                r=positions,
                velocity_gradient=gradient,
                kBT=parameters.KBT,
                gamma=parameters.GAMMA,
                H=parameters.H,
                Q0_square=parameters.Q02,
                dt=parameters.DT,
                epsilon_ev=parameters.EPSILON,
                sigma_ev=parameters.SIGMA,
                rng=rng,
                uniform_velocity=drift,
                remove_centroid=False,
            )
        self._positions = positions
        self._rng = rng
        self._step += steps
        return self.observe()
