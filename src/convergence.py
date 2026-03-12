"""Convergence checking for alternating optimization training loops."""

import numpy as np


class ConvergenceChecker:
    """
    Checks multiple convergence criteria across outer epochs.

    Convergence is declared when any of the following hold:
      - Landlord reward variance < threshold over last K epochs
      - Hub compliance rate slope < threshold over last K epochs
      - Price coefficient of variation < threshold
      - Max outer epochs reached
    """

    def __init__(
        self,
        reward_var_threshold: float = 0.01,
        compliance_slope_threshold: float = 0.005,
        price_cv_threshold: float = 0.02,
        window_size: int = 5,
    ):
        self._reward_var_threshold = reward_var_threshold
        self._compliance_slope_threshold = compliance_slope_threshold
        self._price_cv_threshold = price_cv_threshold
        self._window_size = window_size

        # Rolling history buffers
        self._landlord_rewards: list[float] = []
        self._compliance_rates: list[float] = []
        self._price_cvs: list[float] = []

    def update(self, landlord_reward: float, compliance_rate: float, price_cv: float) -> None:
        """Record metrics from the latest outer epoch."""
        self._landlord_rewards.append(landlord_reward)
        self._compliance_rates.append(compliance_rate)
        self._price_cvs.append(price_cv)

    def is_converged(self) -> tuple[bool, str]:
        """
        Check if training has converged.

        Returns:
            (converged, reason) — True + reason string if converged, else (False, "").
        """
        K = self._window_size

        # Need at least K epochs of data
        if len(self._landlord_rewards) < K:
            return False, ""

        window_rewards = self._landlord_rewards[-K:]
        window_compliance = self._compliance_rates[-K:]
        window_price_cv = self._price_cvs[-K:]

        # Check 1: Landlord reward variance stabilized
        reward_var = float(np.var(window_rewards))
        if reward_var < self._reward_var_threshold:
            return True, f"landlord reward variance {reward_var:.6f} < {self._reward_var_threshold}"

        # Check 2: Compliance rate slope is flat (linear regression slope)
        if len(window_compliance) >= 2:
            x = np.arange(K, dtype=np.float64)
            y = np.array(window_compliance, dtype=np.float64)
            # Simple linear regression slope: cov(x,y) / var(x)
            slope = float(np.cov(x, y)[0, 1] / max(np.var(x), 1e-10))
            if abs(slope) < self._compliance_slope_threshold:
                return True, f"compliance slope {abs(slope):.6f} < {self._compliance_slope_threshold}"

        # Check 3: Price coefficient of variation is low
        latest_cv = window_price_cv[-1]
        if latest_cv < self._price_cv_threshold:
            return True, f"price CV {latest_cv:.6f} < {self._price_cv_threshold}"

        return False, ""
