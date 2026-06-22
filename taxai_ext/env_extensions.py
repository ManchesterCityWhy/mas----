from __future__ import annotations

import numpy as np

from .common import add_taxai_to_path


add_taxai_to_path()
from env.env_core import economic_society  # noqa: E402


def _safe_gini(env: economic_society, values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float).reshape(-1)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    min_value = values.min(initial=0.0)
    if min_value < 0:
        values = values - min_value
    if values.sum() <= 0:
        return 0.0
    return float(env.gini_coef(values))


def _share(values: np.ndarray, indices: list[int]) -> float:
    values = np.asarray(values, dtype=float).reshape(-1)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    min_value = values.min(initial=0.0)
    if min_value < 0:
        values = values - min_value
    total = float(values.sum())
    if total <= 0 or not indices:
        return 0.0
    return float(values[indices].sum() / total)


class EnhancedObservationSociety(economic_society):
    """TaxAI environment with extra government-level distribution statistics.

    The extension does not expose individual household private states to the
    government. It appends aggregate statistics that a government could obtain
    from distributional data: Gini coefficients and top/bottom wealth/income
    shares. This directly targets the course prompt's note that the government
    needs richer distribution information to infer an optimal tax policy.
    """

    def get_obs(self):
        global_obs, private_obs = super().get_obs()

        wealth = np.asarray(self.households.at_next, dtype=float).reshape(-1)
        income = np.asarray(getattr(self, "post_income", getattr(self, "income", wealth)), dtype=float).reshape(-1)
        n = len(wealth)
        top_n = max(1, int(0.1 * n))
        bottom_start = min(n, int(0.5 * n))

        wealth_order = list(np.argsort(wealth)[::-1])
        income_order = list(np.argsort(income)[::-1])
        top_wealth = wealth_order[:top_n]
        bottom_wealth = wealth_order[bottom_start:]
        top_income = income_order[:top_n]
        bottom_income = income_order[bottom_start:]

        extra = np.array(
            [
                _safe_gini(self, wealth),
                _safe_gini(self, income),
                _share(wealth, top_wealth),
                _share(wealth, bottom_wealth),
                _share(income, top_income),
                _share(income, bottom_income),
            ],
            dtype=np.float32,
        )
        return np.concatenate([global_obs.astype(np.float32), extra]), private_obs

