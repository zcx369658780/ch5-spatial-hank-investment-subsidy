"""Equipment installed by local units of a common fund.

Quarterly purchases, annual depreciation and rents. No I/O or equilibrium
solver. The exact block uses levels. The sequence block follows the archived
v0.4 convention [quarter, worksite, experiment] around replacement investment.
"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
DT = 0.25


def _finite(*values):
    if any(not np.isfinite(v).all() for v in values):
        raise ValueError("non-finite investment input")


@dataclass(frozen=True)
class Installation:
    purchases: Array
    closing_capital: Array
    subsidy: Array
    resource_cost: Array
    marginal_cost: Array
    cost_k: Array


def install(*, capital, q, subsidy_rate, kappa, depreciation):
    """Demand at given closing q, with irreversible gross purchases.

    The effective rate applies only to eligible, adjustable new orders,
    represented here by a constant share of gross purchases. For kappa=0
    there is no unique demand at unit net cost. Use the sequence equations.
    """
    k, price, s, friction = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (capital, q, subsidy_rate, kappa)]
    )
    d = DT * depreciation
    _finite(k, price, s, friction, d)
    if not 0 < d < 1 or np.any(k <= 0) or np.any(friction <= 0):
        raise ValueError("positive capital, kappa and quarterly depreciation in (0,1) required")
    if np.any(price < 0) or np.any((s < 0) | (s >= 1)):
        raise ValueError("q must be nonnegative and subsidy rate in [0,1)")
    ratio = np.maximum(0.0, d + ((price - 1.0) + s) / friction)
    x = k * ratio
    gap = ratio - d
    hx = friction * gap
    cost = 0.5 * k * hx * gap
    # Partial derivative holding the number of purchases fixed.
    hk = cost / k - ratio * hx
    return Installation(x, (1 - d) * k + x, s * x, cost, 1 - s + hx, hk)


@dataclass(frozen=True)
class InvestmentChanges:
    opening_k: Array
    purchases: Array
    subsidy: Array
    q: Array
    equity_value: Array
    gain: Array
    revaluation: Array
    end_weighted_rate: Array
    euler_gap: Array
    gross_ratio: Array
    impact_rent: Array           # quarterly rental income change / baseline K


def sequence(*, capital, annual_return, depreciation, kappa, closing_k,
             output, subsidy_rate, household_equity):
    """First variation at q=1 and s=0, for candidate paths, not a solve.

    capital: baseline vector. closing_k and output: proportional deviations.
    subsidy_rate: effective rate change in fractions. household_equity:
    aggregate end wealth deviation divided by national baseline capital [T,B].
    kappa: quarterly scalar or vector by worksite. No implicit terminal rule.
    Purchases and subsidy are quarterly amount changes by site. Fund values,
    gains and valuation changes are scaled by baseline national capital.
    """
    k, end, y, s, a, friction = (
        np.asarray(x, dtype=float) for x in
        (capital, closing_k, output, subsidy_rate, household_equity, kappa)
    )
    d = DT * depreciation
    _finite(k, end, y, s, a, friction, d, annual_return)
    if k.ndim != 1 or not k.size or np.any(k <= 0) or not 0 < d < 1:
        raise ValueError("invalid baseline capital or quarterly depreciation")
    if end.ndim != 3 or end.shape[1] != k.size or min(end.shape) < 1:
        raise ValueError("expected [quarter, worksite, experiment]")
    if end.shape != y.shape or end.shape != s.shape or a.shape != end.shape[::2]:
        raise ValueError("incompatible site or aggregate paths")
    if friction.shape not in ((), k.shape) or np.any(friction < 0):
        raise ValueError("kappa must be a nonnegative scalar or worksite vector")

    def lag(x):
        return np.concatenate((np.zeros_like(x[:1]), x[:-1]))

    weights = k / k.sum()
    base = k[None, :, None]
    opening = lag(end)
    x = base * (end - (1 - d) * opening)
    transfer = d * base * s  # derivative of s*X at zero subsidy
    hx = np.broadcast_to(friction, k.shape)[None, :, None] * (end - opening)
    q = hx - s
    equity = weights @ (end + q)
    repricing = weights @ (q - lag(q))
    rent = DT * (annual_return + depreciation)
    rental_income = rent * (weights @ y)
    gain = (rental_income - d * (weights @ opening)
            + d * (weights @ s) + repricing)
    # Distinguish the old end-wealth settlement convention from holding
    # returns measured on opening market value for investment decisions.
    rate = gain / DT - annual_return * a
    holding = gain - DT * annual_return * lag(equity)
    # H_K = -d*H_X to first order. The first observed capital stock is
    # predetermined. The final purchase has no observed next-period rent.
    payoff = rent * (y - opening) + (1 - d) * q + d * hx
    gap = ((1 + DT * annual_return) * q[:-1]
           + holding[1:, None, :] - payoff[1:])
    return InvestmentChanges(opening, x, transfer, q, equity, gain, repricing,
                             rate, gap, 1 + x / (d * base), rental_income[0])


def pooled_purchases(*, available, subsidy, shares):
    """Quarterly government purchases after transfers, fixed spending shares.

    available [T,B] already includes tax and debt changes before subsidies.
    With annual-rate accounts multiply available by DT before this call.
    """
    u, t, w = (np.asarray(x, dtype=float) for x in (available, subsidy, shares))
    _finite(u, t, w)
    if t.ndim != 3 or t.shape[::2] != u.shape or w.shape != (t.shape[1],):
        raise ValueError("incompatible public accounts")
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("spending shares must be nonnegative and sum to one")
    return (u - t.sum(axis=1))[:, None, :] * w[None, :, None]
