"""One surprise before trading at t=0, followed by an anticipated path.

The investment block uses baseline national capital as numeraire. Household
grids represent values, not fund units. A mark moves a, never b or mass.
"""
from dataclasses import dataclass

import numpy as np

from .investment_subsidy import Array, DT, InvestmentChanges, _finite


@dataclass(frozen=True)
class Settlement:
    opening_gain: Array          # [case], amount divided by baseline K
    mark: Array                  # [case], proportional change in a
    resident_gain: Array         # [residence, case], amount divided by K
    annual_rate: Array           # [time, case], change in rate for household drift


def settle(fund: InvestmentChanges, *, annual_return, post_news_return_change,
           opening_equity):
    """Split the first payoff at a supplied post-news holding return.

    post_news_return_change is the CHANGE in the quarterly gross return
    required from immediately after the announcement until the first close.
    It is a pricing input, not the annual end-weighted household drift.
    opening_equity is resident opening wealth divided by national K.
    """
    gross = 1 + DT * annual_return
    required = np.asarray(post_news_return_change, dtype=float)
    owners = np.asarray(opening_equity, dtype=float)
    _finite(gross, required, owners, fund.gain, fund.end_weighted_rate)
    if required.shape != fund.gain[0].shape or fund.gain.shape != fund.end_weighted_rate.shape:
        raise ValueError("one post-news return change per case required")
    if gross <= 0 or np.any(gross + required <= 0):
        raise ValueError("gross holding return must be positive")
    if owners.ndim != 1 or np.any(owners < 0) or owners.sum() <= 0:
        raise ValueError("invalid pre-trade resident holdings")
    # First-order product rule: dG_0 = R* dV_open + dR_post.
    jump = (fund.gain[0] - required) / gross
    # Use actual ownership shares for the allocation, including when the
    # archived steady-state household total differs slightly from physical K.
    mark = jump / owners.sum()
    if np.any(1 + mark <= 0):
        raise ValueError("announcement would exhaust existing wealth")
    rate = fund.end_weighted_rate.copy()
    rate[0] -= jump / DT
    return Settlement(jump, mark, owners[:, None] * mark, rate)


def settle_rental_benchmark(fund: InvestmentChanges, *, annual_return, opening_equity):
    """Candidate timing rule, not inferred from observed returns.

    Keep the first rental innovation in the post-news holding return.
    Capitalize the remaining unexpected first-quarter payoff exactly once.
    """
    return settle(fund, annual_return=annual_return, opening_equity=opening_equity,
                  post_news_return_change=fund.impact_rent)


def _states(a, mass):
    a, m = np.asarray(a, dtype=float), np.asarray(mass, dtype=float)
    _finite(a, m)
    if (a.ndim != 1 or a.size < 2 or a[0] != 0 or np.any(np.diff(a) <= 0)
            or m.ndim != 3 or m.shape[1] != a.size):
        raise ValueError("expected a nonnegative grid from zero and mass[b,a,z]")
    # Archived KFE output contains signed rounding noise. Do not renormalize.
    if m.min() < -1e-13 or abs(m.sum() - 1) > 1e-11:
        raise ValueError("invalid household mass")
    return a, m


@dataclass(frozen=True)
class MarkedGrid:
    balances: Array
    wealth_change: float
    above_grid_mass: float
    above_grid_excess: float


def reprice(a, mass, *, mark):
    """Return new A coordinates on the same [b,a,z] states, before flows.

    No projection or clipping. The last two fields quantify exposure above
    the original grid, not an amount to discard from the distribution.
    """
    a, m = _states(a, mass)
    if not np.isscalar(mark) or not np.isfinite(mark) or mark <= -1:
        raise ValueError("invalid proportional mark")
    new = a * (1 + mark)
    weights = m.sum(axis=(0, 2))
    return MarkedGrid(new, float(weights @ (new - a)),
                      float(weights[new > a[-1]].sum()),
                      float(weights @ np.maximum(new - a[-1], 0)))


def opening_slope(a, mass, conditional, *, direction, upper_slope=None):
    """One-sided derivative w.r.t. the signed proportional opening mark.

    conditional[..., b,a,z] is a baseline outcome conditional on the OPENING
    state, e.g. quarterly expenditure after propagation. Not a spot policy.
    At an occupied upper node a right derivative must be supplied explicitly.
    """
    a, m = _states(a, mass)
    outcome = np.asarray(conditional, dtype=float)
    _finite(outcome)
    if outcome.shape[-3:] != m.shape or direction not in (-1, 1):
        raise ValueError("invalid conditional outcome or direction")
    slope = np.diff(outcome, axis=-2) / np.diff(a)[:, None]
    exposure = m * a[:, None]
    if direction < 0:
        return (slope * exposure[:, 1:, :]).sum(axis=(-3, -2, -1))
    result = (slope * exposure[:, :-1, :]).sum(axis=(-3, -2, -1))
    if np.any(m[:, -1, :] != 0):
        if upper_slope is None:
            raise ValueError("occupied upper node requires a right derivative")
        upper = np.asarray(upper_slope, dtype=float)
        _finite(upper)
        if upper.shape != outcome[..., -1, :].shape:
            raise ValueError("expected upper slope per outcome and [b,z]")
        result += (upper * exposure[:, -1, :]).sum(axis=(-2, -1))
    return result


def household_response(jacobian, log_wage, settlement: Settlement, *,
                       downside=None, upside=None):
    """Combine v0.4 wage/rate kernels and a new opening-wealth channel.

    One residence. J[output,price,t,u] uses annual rates. The extra kernels
    [output,t] are per unit signed mark. Never replace a missing active
    derivative by the price response or a cash MPC.
    """
    j = np.asarray(jacobian, dtype=float)
    wage = np.asarray(log_wage, dtype=float)
    rate, mark = settlement.annual_rate, settlement.mark
    _finite(j, wage, rate, mark)
    if (rate.ndim != 2 or wage.shape != rate.shape or mark.shape != rate.shape[1:]
            or j.ndim != 4 or j.shape[1:] != (2, len(rate), len(rate))):
        raise ValueError("incompatible price and household paths")
    total = j[:, 0] @ wage + j[:, 1] @ rate
    for mask, derivative in ((mark < 0, downside), (mark > 0, upside)):
        if not mask.any():
            continue
        if derivative is None:
            raise ValueError("missing opening-wealth response for active direction")
        kernel = np.asarray(derivative, dtype=float)
        _finite(kernel)
        if kernel.shape != total.shape[:2]:
            raise ValueError("expected opening response per output and quarter")
        total[:, :, mask] += kernel[:, :, None] * mark[mask]
    return total
