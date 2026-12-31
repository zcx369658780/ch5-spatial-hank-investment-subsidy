"""Directional opening-wealth kernels for the v0.4 household price interface.

No policy optimization. Apply the baseline backward-Euler transition to
signed derivatives of the opening distribution, once per quarter. These
are derivatives per unit *signed* mark, never feasible distributions.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .corrected_diagnostic.contracts import CorrectedDiagnosticGrid
from .corrected_diagnostic.generator import assemble_consumed_drift_generator
from .equity_announcement import _states, household_response
from .investment_subsidy import Array, DT, _finite

OUTPUTS = ("moment", "C", "A", "B", "cost", "loans", "cash")


def observables(state, *, wage, phi, gamma_c):
    """Annual flows and end balances in the exact order of run 59."""
    a, m = _states(state["a"], state["mass"])
    b, z = np.asarray(state["b"]), np.asarray(state["z"])
    c, labor, cost = (np.asarray(state[k]) for k in
                      ("consumption", "labor", "adjustment_cost"))
    _finite(b, z, c, labor, cost, wage, phi, gamma_c)
    if (b.shape != (m.shape[0],) or z.shape != (m.shape[2],)
            or any(x.shape != m.shape for x in (c, labor, cost))):
        raise ValueError("inconsistent [b,a,z] state shapes")
    if min(phi, gamma_c, wage, c.min(), z.min()) <= 0:
        raise ValueError("nonpositive household input")
    columns = (z ** (1 + 1/phi) * c ** (-gamma_c/phi), c, a[:, None],
               b[:, None, None], cost, np.maximum(-b[:, None, None], 0),
               wage * z * labor)
    return np.column_stack([np.broadcast_to(x, m.shape).ravel(order="F") for x in columns])


def opening_columns(a, mass):
    """Left, interior right, and two alternative right-edge contributions.

    The last two columns extend conditional outcomes linearly at a_max.
    Each uses the slope to a different earlier node, keeping b,z fixed.
    Neither may be used as an extra probability distribution.
    """
    a, m = _states(a, mass)
    if a.size < 3:
        raise ValueError("two upper secants require at least three a nodes")
    exposure = m * a[:, None]
    columns = np.zeros((*m.shape, 4))
    for index, source in enumerate((exposure[:, 1:], exposure[:, :-1])):
        flow = source / np.diff(a)[:, None]
        columns[:, 1:, :, index] += flow
        columns[:, :-1, :, index] -= flow
    for index, neighbor in ((2, -2), (3, -3)):
        flow = exposure[:, -1] / (a[-1] - a[neighbor])
        columns[:, -1, :, index] += flow
        columns[:, neighbor, :, index] -= flow
    return columns.reshape((m.size, 4), order="F")


@dataclass(frozen=True)
class WealthKernels:
    downside: Array
    interior_up: Array
    edge_last: Array
    edge_wide: Array
    max_mass_error: float

    def upside(self, *, edge):
        """Choose the extension explicitly, without silently discarding the tail."""
        if edge == "last":
            return self.interior_up + self.edge_last
        if edge == "wide":
            return self.interior_up + self.edge_wide
        raise ValueError("choose upper secant 'last' or 'wide'")

    def combine(self, jacobian, log_wage, settlement, *, edge):
        return household_response(jacobian, log_wage, settlement,
                                  downside=self.downside, upside=self.upside(edge=edge))


def propagate(a, mass, obs, *, advance, horizon):
    """advance(D) applies (I-DT*Q.T)^(-1) to four signed columns."""
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("positive integer horizon required")
    current = opening_columns(a, mass)
    obs = np.asarray(obs, dtype=float)
    _finite(obs)
    if obs.shape != (len(current), len(OUTPUTS)):
        raise ValueError("expected one row per state and seven run-59 columns")
    result = np.empty((4, len(OUTPUTS), horizon))
    error = 0.
    for t in range(horizon):
        current = np.asarray(advance(current), dtype=float)
        if current.shape != (len(obs), 4):
            raise ValueError("transition changed state dimensions")
        _finite(current)
        error = max(error, float(np.max(abs(current.sum(axis=0)))))
        if error > 1e-10:
            raise ValueError("transition failed to conserve signed mass")
        result[:, :, t] = current.T @ obs
    _finite(result)
    return WealthKernels(*result, error)


def budget_gap(kernel, *, initial_a, annual_return, deposit_rate, spread):
    """Per-unit-mark quarterly household budget error at unchanged prices."""
    response = np.asarray(kernel, dtype=float)
    _finite(response, initial_a, annual_return, deposit_rate, spread)
    if response.ndim != 2 or response.shape[0] != len(OUTPUTS):
        raise ValueError("expected kernel[output,quarter]")
    _, c, a, b, cost, loans, cash = response
    # Initial mark changes A, not B. It is not a wage or a transfer.
    saving = np.diff(a + b, prepend=initial_a)
    return saving - DT * (cash + annual_return*a + deposit_rate*b - spread*loans - c - cost)


def from_policy(state, *, wage, phi, gamma_c, z_generator, horizon,
                annual_return, deposit_rate, spread):
    """One residence, fixed archived policy. No invocation at import time."""
    obs = observables(state, wage=wage, phi=phi, gamma_c=gamma_c)
    grid = CorrectedDiagnosticGrid(state["b"], state["a"], state["z"])
    q = assemble_consumed_drift_generator(
        grid, mu_b=state["mu_b"], mu_a=state["mu_a"], z_generator=z_generator
    ).q
    m = state["mass"]
    if np.max(abs(q.T @ m.ravel(order="F"))) >= 1e-10:
        raise ValueError("initial mass inconsistent with baseline generator")
    transition = splu((sparse.eye(m.size, format="csc") - DT*q).tocsc())
    kernels = propagate(state["a"], m, obs, horizon=horizon,
                        advance=lambda values: transition.solve(values, trans="T"))
    initial_a = float(m.ravel(order="F") @ obs[:, OUTPUTS.index("A")])
    for path in (kernels.downside, kernels.upside(edge="last"), kernels.upside(edge="wide")):
        gap = budget_gap(path, initial_a=initial_a, annual_return=annual_return,
                         deposit_rate=deposit_rate, spread=spread)
        if np.max(abs(gap)) > 1e-9 * max(1., abs(initial_a)):
            raise ValueError("opening wealth response violates the household budget")
    return kernels
