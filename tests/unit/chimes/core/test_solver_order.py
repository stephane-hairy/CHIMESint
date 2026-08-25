"""
The RK4 scheme must stay fourth-order on the differential variables.

SPEC-1 changed how state variables are stored; it must not touch the accuracy of
the integration itself. Measured against scipy at near-machine tolerance.
"""
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

import chimes as chm  # noqa: E402

pytest.importorskip('scipy')
from scipy.integrate import solve_ivp  # noqa: E402

# Sampled on the grid for every dt below, and short enough that chaotic
# amplification does not yet dominate the discretisation error.
T_EVAL = 0.8
DTS = [0.04, 0.02, 0.01, 0.005]


def _reference():
    hub = chm.Hub('Lorenz_Attractor', verb=False)
    R = hub.get_dfields()
    sig, rho, bet = (float(np.ravel(R[k]['value'])[0])
                     for k in ('lor_sigma', 'lor_rho', 'lor_beta'))
    y0 = [float(np.ravel(R[k]['initial'])[0]) for k in 'xyz']

    def rhs(_t, u):
        return [sig * (u[1] - u[0]), u[0] * (rho - u[2]) - u[1], u[0] * u[1] - bet * u[2]]

    sol = solve_ivp(rhs, [0, T_EVAL], y0, rtol=1e-13, atol=1e-15, dense_output=True)
    return np.asarray(sol.sol(T_EVAL))


def _error_at(dt, reference):
    hub = chm.Hub('Lorenz_Attractor', verb=False)
    hub.set_fields(Tsim=T_EVAL + 5 * dt, dt=dt, verb=False)
    hub.run(verb=False)
    R = hub.get_dfields()
    t = R['time']['value'][:, 0, 0, 0, 0]
    i = int(np.nanargmin(np.abs(t - T_EVAL)))
    assert abs(t[i] - T_EVAL) < 1e-9, f'dt={dt}: t={T_EVAL} is not on the grid'
    got = np.array([R[k]['value'][i, 0, 0, 0, 0] for k in 'xyz'])
    return float(np.linalg.norm(got - reference))


def test_rk4_is_fourth_order():
    reference = _reference()
    errors = [_error_at(dt, reference) for dt in DTS]

    # Halving dt must divide the error by at least 12 (theory: 16; chaotic
    # amplification and round-off keep the observed ratio noisy but well above
    # the 4 that a second-order scheme would give).
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    assert all(r > 12 for r in ratios), (
        'RK4 lost its convergence order.\n'
        + '\n'.join(f'  dt={dt:<8} err={e:.3e}' for dt, e in zip(DTS, errors))
        + f'\n  ratios={[round(r, 1) for r in ratios]} (expected > 12, ideally 16)')
    assert errors[-1] < 1e-5, f'RK4 absolute accuracy degraded: {errors[-1]:.3e}'
