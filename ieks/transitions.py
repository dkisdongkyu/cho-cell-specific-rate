"""Event-wise transition functions of the augmented state.

The augmented state is xa = [Xv, C_1..C_d, V, mu_net, nu_1..nu_d] (length 2d + 3).
Each function returns the next state and, if requested, its Jacobian.
"""
import numpy as np


def sampling(xa, Vs, return_jacobian=False):
    """Sampling removes volume Vs; concentrations and cell density are unchanged."""
    d = (len(xa) - 3) // 2
    xa_next = xa.copy()
    xa_next[d + 1] -= Vs
    if return_jacobian:
        return xa_next, np.eye(2 * d + 3)
    return xa_next


def bolus_feeding(xa, C_bf, V_bf, return_jacobian=False):
    """Instantaneous addition of volume V_bf with concentrations C_bf."""
    d = (len(xa) - 3) // 2
    xa_next = xa.copy()
    Xv, C, V = xa[0], xa[1:d + 1], xa[d + 1]

    V_next = V + V_bf
    xa_next[0] = Xv * V / V_next
    xa_next[1:d + 1] = (C * V + C_bf * V_bf) / V_next
    xa_next[d + 1] = V_next

    if not return_jacobian:
        return xa_next
    F = np.eye(2 * d + 3)
    invVn = 1.0 / V_next
    invVn2 = invVn ** 2
    for i in range(d + 1):
        F[i, i] = V * invVn
        if i == 0:
            F[i, d + 1] = Xv * V_bf * invVn2
        else:
            F[i, d + 1] = V_bf * invVn2 * (C[i - 1] - C_bf[i - 1])
    return xa_next, F


def temporal_propagation(xa, dt, V_in=0.0, N_in=None, return_jacobian=False):
    """Analytic solution over dt with constant rates and inlet (V_in, N_in)."""
    d = (len(xa) - 3) // 2
    if N_in is None:
        N_in = np.zeros(d, dtype=float)

    Xv, C, V = xa[0], xa[1:d + 1], xa[d + 1]
    mu, nu = xa[d + 2], xa[d + 3:]

    xa_next = xa.copy()
    V_next = V + V_in
    XvV = Xv * V
    a = mu * dt
    E = np.exp(a)
    Em1 = np.expm1(a)
    Xv_next = XvV * E / V_next

    # g = (exp(mu dt) - 1) / mu and dg/dmu, with the mu -> 0 limits
    if abs(mu) < 1e-9:
        g = dt
        dg = 0.5 * dt * dt
    elif abs(a) < 1e-12:
        g = dt + 0.5 * mu * dt * dt + (mu ** 2) * (dt ** 3) / 6.0
        dg = 0.5 * dt * dt + mu * (dt ** 3) / 3.0
    else:
        g = Em1 / mu
        dg = (mu * (dt * E) - Em1) / (mu ** 2)

    num_C = C * V + N_in + nu * XvV * g
    xa_next[0] = Xv_next
    xa_next[1:d + 1] = num_C / V_next
    xa_next[d + 1] = V_next

    if not return_jacobian:
        return xa_next
    n = 2 * d + 3
    F = np.zeros((n, n), dtype=float)
    invVn = 1.0 / V_next
    invVn2 = invVn * invVn

    F[0, 0] = V * E * invVn
    F[0, d + 1] = E * Xv * (V_in * invVn2)
    F[0, d + 2] = Xv_next * dt

    F[1:d + 1, 0] = (nu * V * g) * invVn
    F[1:d + 1, 1:d + 1] = np.eye(d) * (V * invVn)
    dnum_dV = C + nu * Xv * g
    F[1:d + 1, d + 1] = (dnum_dV * V_next - num_C) * invVn2
    F[1:d + 1, d + 2] = (nu * XvV * dg) * invVn
    F[1:d + 1, d + 3:] = np.eye(d) * (XvV * g * invVn)

    F[d + 1, d + 1] = 1.0
    F[d + 2, d + 2] = 1.0
    F[d + 3:, d + 3:] = np.eye(d)
    return xa_next, F
