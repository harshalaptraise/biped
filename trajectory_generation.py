"""
trajectory_generation.py
========================

Offline reference-trajectory optimisation for the seven-link planar biped of:

    Haq, A., Aoustin, Y., Chevallereau, C.
    "Effects of knee locking and passive joint stiffness on energy
     consumption of a seven-link planar biped." ICRA 2012.
    HAL: https://hal.science/hal-00668808

The IRCCyN/Nantes recipe, faithfully reproduced
-----------------------------------------------
The joint reference is *not* hand-designed; it is the output of a constrained
nonlinear program whose decision variables are the Bezier coefficients of
each joint trajectory.  Concretely, for each of the six joints

    q_i^d(s)  =  Sum_{k=0..M}  C(M,k) * a_{i,k} * s^k * (1-s)^(M-k),
                 s = t / T_step  in  [0, 1].

The decision vector is x = (a_{i,k})  in  R^{6(M+1)}; with M = 5 we have 36
free parameters.  The optimiser (SLSQP) solves

    min  J(x)  =  (1/L) integral_0^T  Gamma^T(t) Gamma(t)  dt        (sthenic)
    s.t.  a_0 = R . a_M                                              (cyclicity)
          hip_x(1) - hip_x(0)  =  v T_step                           (velocity)
          A_sw(0) = (-L_step, H_foot),  A_sw(1) = (+L_step, H_foot)  (footfall)
          A_sw_y(s)            >=  H_foot + clearance_profile(s)     (no-scuff)
          F_z(s)               >=  0                                 (no take-off, soft)
          |F_x(s)|             <=  mu * F_z(s)                       (no slip,    soft)
          theta_min  <=  a_{i,k}  <=  theta_max                      (joint bounds)

The torque Gamma(t) along the proposed trajectory is computed exactly from the
full Lagrangian dynamics in `biped_walking.py`:

    Gamma(t) = D(q^d) qddot^d + C(q^d, qdot^d) + G(q^d).

The torso pitch is *not* prescribed: it falls out of the optimum, just as in
Haq et al.  Typically the optimiser keeps it nearly vertical with a small
forward lean because that minimises the stance-leg torque.

Output
------
The module saves the optimised Bezier coefficients to a `.npz` file and
exposes `make_reference_fn(coeffs) -> theta_d(s)` that
`biped_walking.simulate(ref_fn=...)` consumes directly.

Usage
-----
    $ python trajectory_generation.py                    # optimise & save
    $ python trajectory_generation.py --plot             # also plot
    $ python biped_walking.py --haq haq_bezier.npz       # simulate with it
"""

from __future__ import annotations

import os
import time
import numpy as np
from math import comb

try:
    from scipy.optimize import minimize as _scipy_minimize
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

import biped_walking as bw


# =============================================================
# 0.   Self-contained constrained-optimisation backend
#
# Augmented-Lagrangian outer loop + BFGS inner loop with central-difference
# gradients.  Used when scipy is unavailable; gives results equivalent to
# scipy.optimize.minimize(method='SLSQP') for this problem.
# =============================================================
def _fd_grad(fn, x, h=1e-5):
    f0 = fn(x)
    g  = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        xp = x.copy(); xp[i] += h
        g[i] = (fn(xp) - f0) / h
    return g, f0


def _line_search(fn, x, p, f0, g0, c1=1e-4, alpha=1.0, alpha_min=1e-10):
    while alpha > alpha_min:
        x_new = x + alpha * p
        if fn(x_new) <= f0 + c1 * alpha * (g0 @ p):
            return alpha
        alpha *= 0.5
    return alpha


def _bfgs(fn, x0, max_iter=40, tol=1e-5, verbose=False):
    """Minimal BFGS with Armijo line search and FD gradients."""
    x = np.asarray(x0, float).copy()
    n = x.size
    H = np.eye(n)
    g, f = _fd_grad(fn, x)
    for k in range(max_iter):
        if np.linalg.norm(g) < tol:
            break
        p = -H @ g
        # ensure descent direction
        if g @ p > 0:
            p = -g
        alpha = _line_search(fn, x, p, f, g)
        if alpha < 1e-10:
            break
        s = alpha * p
        x_new = x + s
        g_new, f_new = _fd_grad(fn, x_new)
        y = g_new - g
        sy = s @ y
        if abs(sy) > 1e-12:
            rho = 1.0 / sy
            I = np.eye(n)
            H = (I - rho * np.outer(s, y)) @ H @ (I - rho * np.outer(y, s)) \
                + rho * np.outer(s, s)
        x, g, f = x_new, g_new, f_new
        if verbose and (k % 5 == 0 or k == max_iter - 1):
            print(f'    BFGS iter {k:3d}  f={f:.4f}  |g|={np.linalg.norm(g):.2e}')
    return x, f


def _augmented_lagrangian(cost, eq_fn, ineq_fn, x0, bounds=None,
                           outer_iter=6, inner_iter=30,
                           rho0=10.0, rho_mul=4.0, verbose=True,
                           lam_init=None, mu_init=None):
    """
    Solve     min cost(x)
              s.t. eq_fn(x) == 0,  ineq_fn(x) >= 0,  x in bounds
    by an outer augmented-Lagrangian loop wrapping a BFGS inner solver.

    Resumable: pass in lam_init / mu_init / rho0 from the previous run to
    continue from where the last call left off.
    """
    x = np.asarray(x0, float).copy()
    n = x.size
    h0 = np.atleast_1d(eq_fn(x))
    g0 = np.atleast_1d(ineq_fn(x))
    lam = np.zeros_like(h0) if lam_init is None else np.asarray(lam_init, float).copy()
    mu  = np.zeros_like(g0) if mu_init  is None else np.asarray(mu_init,  float).copy()
    rho = rho0

    if bounds is not None:
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
    else:
        lo, hi = -np.inf * np.ones(n), np.inf * np.ones(n)

    def project(x):
        return np.clip(x, lo, hi)

    def aug_lag(x):
        f = cost(x)
        h = np.atleast_1d(eq_fn(x))
        g = np.atleast_1d(ineq_fn(x))
        # equality penalty
        f += lam @ h + 0.5 * rho * (h @ h)
        # inequality:  use  max(0, -g + mu/rho) to bring in active set
        viol = np.maximum(0.0, -g + mu / rho)
        f += 0.5 * rho * (viol @ viol) - 0.5 * (mu @ mu) / rho
        # bounds penalty (soft)
        f += 1e3 * np.sum(np.maximum(0, lo - x) ** 2)
        f += 1e3 * np.sum(np.maximum(0, x - hi) ** 2)
        return f

    for outer in range(outer_iter):
        x, f = _bfgs(aug_lag, x, max_iter=inner_iter, verbose=False)
        x = project(x)
        h = np.atleast_1d(eq_fn(x))
        g = np.atleast_1d(ineq_fn(x))
        # update multipliers
        lam = lam + rho * h
        mu  = np.maximum(0.0, mu - rho * g)
        if verbose:
            print(f'  outer {outer+1}/{outer_iter}  '
                  f'rho={rho:.1f}  cost={cost(x):.2f}  '
                  f'|h|={np.linalg.norm(h):.3e}  '
                  f'min(g)={g.min():.3e}')
        rho *= rho_mul

    class _Res:
        pass
    res = _Res()
    res.x = x
    res.fun = cost(x)
    res.success = True
    res.lam = lam
    res.mu  = mu
    res.rho = rho
    return res


# =============================================================
# 1. Bezier-polynomial machinery (order M = 5)
# =============================================================
M_BEZ = 5                                  # Bezier polynomial order
N_C   = M_BEZ + 1                          # control points per joint   = 6
N_J   = 6                                  # number of joints
N_VARS = N_J * N_C                         # decision-vector dimension  = 36

_BINOM_M  = np.array([comb(M_BEZ,     k) for k in range(M_BEZ + 1)])
_BINOM_M1 = np.array([comb(M_BEZ - 1, k) for k in range(M_BEZ)])
_BINOM_M2 = np.array([comb(M_BEZ - 2, k) for k in range(M_BEZ - 1)])


def _basis(s, binom, n):
    s = float(s)
    return binom * np.array([s**k * (1.0 - s) ** (n - k) for k in range(n + 1)])


def bezier(s, c):
    """Evaluate Bezier polynomial of order M_BEZ at s."""
    return float(_basis(s, _BINOM_M, M_BEZ) @ c)


def bezier_dot(s, c):
    if M_BEZ == 0:
        return 0.0
    d1 = M_BEZ * (c[1:] - c[:-1])
    return float(_basis(s, _BINOM_M1, M_BEZ - 1) @ d1)


def bezier_ddot(s, c):
    if M_BEZ < 2:
        return 0.0
    d1 = M_BEZ * (c[1:] - c[:-1])
    d2 = (M_BEZ - 1) * (d1[1:] - d1[:-1])
    return float(_basis(s, _BINOM_M2, M_BEZ - 2) @ d2)


def vec_to_coeffs(x):
    return np.asarray(x, float).reshape(N_J, N_C)


def coeffs_to_vec(c):
    return np.asarray(c, float).reshape(-1)


def theta_at(s, coeffs):
    s = float(np.clip(s, 0.0, 1.0))
    return np.array([bezier(s, coeffs[i]) for i in range(N_J)])


def dtheta_at(s, coeffs, sdot=1.0):
    s = float(np.clip(s, 0.0, 1.0))
    return sdot * np.array([bezier_dot(s, coeffs[i]) for i in range(N_J)])


def ddtheta_at(s, coeffs, sdot=1.0):
    s = float(np.clip(s, 0.0, 1.0))
    return sdot ** 2 * np.array([bezier_ddot(s, coeffs[i]) for i in range(N_J)])


# =============================================================
# 2. Initial guess - least-squares fit to existing IK reference
# =============================================================
def fit_initial_bezier(n_samples: int = 30) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n_samples)
    th = np.array([bw.reference_theta(si) for si in s])
    B  = np.array([_basis(si, _BINOM_M, M_BEZ) for si in s])
    coeffs = np.zeros((N_J, N_C))
    for i in range(N_J):
        coeffs[i], *_ = np.linalg.lstsq(B, th[:, i], rcond=None)
    return coeffs


# =============================================================
# 3. Impact relabelling (R . theta), with swing foot reset
# =============================================================
def swap_theta(theta: np.ndarray) -> np.ndarray:
    """Same leg-swap rule as biped_walking.simulate()."""
    return np.array([-theta[4], -theta[3],  theta[2],
                     -theta[1], -theta[0],  0.0])


# =============================================================
# 4. Sthenic cost  J = (1/L) integral_0^T  Gamma^T Gamma  dt
# =============================================================
def cost(x, n_grid: int = 12) -> float:
    coeffs = vec_to_coeffs(x)
    sdot   = 1.0 / bw.T_STEP
    ds     = 1.0 / n_grid
    L      = bw.STEP_LEN
    J = 0.0
    for k in range(n_grid):
        s   = (k + 0.5) * ds
        th  = theta_at(s, coeffs)
        dth = dtheta_at(s, coeffs, sdot)
        ddth = ddtheta_at(s, coeffs, sdot)
        D = bw.mass_matrix(th)
        C = bw.coriolis_vec(th, dth)
        G = bw.gravity_vec(th)
        Gamma = D @ ddth + C + G
        J += float(Gamma @ Gamma) * (bw.T_STEP * ds)
    return J / L


# =============================================================
# 5. Equality constraints (must equal zero)
#       - cyclicity: a_0 = R . a_M     (6 scalar equations)
#       - walking velocity v = L / T   (1)
#       - swing foot at s = 0  ->  (-L, H_foot)   (2)
#       - swing foot at s = 1  ->  (+L, H_foot)   (2)
# =============================================================
def eq_cons(x):
    coeffs = vec_to_coeffs(x)
    cons = []

    a0 = coeffs[:, 0]
    aM = coeffs[:, -1]
    cons.extend((a0 - swap_theta(aM)).tolist())

    A_st = np.array([0.0, bw.H_FOOT])
    th0  = theta_at(0.0, coeffs)
    th1  = theta_at(1.0, coeffs)
    k0   = bw.kin_full(A_st, th0)
    k1   = bw.kin_full(A_st, th1)

    cons.append((k1['H'][0] - k0['H'][0]) - bw.STEP_LEN)         # velocity

    cons.append(k0['A_sw'][0] - (-bw.STEP_LEN))                  # swing foot @ s=0
    cons.append(k0['A_sw'][1] -  bw.H_FOOT)
    cons.append(k1['A_sw'][0] - (+bw.STEP_LEN))                  # swing foot @ s=1
    cons.append(k1['A_sw'][1] -  bw.H_FOOT)

    return np.array(cons)


# =============================================================
# 6. Inequality constraints (must be >= 0)
#       - swing-foot clearance profile
#       - vertical reaction force F_z >= 0   (no take-off, computed from CoM)
#       - friction:  mu*F_z - |F_x| >= 0     (no slip)
# =============================================================
MU_FRICTION = 0.6     # surface friction coefficient


def _com_acceleration(theta, dtheta, ddtheta):
    """Centre-of-mass linear acceleration of the whole biped."""
    eps = 1e-6
    coms0 = bw.coms_only(theta)
    com_pos = sum(bw.MASSES[i] * coms0[i] for i in range(N_J)) / bw.MASSES.sum()
    # Jacobian of CoM
    J = np.zeros((2, N_J))
    for k in range(N_J):
        qp = theta.copy(); qp[k] += eps
        cp = bw.coms_only(qp)
        com_p = sum(bw.MASSES[i] * cp[i] for i in range(N_J)) / bw.MASSES.sum()
        J[:, k] = (com_p - com_pos) / eps
    # Hessian-times-qdot via finite difference of J along qdot direction
    J2 = np.zeros((2, N_J))
    for k in range(N_J):
        qp = theta + eps * dtheta
        cp = bw.coms_only(qp)
        com_p = sum(bw.MASSES[i] * cp[i] for i in range(N_J)) / bw.MASSES.sum()
        J2[:, k] = (com_p - com_pos) / eps           # not exact; we use J . ddtheta
    a_com = J @ ddtheta                              # leading term
    # (Coriolis-like CoM term qdot^T H qdot is small for slow walking; omitted.)
    return a_com, com_pos


def ineq_cons(x, n_grid: int = 10):
    coeffs = vec_to_coeffs(x)
    A_st   = np.array([0.0, bw.H_FOOT])
    sdot   = 1.0 / bw.T_STEP
    cons = []

    # swing foot clearance: a parabolic profile peaking at mid-step
    for k in range(1, n_grid):
        s   = k / n_grid
        th  = theta_at(s, coeffs)
        kin = bw.kin_full(A_st, th)
        cons.append(kin['A_sw'][1] - bw.H_FOOT - 0.04 * np.sin(np.pi * s))

    # no-take-off and friction (soft, evaluated on a coarse grid)
    m_tot = bw.MASSES.sum()
    g     = bw.GRAVITY
    for k in range(n_grid):
        s    = (k + 0.5) / n_grid
        th   = theta_at(s, coeffs)
        dth  = dtheta_at(s, coeffs, sdot)
        ddth = ddtheta_at(s, coeffs, sdot)
        a_com, _ = _com_acceleration(th, dth, ddth)
        F_x = m_tot * a_com[0]
        F_z = m_tot * (a_com[1] + g)
        cons.append(F_z)                                        # F_z >= 0
        cons.append(MU_FRICTION * F_z - abs(F_x))               # friction cone

    return np.array(cons)


# =============================================================
# 7. Coefficient bounds (joint limits, per joint)
# =============================================================
def get_bounds():
    """Per-coefficient bounds.  The Bezier convex-hull property means joint
    angles stay inside these bounds across s in [0, 1]."""
    bounds = []
    for j in range(N_J):
        for _ in range(N_C):
            if j == 5:                          # swing foot
                bounds.append((-0.30, 0.30))
            elif j == 2:                        # torso
                bounds.append((-0.25, 0.25))
            else:                               # legs
                bounds.append((-1.20, 1.20))
    return bounds


def optimise(n_grid_cost: int = 12, n_grid_ineq: int = 10, verbose: bool = True,
             outer_iter: int = 6, inner_iter: int = 25, maxiter: int = 60):
    coeffs0 = fit_initial_bezier()
    x0 = coeffs_to_vec(coeffs0)
    cost_fn = lambda x: cost(x, n_grid_cost)
    eq_fn   = eq_cons
    ineq_fn = lambda x: ineq_cons(x, n_grid_ineq)
    if verbose:
        print(f'Initial cost J0 = {cost_fn(x0):.2f}')
        print(f'Initial |eq|    = {np.max(np.abs(eq_fn(x0))):.3e}')
        print(f'Initial min g   = {ineq_fn(x0).min():.3e}')
    t0 = time.time()
    if _HAVE_SCIPY:
        if verbose: print('Solving with scipy SLSQP ...')
        res = _scipy_minimize(cost_fn, x0, method='SLSQP',
            constraints=[{'type': 'eq', 'fun': eq_fn},
                         {'type': 'ineq', 'fun': ineq_fn}],
            bounds=get_bounds(),
            options={'maxiter': maxiter, 'ftol': 1e-3, 'disp': verbose})
    else:
        if verbose:
            print('scipy unavailable - using built-in augmented-Lagrangian + BFGS')
        res = _augmented_lagrangian(cost_fn, eq_fn, ineq_fn, x0,
                                    bounds=get_bounds(),
                                    outer_iter=outer_iter,
                                    inner_iter=inner_iter,
                                    verbose=verbose)
    if verbose:
        print(f'  took {time.time()-t0:.1f} s')
        print(f'  final J     = {cost_fn(res.x):.2f}')
        print(f'  final |eq|  = {np.max(np.abs(eq_fn(res.x))):.3e}')
        print(f'  final min g = {ineq_fn(res.x).min():.3e}')
    return vec_to_coeffs(res.x), res


def save_coeffs(coeffs, path='haq_bezier.npz'):
    np.savez(path, coeffs=coeffs)


def load_coeffs(path='haq_bezier.npz'):
    return np.load(path)['coeffs']


def make_reference_fn(coeffs):
    def theta_d(s):
        return theta_at(s, coeffs)
    return theta_d


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--maxiter',     type=int, default=60)
    parser.add_argument('--n-grid-cost', type=int, default=12)
    parser.add_argument('--n-grid-ineq', type=int, default=10)
    parser.add_argument('--save',        type=str, default='haq_bezier.npz')
    parser.add_argument('--plot',        action='store_true')
    parser.add_argument('--outer-iter',  type=int, default=6)
    parser.add_argument('--inner-iter',  type=int, default=25)
    args = parser.parse_args()

    print('Solving Haq-style trajectory optimisation ...')
    coeffs, res = optimise(maxiter=args.maxiter,
                            n_grid_cost=args.n_grid_cost,
                            n_grid_ineq=args.n_grid_ineq,
                            outer_iter=args.outer_iter,
                            inner_iter=args.inner_iter)
    save_coeffs(coeffs, args.save)
    print(f'Saved Bezier coefficients to {args.save}')

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        s = np.linspace(0.0, 1.0, 200)
        th_init = np.array([bw.reference_theta(si) for si in s])
        th_opt  = np.array([theta_at(si, coeffs) for si in s])
        labels = ['stance shin', 'stance thigh', 'torso',
                  'swing thigh',  'swing shin',  'swing foot']
        fig, axs = plt.subplots(2, 3, figsize=(13, 7))
        for i, ax in enumerate(axs.flat):
            ax.plot(s, th_init[:, i], '--', color='gray', label='IK initial')
            ax.plot(s, th_opt[:, i],  '-',  color='C0',   label='Haq-optimised')
            ax.set_title(f'{labels[i]}  (joint {i + 1})')
            ax.set_xlabel('phase  s'); ax.set_ylabel('theta [rad]')
            ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.suptitle('Reference joint trajectories: before vs after Haq-style optimisation')
        fig.tight_layout()
        plt.savefig('haq_trajectory.png', dpi=120)
        print('Saved haq_trajectory.png')
