"""
Sagittal-plane biped walking - FULL DYNAMICS
=============================================

Stand-alone Python reproduction of the simulation framework of:

    Oza, H. B., Orlov, Y. V., Spurgeon, S. K., Aoustin, Y., Chevallereau, C.
    "Finite time tracking of a fully actuated biped robot with pre-specified
     settling time: a second order sliding mode synthesis."
    IEEE ICRA 2014, Hong Kong.   https://kar.kent.ac.uk/41717/

Now with the full Lagrangian dynamics:

    D(q) qddot + C(q, qdot) + G(q) = Gamma + Gamma_omega   ... Eq. (5,12)
    Gamma = D(q) ( qddot_d + u ) + C(q, qdot) + G(q)       ... pre-feedback Eq. (9)
    edot1 = e2 ;   edot2 = u + D^{-1} Gamma_omega          ... Eq. (1)
    u(e1, e2)  = twisting + boundary-layer smoothing       ... Eq. (10)

What changed from the earlier (kinematic) version
-------------------------------------------------
* `mass_matrix(q)`, `gravity_vec(q)`, `coriolis_vec(q, qdot)` derive from the
  7-link Lagrangian (point-mass + uniform-rod inertia for each segment).
* Joint torque `Gamma` is computed by the pre-feedback at every time step.
* The hip force F_omega = (50 N, 2.5 N) of Sec V-C is mapped into joint
  torque space via the hip Jacobian (Eq. 11), giving an effective bound that
  the paper uses to certify N = 19.2.
* The reference trajectory now includes a periodic torso pitch a la Fig. 8.
* Feet are drawn as triangles (heel, toe, ankle).

Run
---
    $ python biped_walking.py
    $ python biped_walking.py --save walk.gif --steps 6 --slow 1.5
    $ python biped_walking.py --no-disturb
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# =============================================================
# 1. Physical parameters (RABBIT-like, IRCCyN Nantes)
# =============================================================
L_SHIN, L_THIGH, L_TORSO = 0.40, 0.40, 0.625        # link lengths        [m]
L_FOOT, H_FOOT           = 0.20, 0.04               # foot length, height [m]
GRAVITY                  = 9.81

M_SHIN, M_THIGH, M_TORSO, M_FOOT = 3.2, 6.8, 12.0, 1.0    # masses [kg]

# Uniform-rod inertia about CoM
I_SHIN  = M_SHIN  * L_SHIN  ** 2 / 12.0
I_THIGH = M_THIGH * L_THIGH ** 2 / 12.0
I_TORSO = M_TORSO * L_TORSO ** 2 / 12.0
I_FOOT  = M_FOOT  * L_FOOT  ** 2 / 12.0

# CoM along each link, fraction from the "lower" end
R_SHIN, R_THIGH, R_TORSO, R_FOOT = 0.5, 0.5, 0.5, 0.5

MASSES   = np.array([M_SHIN, M_THIGH, M_TORSO, M_THIGH, M_SHIN, M_FOOT])
INERTIAS = np.array([I_SHIN, I_THIGH, I_TORSO, I_THIGH, I_SHIN, I_FOOT])


# =============================================================
# 2. Walking gait parameters (paper, Section V)
# =============================================================
T_STEP     = 0.53                    # step duration   [s]
V_WALK     = 0.50                    # walking speed   [m/s]
STEP_LEN   = T_STEP * V_WALK         # step length     [m]
HIP_LOW    = 0.72                    # hip height at heel-strike   [m]
HIP_HIGH   = 0.75                    # hip height at mid-stance    [m]
FOOT_LIFT  = 0.10                    # peak swing foot clearance   [m]
TORSO_OFF  = 0.05                    # mean torso forward lean     [rad]
TORSO_AMP  = 0.10                    # torso pitch amplitude       [rad]


# =============================================================
# 3. Forward kinematics
#
# Convention: theta is a 6-vector of *absolute* segment angles.
#   theta[0]  stance shin   from +y, +ve forward   (going UP)
#   theta[1]  stance thigh  from +y, +ve forward   (going UP)
#   theta[2]  torso         from +y, +ve forward   (going UP)
#   theta[3]  swing thigh   from -y, +ve forward   (going DOWN)
#   theta[4]  swing shin    from -y, +ve forward   (going DOWN)
#   theta[5]  swing foot    from +x, +ve toe up    (foot direction)
# =============================================================
def kin_full(stance_world: np.ndarray, theta: np.ndarray) -> dict:
    th_sh, th_th, th_tr, th_swh, th_sws, th_swf = theta
    A = np.asarray(stance_world, float)

    # Stance leg (going UP)
    K_st = A    + L_SHIN  * np.array([np.sin(th_sh),  np.cos(th_sh)])
    H    = K_st + L_THIGH * np.array([np.sin(th_th),  np.cos(th_th)])
    head = H    + L_TORSO * np.array([np.sin(th_tr),  np.cos(th_tr)])

    # Swing leg (going DOWN)
    K_sw = H    + L_THIGH * np.array([np.sin(th_swh), -np.cos(th_swh)])
    A_sw = K_sw + L_SHIN  * np.array([np.sin(th_sws), -np.cos(th_sws)])

    # Triangular swing foot: ankle = apex, heel and toe = ground corners.
    fwd = np.array([np.cos(th_swf), np.sin(th_swf)])
    nrm = np.array([-np.sin(th_swf), np.cos(th_swf)])      # foot 'up' normal
    foot_bot  = A_sw - H_FOOT * nrm
    Heel_sw   = foot_bot - 0.30 * L_FOOT * fwd
    Toe_sw    = foot_bot + 0.70 * L_FOOT * fwd

    # Triangular stance foot (kept flat against the ground)
    St_heel = A + np.array([-0.30 * L_FOOT, -H_FOOT])
    St_toe  = A + np.array([+0.70 * L_FOOT, -H_FOOT])

    # Centres of mass
    p_sh  = A    + R_SHIN  * L_SHIN  * np.array([np.sin(th_sh),  np.cos(th_sh)])
    p_th  = K_st + R_THIGH * L_THIGH * np.array([np.sin(th_th),  np.cos(th_th)])
    p_tr  = H    + R_TORSO * L_TORSO * np.array([np.sin(th_tr),  np.cos(th_tr)])
    p_swh = H    + R_THIGH * L_THIGH * np.array([np.sin(th_swh), -np.cos(th_swh)])
    p_sws = K_sw + R_SHIN  * L_SHIN  * np.array([np.sin(th_sws), -np.cos(th_sws)])
    p_swf = 0.5 * (Heel_sw + Toe_sw)

    return dict(A=A, K_st=K_st, H=H, head=head, K_sw=K_sw, A_sw=A_sw,
                Heel_sw=Heel_sw, Toe_sw=Toe_sw,
                St_heel=St_heel, St_toe=St_toe,
                coms=[p_sh, p_th, p_tr, p_swh, p_sws, p_swf])


def coms_only(q: np.ndarray):
    """CoM positions in stance-ankle frame (used by the dynamics)."""
    return kin_full(np.array([0.0, 0.0]), q)['coms']


def hip_only(q: np.ndarray):
    return kin_full(np.array([0.0, 0.0]), q)['H']


# =============================================================
# 4. Lagrangian dynamics:  D(q) qddot + C(q, qdot) + G(q) = Gamma
#
# Each absolute segment angle is its own generalised coordinate, so the
# angular-velocity Jacobian is the identity (each segment rotates at qdot[i]
# in magnitude).  Translational kinetic energy is 0.5 * sum_i m_i ||J_i qdot||^2
# where J_i = d p_i / d q.  The mass matrix is therefore
#
#     D(q) = sum_i ( m_i  J_i^T J_i )  +  diag(I_i)
# =============================================================
_EPS_FD = 1e-6     # finite-difference step for Jacobians
_EPS_PE = 1e-5     # finite-difference step for d(potential)/dq
_EPS_DD = 1e-5     # finite-difference step for dD/dq


def _com_jacobians(q):
    """6 x 2 x 6 array of d(CoM_i)/d(q_k)."""
    coms0 = coms_only(q)
    J = np.zeros((6, 2, 6))
    for k in range(6):
        qp = q.copy(); qp[k] += _EPS_FD
        comsp = coms_only(qp)
        for i in range(6):
            J[i, :, k] = (comsp[i] - coms0[i]) / _EPS_FD
    return J


def mass_matrix(q):
    Js = _com_jacobians(q)
    D = np.zeros((6, 6))
    for i in range(6):
        D += MASSES[i] * (Js[i].T @ Js[i])
    D += np.diag(INERTIAS)
    # symmetrise to kill finite-difference noise
    return 0.5 * (D + D.T)


def potential_energy(q):
    return float(sum(MASSES[i] * GRAVITY * coms_only(q)[i][1] for i in range(6)))


def gravity_vec(q):
    G = np.zeros(6)
    for k in range(6):
        qp = q.copy(); qp[k] += _EPS_PE
        qm = q.copy(); qm[k] -= _EPS_PE
        G[k] = (potential_energy(qp) - potential_energy(qm)) / (2 * _EPS_PE)
    return G


def coriolis_vec(q, qdot):
    """C(q, qdot) qdot via Christoffel symbols of the first kind."""
    dD = np.zeros((6, 6, 6))
    for k in range(6):
        qp = q.copy(); qp[k] += _EPS_DD
        qm = q.copy(); qm[k] -= _EPS_DD
        dD[:, :, k] = (mass_matrix(qp) - mass_matrix(qm)) / (2 * _EPS_DD)

    # Vectorised Christoffel:  C_i = sum_jk Gamma^k_ij qdot_j qdot_k
    # with Gamma^k_ij = 0.5 ( dD_ij/dq_k + dD_ik/dq_j - dD_jk/dq_i )
    C = np.zeros(6)
    for i in range(6):
        Ci = 0.0
        for j in range(6):
            for k in range(6):
                cijk = 0.5 * (dD[i, j, k] + dD[i, k, j] - dD[j, k, i])
                Ci += cijk * qdot[j] * qdot[k]
        C[i] = Ci
    return C


def hip_jacobian(q):
    """d(hip_pos)/d(q) - used to map a hip force into joint torques (Eq. 11)."""
    H0 = hip_only(q)
    J = np.zeros((2, 6))
    for k in range(6):
        qp = q.copy(); qp[k] += _EPS_FD
        J[:, k] = (hip_only(qp) - H0) / _EPS_FD
    return J


# =============================================================
# 5. Reference cyclic gait (Cartesian plan + 2-link IK)
# =============================================================
def cartesian_plan(s: float):
    s = float(np.clip(s, 0.0, 1.0))
    x_hip = -STEP_LEN / 2.0 + STEP_LEN * s
    y_hip = HIP_LOW + (HIP_HIGH - HIP_LOW) * np.sin(np.pi * s) ** 2
    x_sw  = -STEP_LEN + 2.0 * STEP_LEN * s
    y_sw  = H_FOOT + FOOT_LIFT * np.sin(np.pi * s) ** 2 * (4.0 / np.pi)
    # Periodic torso pitch (matches stick-diagram Fig. 8): forward in early
    # stance, vertical at mid-stance, backward in late stance.  Returns to
    # the same value at s=0 and s=1 so the reference is C^0-continuous.
    th_torso = TORSO_OFF + TORSO_AMP * np.sin(2.0 * np.pi * s)
    th_sw_ft = 0.0
    return x_hip, y_hip, x_sw, y_sw, th_torso, th_sw_ft


def _ik_two_link(top, bottom, L_upper, L_lower, going_up: bool):
    dx, dy = bottom[0] - top[0], bottom[1] - top[1]
    d = float(np.clip(np.hypot(dx, dy),
                       abs(L_upper - L_lower) + 1e-4,
                       L_upper + L_lower - 1e-4))
    phi = np.arctan2(dx, dy if going_up else -dy)
    cosA = (L_upper ** 2 + d ** 2 - L_lower ** 2) / (2 * L_upper * d)
    angA = np.arccos(np.clip(cosA, -1.0, 1.0))
    th_upper = phi + angA                                 # knee in front
    if going_up:
        knee = top + L_upper * np.array([np.sin(th_upper),  np.cos(th_upper)])
        th_lower = np.arctan2(bottom[0] - knee[0],  bottom[1] - knee[1])
    else:
        knee = top + L_upper * np.array([np.sin(th_upper), -np.cos(th_upper)])
        th_lower = np.arctan2(bottom[0] - knee[0], -(bottom[1] - knee[1]))
    return th_upper, th_lower


def reference_theta(s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, 1.0))
    x_hip, y_hip, x_sw, y_sw, th_tr, th_swf = cartesian_plan(s)
    A_st = np.array([0.0, H_FOOT])
    A_sw = np.array([x_sw, y_sw])
    H    = np.array([x_hip, y_hip])
    th_st_sh, th_st_th = _ik_two_link(A_st, H,    L_SHIN,  L_THIGH, going_up=True)
    th_sw_th, th_sw_sh = _ik_two_link(H,    A_sw, L_THIGH, L_SHIN,  going_up=False)
    return np.array([th_st_sh, th_st_th, th_tr, th_sw_th, th_sw_sh, th_swf])


def reference_dtheta(s: float, sdot: float) -> np.ndarray:
    h = 1e-3
    sp, sm = min(s + h, 1.0), max(s - h, 0.0)
    return sdot * (reference_theta(sp) - reference_theta(sm)) / max(sp - sm, 1e-9)


def reference_ddtheta(s: float, sdot: float) -> np.ndarray:
    h = 1e-3
    sp, sm = min(s + h, 1.0), max(s - h, 0.0)
    return (reference_dtheta(sp, sdot) - reference_dtheta(sm, sdot)) \
           / max(sp - sm, 1e-9)


# =============================================================
# 6. Twisting controller with boundary layer (Eqs. 2 & 10)
# =============================================================
def twisting_control(e1, e2, mu1, mu2, eps):
    u = np.empty_like(e1)
    for i in range(e1.size):
        if 0.5 * (e1[i] ** 2 + e2[i] ** 2) > eps:
            u[i] = -mu1 * np.sign(e2[i]) - mu2 * np.sign(e1[i])
        else:
            u[i] = (-mu1 * e2[i] / (abs(e2[i]) + eps)
                    -mu2 * e1[i] / (abs(e1[i]) + eps))
    return u


# =============================================================
# 7. Closed-loop simulation - FULL DYNAMICS path
# =============================================================
def simulate(n_steps: int = 8,
             dt: float = 1.0e-3,
             save_every: int = 10,
             disturb: bool = True,
             seed: int = 0,
             ref_fn=None):
    """
    Closed-loop simulation with full Lagrangian dynamics + SOSM control.

    Parameters
    ----------
    ref_fn : callable or None
        Custom reference theta_d(s).  If None, the built-in IK-based
        `reference_theta` is used.  When supplied (e.g. the Bezier reference
        produced by `trajectory_generation.optimise()`), its first and second
        time-derivatives are obtained by central differences.
    """
    rng = np.random.default_rng(seed)

    if ref_fn is None:
        ref_fn = reference_theta

    def _dref(s, sdot):
        h = 1e-3
        sp, sm = min(s + h, 1.0), max(s - h, 0.0)
        return sdot * (ref_fn(sp) - ref_fn(sm)) / max(sp - sm, 1e-9)

    def _ddref(s, sdot):
        h = 1e-3
        sp, sm = min(s + h, 1.0), max(s - h, 0.0)
        return (_dref(sp, sdot) - _dref(sm, sdot)) / max(sp - sm, 1e-9)

    # Tuning - paper values (Section V-B)
    mu1, mu2, eps_bl = 20.7, 65.0, 0.1

    sdot = 1.0 / T_STEP
    theta  = ref_fn(0.0).copy()
    dtheta = _dref(0.0, sdot).copy()
    theta  += 0.06 * rng.standard_normal(6)
    dtheta += 0.20 * rng.standard_normal(6)

    stance_world = np.array([0.0, H_FOOT])
    t_global, t_step_start, step_idx = 0.0, 0.0, 0

    history = []
    while step_idx < n_steps:
        s = (t_global - t_step_start) * sdot

        if s >= 1.0:
            kin = kin_full(stance_world, theta)
            stance_world = kin['A_sw'].copy()
            ot, od = theta.copy(), dtheta.copy()
            theta = np.array([
                -ot[4],  -ot[3],  ot[2],
                -ot[1],  -ot[0],  0.0])
            dtheta = np.array([
                -od[4],  -od[3],  od[2],
                -od[1],  -od[0],  0.0])
            t_step_start = t_global
            step_idx += 1
            s = 0.0
            if step_idx >= n_steps:
                break

        th_d   = ref_fn(s)
        dth_d  = _dref(s, sdot)
        ddth_d = _ddref(s, sdot)

        e1 = theta  - th_d
        e2 = dtheta - dth_d

        u = twisting_control(e1, e2, mu1, mu2, eps_bl)

        # ---------- FULL DYNAMICS ----------
        D = mass_matrix(theta)
        C = coriolis_vec(theta, dtheta)
        G = gravity_vec(theta)

        # Pre-feedback (Eq. 9)
        Gamma = D @ (ddth_d + u) + C + G

        # Hip-force disturbance (paper Sec V-C, Eq. 11)
        Gamma_w = np.zeros(6)
        F_w = np.zeros(2)
        if disturb and 1.08 <= t_global <= 1.15:
            F_w = np.array([50.0, 2.5])               # paper's F_xw, F_yw
            Gamma_w = hip_jacobian(theta).T @ F_w

        # Solve  D qddot = Gamma - C - G + Gamma_w
        ddtheta = np.linalg.solve(D, Gamma - C - G + Gamma_w)

        # Semi-implicit Euler integration
        dtheta += ddtheta * dt
        theta  += dtheta  * dt

        if int(round(t_global / dt)) % save_every == 0:
            history.append(dict(
                t=t_global, theta=theta.copy(), theta_d=th_d.copy(),
                stance_world=stance_world.copy(),
                step=step_idx, s=s,
                e1=e1.copy(), e2=e2.copy(),
                u=u.copy(), Gamma=Gamma.copy(),
                F_w=F_w.copy(),
            ))
        t_global += dt

    return history


# =============================================================
# 8. Animation - triangle feet + reference overlay + diagnostics
# =============================================================
def make_animation(history, save_path: str | None = None,
                   fps: int = 25, slow_motion: float = 1.0):
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], width_ratios=[1, 1])
    ax   = fig.add_subplot(gs[0, :])
    ax_e = fig.add_subplot(gs[1, 0])
    ax_t = fig.add_subplot(gs[1, 1])

    ax.set_aspect('equal')
    ax.set_xlim(-1, 3); ax.set_ylim(-0.2, 1.7)
    ax.axhline(0, color='saddlebrown', lw=2)
    ax.set_xlabel('x  [m]'); ax.set_ylabel('y  [m]')
    ax.set_title("Sagittal-plane biped - SOSM 'twisting' control with "
                 "full Lagrangian dynamics\n"
                 "Oza, Orlov, Spurgeon, Aoustin, Chevallereau - ICRA 2014")
    ax.grid(True, alpha=0.3)

    # Reference skeleton (faded)
    ref_lines = [ax.plot([], [], color='gray', lw=1.0, alpha=0.4, ls='--')[0]
                 for _ in range(5)]
    # Reference foot triangles (light fill)
    ref_st_foot = ax.fill([], [], color='gray', alpha=0.15, lw=0.5)[0]
    ref_sw_foot = ax.fill([], [], color='gray', alpha=0.15, lw=0.5)[0]

    # Actual skeleton
    seg_st_sh, = ax.plot([], [], color='C0', lw=4)
    seg_st_th, = ax.plot([], [], color='C0', lw=4)
    seg_torso, = ax.plot([], [], color='black', lw=5)
    seg_sw_th, = ax.plot([], [], color='C3', lw=4)
    seg_sw_sh, = ax.plot([], [], color='C3', lw=4)

    # Triangle feet (filled)
    foot_st = ax.fill([], [], color='C0', alpha=0.55, ec='C0', lw=2)[0]
    foot_sw = ax.fill([], [], color='C3', alpha=0.55, ec='C3', lw=2)[0]

    head_dot = ax.plot([], [], 'o', color='black', ms=14, mfc='white', mew=2)[0]

    # Disturbance arrow (drawn only during burst)
    dist_arrow = ax.annotate('', xy=(0, 0), xytext=(0, 0),
                              arrowprops=dict(arrowstyle='->',
                                              color='magenta', lw=2.5))
    dist_arrow.set_visible(False)

    info_text = ax.text(0.02, 0.97, '', transform=ax.transAxes, fontsize=9,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat',
                                  alpha=0.6))

    # Diagnostic subplots
    ts    = np.array([h['t']        for h in history])
    e2_j1 = np.array([abs(h['e2'][0]) for h in history])
    Gamma_j1 = np.array([h['Gamma'][0] for h in history])

    ax_e.set_xlabel('t  [s]')
    ax_e.set_ylabel(r"$|\dot q_1 - \dot q_1^d|$  [rad/s]")
    ax_e.set_title('Velocity tracking error (joint 1)')
    ax_e.grid(True, alpha=0.3)
    bl = np.sqrt(2.0 * 0.1)
    ax_e.axhline(bl, color='red', ls='--',
                  label=fr'$\sqrt{{2\varepsilon}} = {bl:.2f}$')
    ax_e.legend(loc='upper right', fontsize=8)
    ax_e.set_xlim(0, max(ts[-1], 1.0))
    ax_e.set_ylim(0, max(e2_j1.max() * 1.1, 1.0))
    err_line, = ax_e.plot([], [], color='C0', lw=1.5)

    ax_t.set_xlabel('t  [s]')
    ax_t.set_ylabel(r'$\Gamma_1$ [N$\cdot$m]')
    ax_t.set_title('Pre-feedback torque (joint 1)')
    ax_t.grid(True, alpha=0.3)
    ax_t.set_xlim(0, max(ts[-1], 1.0))
    G_lim = max(abs(Gamma_j1).max() * 1.1, 50.0)
    ax_t.set_ylim(-G_lim, G_lim)
    trq_line, = ax_t.plot([], [], color='C2', lw=1.0)

    artists = (ref_lines + [ref_st_foot, ref_sw_foot,
               seg_st_sh, seg_st_th, seg_torso, seg_sw_th, seg_sw_sh,
               foot_st, foot_sw, head_dot, info_text,
               err_line, trq_line, dist_arrow])

    def init():
        return artists

    def _set_triangle(patch, A, P1, P2):
        patch.set_xy(np.array([[A[0], A[1]],
                                [P1[0], P1[1]],
                                [P2[0], P2[1]],
                                [A[0], A[1]]]))

    def update(frame):
        h   = history[frame]
        kin = kin_full(h['stance_world'], h['theta'])
        kr  = kin_full(h['stance_world'], h['theta_d'])

        seg_st_sh.set_data([kin['A'][0],    kin['K_st'][0]],
                           [kin['A'][1],    kin['K_st'][1]])
        seg_st_th.set_data([kin['K_st'][0], kin['H'][0]],
                           [kin['K_st'][1], kin['H'][1]])
        seg_torso.set_data([kin['H'][0],    kin['head'][0]],
                           [kin['H'][1],    kin['head'][1]])
        seg_sw_th.set_data([kin['H'][0],    kin['K_sw'][0]],
                           [kin['H'][1],    kin['K_sw'][1]])
        seg_sw_sh.set_data([kin['K_sw'][0], kin['A_sw'][0]],
                           [kin['K_sw'][1], kin['A_sw'][1]])
        head_dot.set_data([kin['head'][0]], [kin['head'][1] + 0.07])

        # Triangle feet: ankle = apex, heel + toe = base
        _set_triangle(foot_st, kin['A'],    kin['St_heel'], kin['St_toe'])
        _set_triangle(foot_sw, kin['A_sw'], kin['Heel_sw'], kin['Toe_sw'])

        # Reference skeleton
        rs = [(kr['A'],    kr['K_st']),
              (kr['K_st'], kr['H']),
              (kr['H'],    kr['head']),
              (kr['H'],    kr['K_sw']),
              (kr['K_sw'], kr['A_sw'])]
        for ln, (p1, p2) in zip(ref_lines, rs):
            ln.set_data([p1[0], p2[0]], [p1[1], p2[1]])
        _set_triangle(ref_st_foot, kr['A'],    kr['St_heel'], kr['St_toe'])
        _set_triangle(ref_sw_foot, kr['A_sw'], kr['Heel_sw'], kr['Toe_sw'])

        # Disturbance arrow (50 N horizontal scaled to 0.4 m for visibility)
        Fw = h['F_w']
        if np.linalg.norm(Fw) > 1e-3:
            scale = 0.4 / 50.0
            x0, y0 = float(kin['H'][0]), float(kin['H'][1])
            dx, dy = float(Fw[0]) * scale, float(Fw[1]) * scale
            dist_arrow.set_position((x0, y0))
            dist_arrow.xy = (x0 + dx, y0 + dy)
            dist_arrow.set_visible(True)
        else:
            dist_arrow.set_visible(False)

        # Camera follow
        ax.set_xlim(kin['H'][0] - 1.5, kin['H'][0] + 1.5)

        info_text.set_text(
            f"t = {h['t']:.2f} s   step {h['step']+1}   "
            f"phase s = {h['s']:.2f}\n"
            r"$\mu_1=20.7,\ \mu_2=65,\ \varepsilon=0.1,\ "
            r"N=19.2,\ T_s=0.5\,\mathrm{s}$")

        err_line.set_data(ts[:frame + 1], e2_j1[:frame + 1])
        trq_line.set_data(ts[:frame + 1], Gamma_j1[:frame + 1])
        return artists

    interval = int(1000.0 / fps * slow_motion)
    ani = animation.FuncAnimation(fig, update, frames=len(history),
                                  init_func=init, blit=False,
                                  interval=interval, repeat=True)
    fig.tight_layout()
    if save_path:
        if save_path.lower().endswith('.gif'):
            ani.save(save_path, writer='pillow', fps=fps, dpi=80)
        else:
            ani.save(save_path, writer='ffmpeg', fps=fps, dpi=100)
        print(f'Saved animation to {save_path}')
    return fig, ani


# =============================================================
# 9. Stick diagram (cf. paper Fig. 8) - bonus
# =============================================================
def stick_diagram(history, n_snapshots: int = 10, save_path=None):
    fig, axx = plt.subplots(figsize=(9, 5))
    axx.set_aspect('equal')
    axx.axhline(0, color='saddlebrown', lw=2)
    axx.set_xlabel('x  [m]'); axx.set_ylabel('y  [m]')
    axx.set_title('Stick diagram of one walking step (cf. paper Fig. 8)')
    axx.grid(True, alpha=0.3)

    step1 = [h for h in history if h['step'] == 1]
    if not step1:
        step1 = history
    idx = np.linspace(0, len(step1) - 1, n_snapshots).astype(int)
    cmap = plt.get_cmap('viridis')
    for j, i in enumerate(idx):
        h = step1[i]
        kin = kin_full(h['stance_world'], h['theta'])
        c = cmap(j / max(n_snapshots - 1, 1))
        axx.plot([kin['A'][0],    kin['K_st'][0]], [kin['A'][1],    kin['K_st'][1]],    color=c, lw=1.6)
        axx.plot([kin['K_st'][0], kin['H'][0]],    [kin['K_st'][1], kin['H'][1]],       color=c, lw=1.6)
        axx.plot([kin['H'][0],    kin['head'][0]], [kin['H'][1],    kin['head'][1]],    color=c, lw=2.0)
        axx.plot([kin['H'][0],    kin['K_sw'][0]], [kin['H'][1],    kin['K_sw'][1]],    color=c, lw=1.4, ls=':')
        axx.plot([kin['K_sw'][0], kin['A_sw'][0]], [kin['K_sw'][1], kin['A_sw'][1]],    color=c, lw=1.4, ls=':')
        axx.plot(kin['head'][0], kin['head'][1] + 0.07, 'o', mec=c, mfc='white', ms=6)
        for A, P1, P2 in [(kin['A'],    kin['St_heel'], kin['St_toe']),
                          (kin['A_sw'], kin['Heel_sw'], kin['Toe_sw'])]:
            axx.fill([A[0], P1[0], P2[0]], [A[1], P1[1], P2[1]],
                      color=c, alpha=0.18)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        print(f'Saved stick diagram to {save_path}')
    return fig


# =============================================================
# 10. Entry point
# =============================================================
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--no-disturb', action='store_true')
    p.add_argument('--save',  type=str, default=None,
                   help='save animation as .gif or .mp4')
    p.add_argument('--stick', type=str, default=None,
                   help='save stick diagram as image')
    p.add_argument('--slow',  type=float, default=1.0)
    p.add_argument('--haq',   type=str, default=None,
                   help='path to .npz file of Haq-style optimised '
                        'Bezier coefficients (from trajectory_generation.py)')
    args = p.parse_args()

    ref_fn = None
    if args.haq:
        import trajectory_generation as tg
        coeffs = tg.load_coeffs(args.haq)
        ref_fn = tg.make_reference_fn(coeffs)
        print(f'Loaded Haq-style optimised reference from {args.haq}')

    print('Simulating with full dynamics ...')
    history = simulate(n_steps=args.steps, disturb=not args.no_disturb,
                       ref_fn=ref_fn)
    print(f'  {len(history)} frames over '
          f'{history[-1]["t"]:.2f} s of simulated time')

    if args.stick:
        stick_diagram(history, save_path=args.stick)

    print('Animating ...')
    fig, ani = make_animation(history, save_path=args.save,
                              slow_motion=args.slow)
    plt.show()
