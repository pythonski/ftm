import math
import numpy as np
import matplotlib.pyplot as plt

import horizons as hz

# -----------------------------
# Defaults for runtime model
# -----------------------------
theta_default = 0.487388  
k_default     = 3.490591

# Architecture and context parameters
a_ff_default   = 2.0
a_att_default  = 0.5
L0_default     = 2048
L_default      = 8192
f_act_default  = 1.0     # MoE activation fraction of params per token

# Serving targets
r_tps_default  = 1.0    # tokens per second per served unit
u_fanout_default = 1.0  # concurrent served units
m_cot_default  = 1.0     # CoT expansion multiplier

# Map E_required to tau; by default set tau = tau_per_E * E_required
# You can think of tau_per_E as a conversion between an effective compute threshold
# and the corresponding total training FLOP. Set to 1.0 to keep scaling simple.
tau_per_E_default = 1.0

# Output scaling for readability, e.g. to plot in PFLOP/s set 1e-15
out_unit_scale = 1.0     # 1.0 means FLOP/s, 1e-12 for TFLOP/s, 1e-15 for PFLOP/s
out_unit_label = "FLOP/s per served unit"

# -----------------------------
# Beta inverse utilities on u in [0,1]
# -----------------------------
def beta_ppf(p, a, b, tol=1e-10, maxit=200):
    """
    Inverse of regularized incomplete Beta CDF using bisection.
    Returns u in [0,1] such that I_u(a,b) = p.
    """
    p = min(max(p, 0.0), 1.0)
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(maxit):
        mid = 0.5 * (lo + hi)
        val = hz.betainc_reg(mid, a, b)
        if abs(val - p) < tol:
            return mid
        if val < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def H_quantile_from_percentile(p,
                               H_today=hz.H_today_default,
                               H_100=hz.H_100_default,
                               H_mode=hz.H_mode_default,
                               kappa=hz.kappa_default):
    """
    Percentile p in [0,1] to horizon H_p using the same Beta distribution
    on y = log2 H as in horizons.py.
    """
    a, b, Z, y_today = hz.beta_params_from_mode(H_today, H_100, H_mode, kappa)
    u = beta_ppf(p, a, b)
    y = y_today + Z * u
    return 2.0 ** y

# -----------------------------
# Invert H(E) to E(H) in compute space
# -----------------------------
def E_required_for_H(H_target,
                     E_p=hz.E_p_default,
                     H_today=hz.H_today_default,
                     T0_E=None, gamma_E=None,
                     T0_months=hz.T0_months_default,
                     gamma_time=hz.gamma_time_default,
                     r0=hz.r0_default, r1=hz.r1_default,
                     unreachable_policy="clip_99pct"):
    """
    Given a target horizon H_target, return the effective compute E required
    under the compute-space schedule. If the asymptote is below H_target, handle
    according to unreachable_policy:
      - raise: raise ValueError
      - clip_99pct: return the E that gets 99 percent of N_inf
    """
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = hz.calibrate_compute_space(
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1
        )
    if H_target <= 0.0:
        raise ValueError("H_target must be positive.")
    N_target = math.log2(H_target / H_today)

    if abs(gamma_E) < 1e-15:
        deta = N_target * T0_E
    else:
        N_inf = 1.0 / (gamma_E * T0_E)
        R = 1.0 - N_target * gamma_E * T0_E
        if R <= 0.0:
            if unreachable_policy == "raise":
                raise ValueError("H_target exceeds compute-space asymptote.")
            # clip to 99 percent of asymptotic doublings
            N_clip = 0.99 * N_inf
            R = 1.0 - N_clip * gamma_E * T0_E
        deta = -math.log(R) / gamma_E

    eta_p = math.log10(E_p)
    eta = eta_p + deta
    return 10.0 ** eta

def E_required_for_percentile(p, **kwargs):
    """
    Convenience: percentile p to E_required by going p -> H_p -> E_required(H_p).
    kwargs are passed to H_quantile_from_percentile and E_required_for_H
    if their parameter names match.
    """
    # Split kwargs roughly by target function names
    H_kwargs = {k: v for k, v in kwargs.items()
                if k in ["H_today", "H_100", "H_mode", "kappa"]}
    E_kwargs = {k: v for k, v in kwargs.items()
                if k in ["E_p", "H_today", "T0_E", "gamma_E",
                         "T0_months", "gamma_time", "r0", "r1",
                         "unreachable_policy"]}
    H_p = H_quantile_from_percentile(p, **H_kwargs)
    return E_required_for_H(H_p, **E_kwargs)

# R&D variants using RD-specific tail parameters

def H_quantile_from_percentile_RD(p,
                                  H_today=hz.H_today_default,
                                  H_100=hz.H_100_default,
                                  H_mode=hz.H_mode_RD_default,
                                  kappa=hz.kappa_RD_default):
    a, b, Z, y_today = hz.beta_params_from_mode(H_today, H_100, H_mode, kappa)
    u = beta_ppf(p, a, b)
    y = y_today + Z * u
    return 2.0 ** y

def E_required_for_percentile_RD(p, **kwargs):
    H_kwargs = {k: v for k, v in kwargs.items()
                if k in ["H_today", "H_100", "H_mode", "kappa"]}
    # override with RD defaults if not provided
    H_kwargs.setdefault("H_mode", hz.H_mode_RD_default)
    H_kwargs.setdefault("kappa", hz.kappa_RD_default)
    E_kwargs = {k: v for k, v in kwargs.items()
                if k in ["E_p", "H_today", "T0_E", "gamma_E",
                         "T0_months", "gamma_time", "r0", "r1",
                         "unreachable_policy"]}
    H_p = H_quantile_from_percentile_RD(p, **H_kwargs)
    return E_required_for_H(H_p, **E_kwargs)

# -----------------------------
# Training threshold tau(p) and runtime iota(p)
# -----------------------------
def tau_from_E_required(E_required, tau_per_E=tau_per_E_default):
    """
    Simple mapping from E threshold to training FLOP, tau = tau_per_E * E_required.
    You can calibrate tau_per_E to match a known percentile and tau.
    """
    return tau_per_E * E_required

def phi_star_per_token(tau,
                       a_ff=a_ff_default,
                       a_att=a_att_default,
                       L=L_default,
                       L0=L0_default,
                       theta=theta_default,
                       k=k_default,
                       f_act=f_act_default):
    """
    Per-token FLOP at compute-optimal size for total training FLOP tau.
    phi_*(tau,L) = (a_ff + a_att * L/L0) * f_act * (1 / (6 k)) * tau^(1 - theta)
    """
    coeff = (a_ff + a_att * (L / float(L0))) * f_act
    return coeff * (1.0 / (6.0 * k)) * (tau ** (1.0 - theta))

def iota_runtime_fps(tau,
                     r_tps=r_tps_default,
                     u_fanout=u_fanout_default,
                     m_cot=m_cot_default,
                     **phi_kwargs):
    """
    Runtime compute in FLOP/s per served unit-aggregate:
    iota = u * r * m * phi_*(tau, L).
    """
    phi = phi_star_per_token(tau, **phi_kwargs)
    return u_fanout * r_tps * m_cot * phi

def iota_of_percentile(p,
                       tau_per_E=tau_per_E_default,
                       # pass-throughs to E_required_for_percentile and phi/iota pieces
                       H_today=hz.H_today_default,
                       H_100=hz.H_100_default,
                       H_mode=hz.H_mode_default,
                       kappa=hz.kappa_default,
                       E_p=hz.E_p_default,
                       T0_E=None, gamma_E=None,
                       T0_months=hz.T0_months_default,
                       gamma_time=hz.gamma_time_default,
                       r0=hz.r0_default, r1=hz.r1_default,
                       unreachable_policy="clip_99pct",
                       a_ff=a_ff_default, a_att=a_att_default,
                       L=L_default, L0=L0_default,
                       theta=theta_default, k=k_default, f_act=f_act_default,
                       r_tps=r_tps_default, u_fanout=u_fanout_default, m_cot=m_cot_default):
    """
    Full pipeline: p -> E_required -> tau -> iota runtime FLOP/s.
    """
    E_req = E_required_for_percentile(
        p,
        H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
        E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
        T0_months=T0_months, gamma_time=gamma_time,
        r0=r0, r1=r1, unreachable_policy=unreachable_policy
    )
    tau = tau_from_E_required(E_req, tau_per_E=tau_per_E)
    return iota_runtime_fps(
        tau,
        r_tps=r_tps, u_fanout=u_fanout, m_cot=m_cot,
        a_ff=a_ff, a_att=a_att, L=L, L0=L0, theta=theta, k=k, f_act=f_act
    )

# Training requirement for a percentile (goods/services tails)
def tau_of_percentile(p,
                      tau_per_E=tau_per_E_default,
                      H_today=hz.H_today_default,
                      H_100=hz.H_100_default,
                      H_mode=hz.H_mode_default,
                      kappa=hz.kappa_default,
                      E_p=hz.E_p_default,
                      T0_E=None, gamma_E=None,
                      T0_months=hz.T0_months_default,
                      gamma_time=hz.gamma_time_default,
                      r0=hz.r0_default, r1=hz.r1_default,
                      unreachable_policy="clip_99pct"):
    E_req = E_required_for_percentile(
        p,
        H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
        E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
        T0_months=T0_months, gamma_time=gamma_time,
        r0=r0, r1=r1, unreachable_policy=unreachable_policy
    )
    return tau_from_E_required(E_req, tau_per_E=tau_per_E)

# R&D runtime pipeline using RD tails

def iota_of_percentile_RD(p,
                          tau_per_E=tau_per_E_default,
                          H_today=hz.H_today_default,
                          H_100=hz.H_100_default,
                          H_mode=hz.H_mode_RD_default,
                          kappa=hz.kappa_RD_default,
                          E_p=hz.E_p_default,
                          T0_E=None, gamma_E=None,
                          T0_months=hz.T0_months_default,
                          gamma_time=hz.gamma_time_default,
                          r0=hz.r0_default, r1=hz.r1_default,
                          unreachable_policy="clip_99pct",
                          a_ff=a_ff_default, a_att=a_att_default,
                          L=L_default, L0=L0_default,
                          theta=theta_default, k=k_default, f_act=f_act_default,
                          r_tps=r_tps_default, u_fanout=u_fanout_default, m_cot=m_cot_default):
    E_req = E_required_for_percentile_RD(
        p,
        H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
        E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
        T0_months=T0_months, gamma_time=gamma_time,
        r0=r0, r1=r1, unreachable_policy=unreachable_policy
    )
    tau = tau_from_E_required(E_req, tau_per_E=tau_per_E)
    return iota_runtime_fps(
        tau,
        r_tps=r_tps, u_fanout=u_fanout, m_cot=m_cot,
        a_ff=a_ff, a_att=a_att, L=L, L0=L0, theta=theta, k=k, f_act=f_act
    )

# R&D training requirement for a percentile
def tau_of_percentile_RD(p,
                         tau_per_E=tau_per_E_default,
                         H_today=hz.H_today_default,
                         H_100=hz.H_100_default,
                         H_mode=hz.H_mode_RD_default,
                         kappa=hz.kappa_RD_default,
                         E_p=hz.E_p_default,
                         T0_E=None, gamma_E=None,
                         T0_months=hz.T0_months_default,
                         gamma_time=hz.gamma_time_default,
                         r0=hz.r0_default, r1=hz.r1_default,
                         unreachable_policy="clip_99pct"):
    E_req = E_required_for_percentile_RD(
        p,
        H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
        E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
        T0_months=T0_months, gamma_time=gamma_time,
        r0=r0, r1=r1, unreachable_policy=unreachable_policy
    )
    return tau_from_E_required(E_req, tau_per_E=tau_per_E)

# -----------------------------
# Frontier runtime vs compute curve, mirroring A(E)
# -----------------------------
def frontier_runtime_vs_E(E_grid,
                          # horizons defaults
                          E_p=hz.E_p_default,
                          H_today=hz.H_today_default,
                          H_100=hz.H_100_default,
                          H_mode=hz.H_mode_default,
                          kappa=hz.kappa_default,
                          T0_E=None, gamma_E=None,
                          T0_months=hz.T0_months_default,
                          gamma_time=hz.gamma_time_default,
                          r0=hz.r0_default, r1=hz.r1_default,
                          # runtime calibration
                          tau_per_E=tau_per_E_default,
                          a_ff=a_ff_default, a_att=a_att_default,
                          L=L_default, L0=L0_default,
                          theta=theta_default, k=k_default, f_act=f_act_default,
                          r_tps=r_tps_default, u_fanout=u_fanout_default, m_cot=m_cot_default):
    """
    For each E, take the frontier percentile p* = A_of_E_CS(E), then compute
    the runtime FLOP/s needed for that percentile.
    Returns array of iota values aligned with E_grid.
    """
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = hz.calibrate_compute_space(
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1
        )
    out = []
    for E in E_grid:
        p_star = hz.A_of_E_CS(
            E, E_p=E_p,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1,
            T0_E=T0_E, gamma_E=gamma_E
        )
        iota = iota_of_percentile(
            p_star,
            tau_per_E=tau_per_E,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1,
            a_ff=a_ff, a_att=a_att, L=L, L0=L0, theta=theta, k=k, f_act=f_act,
            r_tps=r_tps, u_fanout=u_fanout, m_cot=m_cot
        )
        out.append(iota)
    return np.asarray(out), T0_E, gamma_E

# Frontier training vs compute curve (goods/services tails)
def frontier_training_vs_E(E_grid,
                           E_p=hz.E_p_default,
                           H_today=hz.H_today_default,
                           H_100=hz.H_100_default,
                           H_mode=hz.H_mode_default,
                           kappa=hz.kappa_default,
                           T0_E=None, gamma_E=None,
                           T0_months=hz.T0_months_default,
                           gamma_time=hz.gamma_time_default,
                           r0=hz.r0_default, r1=hz.r1_default,
                           tau_per_E=tau_per_E_default):
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = hz.calibrate_compute_space(
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1
        )
    out = []
    for E in E_grid:
        p_star = hz.A_of_E_CS(
            E, E_p=E_p,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1,
            T0_E=T0_E, gamma_E=gamma_E
        )
        tau_req = tau_of_percentile(
            p_star,
            tau_per_E=tau_per_E,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1
        )
        out.append(tau_req)
    return np.asarray(out), T0_E, gamma_E

# RD frontier curve mirroring RD tails

def frontier_runtime_vs_E_RD(E_grid,
                             E_p=hz.E_p_default,
                             H_today=hz.H_today_default,
                             H_100=hz.H_100_default,
                             H_mode=hz.H_mode_RD_default,
                             kappa=hz.kappa_RD_default,
                             T0_E=None, gamma_E=None,
                             T0_months=hz.T0_months_default,
                             gamma_time=hz.gamma_time_default,
                             r0=hz.r0_default, r1=hz.r1_default,
                             tau_per_E=tau_per_E_default,
                             a_ff=a_ff_default, a_att=a_att_default,
                             L=L_default, L0=L0_default,
                             theta=theta_default, k=k_default, f_act=f_act_default,
                             r_tps=r_tps_default, u_fanout=u_fanout_default, m_cot=m_cot_default):
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = hz.calibrate_compute_space(
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1
        )
    out = []
    for E in E_grid:
        p_star = hz.A_of_E_CS_RD(
            E, E_p=E_p,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1,
            T0_E=T0_E, gamma_E=gamma_E
        )
        iota = iota_of_percentile_RD(
            p_star,
            tau_per_E=tau_per_E,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1,
            a_ff=a_ff, a_att=a_att, L=L, L0=L0, theta=theta, k=k, f_act=f_act,
            r_tps=r_tps, u_fanout=u_fanout, m_cot=m_cot
        )
        out.append(iota)
    return np.asarray(out), T0_E, gamma_E

# RD frontier training curve using RD tails
def frontier_training_vs_E_RD(E_grid,
                              E_p=hz.E_p_default,
                              H_today=hz.H_today_default,
                              H_100=hz.H_100_default,
                              H_mode=hz.H_mode_RD_default,
                              kappa=hz.kappa_RD_default,
                              T0_E=None, gamma_E=None,
                              T0_months=hz.T0_months_default,
                              gamma_time=hz.gamma_time_default,
                              r0=hz.r0_default, r1=hz.r1_default,
                              tau_per_E=tau_per_E_default):
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = hz.calibrate_compute_space(
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1
        )
    out = []
    for E in E_grid:
        p_star = hz.A_of_E_CS_RD(
            E, E_p=E_p,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1,
            T0_E=T0_E, gamma_E=gamma_E
        )
        tau_req = tau_of_percentile_RD(
            p_star,
            tau_per_E=tau_per_E,
            H_today=H_today, H_100=H_100, H_mode=H_mode, kappa=kappa,
            E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
            T0_months=T0_months, gamma_time=gamma_time, r0=r0, r1=r1
        )
        out.append(tau_req)
    return np.asarray(out), T0_E, gamma_E

# -----------------------------
# Demo plot: frontier runtime vs OOM relative to present
# -----------------------------
if __name__ == "__main__":
    # Calibrate compute-space schedule
    T0_E, gamma_E = hz.calibrate_compute_space(
        T0_months=hz.T0_months_default,
        gamma_time=hz.gamma_time_default,
        r0=hz.r0_default,
        r1=hz.r1_default
    )
    E_p = hz.E_p_default
    eta_p = math.log10(E_p)

    # Pick range similar to horizons.py, try to reach H_100 if possible
    H_today = hz.H_today_default
    H_100   = hz.H_100_default
    N_target = math.log2(H_100 / H_today)

    if abs(gamma_E) < 1e-15:
        deta_H100 = N_target * T0_E
        reachable_H100 = True
    else:
        N_inf = 1.0 / (gamma_E * T0_E)
        R = 1.0 - N_target * gamma_E * T0_E
        if R > 0.0:
            deta_H100 = -math.log(R) / gamma_E
            reachable_H100 = True
        else:
            reachable_H100 = False
            N_plot = 0.99 * N_inf
            deta_H100 = -math.log(1.0 - N_plot * gamma_E * T0_E) / gamma_E

    margin = 0.5
    deta_min = -2.0
    deta_max = deta_H100 + margin

    deta = np.linspace(deta_min, deta_max, 501)
    eta = eta_p + deta
    E_grid = 10.0 ** eta

    # Compute frontier runtime curve
    iota_vals, T0_E_used, gamma_E_used = frontier_runtime_vs_E(
        E_grid,
        E_p=E_p,
        T0_E=T0_E, gamma_E=gamma_E,
        # runtime calibration defaults from prompt
        a_ff=a_ff_default, a_att=a_att_default,
        L=L_default, L0=L0_default,
        theta=theta_default, k=k_default, f_act=f_act_default,
        r_tps=r_tps_default, u_fanout=u_fanout_default, m_cot=m_cot_default,
        tau_per_E=tau_per_E_default
    )

    # Scale for readability if desired
    y_vals = iota_vals * out_unit_scale
    # New plot: percentile (y) vs required runtime compute (x, 2025 FLOP/s)
    p_grid = np.linspace(0.0, 1.0, 401)
    iota_p = [
        iota_of_percentile(
            p,
            tau_per_E=tau_per_E_default,
            H_today=H_today, H_100=H_100, H_mode=hz.H_mode_default, kappa=hz.kappa_default,
            E_p=E_p, T0_E=T0_E, gamma_E=gamma_E,
            T0_months=hz.T0_months_default, gamma_time=hz.gamma_time_default,
            r0=hz.r0_default, r1=hz.r1_default,
            a_ff=a_ff_default, a_att=a_att_default, L=L_default, L0=L0_default,
            theta=theta_default, k=k_default, f_act=f_act_default,
            r_tps=r_tps_default, u_fanout=u_fanout_default, m_cot=m_cot_default
        )
        for p in p_grid
    ]
    x_vals = np.asarray(iota_p) * out_unit_scale
    y_pct  = 100.0 * p_grid

    plt.figure(figsize=(6.6, 4.2))
    plt.plot(x_vals, y_pct, lw=2)
    plt.xscale("log")
    plt.ylim(0, 100)
    plt.xlabel("Required runtime (2025 FLOP/s per served unit)")
    plt.ylabel("Task percentile automated")
    plt.title("Percentile vs required runtime compute  using horizons.py schedule")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    
    plt.show()

    # Example: print per-token cost coefficient and a sample runtime at p = 0.5
    tau_sample = tau_from_E_required(1.0e26, tau_per_E=tau_per_E_default)
    phi_sample = phi_star_per_token(tau_sample)
    iota_sample = iota_runtime_fps(tau_sample)
    print(f"Example phi_*(tau=1e26) = {phi_sample:.3e} FLOP per token")
    print(f"Example iota(tau=1e26)  = {iota_sample:.3e} FLOP/s per served unit")
