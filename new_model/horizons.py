"""
Compute-space horizon schedule anchored to calendar-time data.
No r_E(t) is used. Calibration uses r0 = 1.08 OOM per year at present
and an optional local slope r1 = dr_E/dt at present.

Outputs:
  - H_of_E_CS(E, ...)  -> horizon in minutes
  - A_of_E_CS(E, ...)  -> automated share in [0,1]
Includes: a small demo that plots A(E) in percent vs OOM relative to present.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Defaults and anchors
# -----------------------------
# Economy-wide 50 percent horizon at present, in minutes
H_today_default = 70.5
# Maximal horizon cap H_100, default 100 years in minutes
H_100_default   = 52_560_000
# Mode of the task-horizon distribution, default 7 days in minutes
H_mode_default  = 10_0800
# Tail sharpness for Beta, must be > 2
kappa_default   = 6.0
# R&D task distribution defaults (override as needed)
H_mode_RD_default  = H_mode_default
kappa_RD_default   = kappa_default
# Automated share today
A_today_default = 0.045
# Present baseline compute (2025 FLOP)
E_p_default     = 3.5e26
# Calendar schedule at present: T0 in months and gamma in 1 per year
T0_months_default = 4.72
gamma_time_default = 5e-2
# Present OOM growth and its local slope
r0_default = 1.08     # OOM per year at present
r1_default = 0.0      # OOM per year^2 at present

# -----------------------------
# Helper utilities
# -----------------------------
def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x

def log2(x):
    return math.log(x, 2.0)

# Regularized incomplete Beta I_x(a,b) via continued fraction
def _betacf(a, b, x, itmax=200, eps=3e-14):
    am = 1.0
    bm = 1.0
    az = 1.0
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    bz = 1.0 - qab * x / qap
    if abs(bz) < 1e-300:
        bz = 1e-300
    for m in range(1, itmax + 1):
        em = float(m)
        tem = em + em
        d = em * (b - em) * x / ((qam + tem) * (a + tem))
        ap = az + d * am
        bp = bz + d * bm
        d = - (a + em) * (qab + em) * x / ((a + tem) * (qap + tem))
        app = ap + d * az
        bpp = bp + d * bz
        am, bm = ap / bpp, bp / bpp
        az, bz = app / bpp, 1.0
        if abs(app - ap) < eps * abs(app):
            return az
    return az

def betainc_reg(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        cf = _betacf(a, b, x)
        front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - ln_beta) / a
        return front * cf
    else:
        cf = _betacf(b, a, 1.0 - x)
        front = math.exp(b * math.log(1.0 - x) + a * math.log(x) - ln_beta) / b
        return 1.0 - front * cf

# -----------------------------
# Compute-space calibration
# -----------------------------
def calibrate_compute_space(T0_months=T0_months_default,
                            gamma_time=gamma_time_default,
                            r0=r0_default,
                            r1=r1_default):
    """
    Map the calendar schedule to compute space at the present.
    T0_months: calendar horizon doubling time today, in months
    gamma_time: calendar curvature, 1 per year
    r0: present OOM per year
    r1: present slope of r_E, OOM per year^2
    Returns: T0_E (OOM per horizon doubling), gamma_E (per OOM)
    """
    T0_years = T0_months / 12.0
    T0_E = T0_years * r0
    gamma_E = (gamma_time / r0) + (r1 / (r0**2))
    return T0_E, gamma_E

# -----------------------------
# Horizon map in compute space
# -----------------------------
def N_of_eta_CS(eta, eta_p, T0_E, gamma_E):
    """
    Number of horizon doublings as a function of eta - eta_p,
    where eta = log10 E. Units:
      T0_E in OOM per doubling, gamma_E in 1 per OOM.
    """
    d = eta - eta_p
    if abs(gamma_E) < 1e-15:
        return d / T0_E
    return (1.0 - math.exp(-gamma_E * d)) / (gamma_E * T0_E)

def H_of_E_CS(E, E_p,
              H_today=H_today_default,
              T0_E=None, gamma_E=None,
              T0_months=T0_months_default,
              gamma_time=gamma_time_default,
              r0=r0_default, r1=r1_default):
    """
    Compute-space horizon H(E) in minutes.
    If T0_E and gamma_E are not supplied, they are calibrated from
    calendar inputs and r0, r1 at the present.
    """
    if E <= 0.0 or E_p <= 0.0:
        raise ValueError("E and E_p must be positive.")
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = calibrate_compute_space(T0_months, gamma_time, r0, r1)
    eta, eta_p = math.log10(E), math.log10(E_p)
    N = N_of_eta_CS(eta, eta_p, T0_E, gamma_E)
    return H_today * (2.0 ** N)

# Optional: implied H_max if subexponential in compute space
def H_max_compute_space(H_today, T0_E, gamma_E):
    if gamma_E <= 0.0:
        return math.inf
    N_inf = 1.0 / (gamma_E * T0_E)
    return H_today * (2.0 ** N_inf)

# -----------------------------
# Automation map A(H) via Beta CDF on log2 H
# -----------------------------
def beta_params_from_mode(H_today, H_100, H_mode, kappa):
    y_today = log2(H_today)
    y_100   = log2(H_100)
    y_mode  = log2(H_mode)
    Z = y_100 - y_today
    if Z <= 0.0:
        raise ValueError("H_100 must be greater than H_today.")
    u_mode = clip((y_mode - y_today) / Z, 1e-9, 1.0 - 1e-9)
    a = 1.0 + u_mode * (kappa - 2.0)
    b = 1.0 + (1.0 - u_mode) * (kappa - 2.0)
    return a, b, Z, y_today

def A_of_H(H,
           H_today=H_today_default,
           H_100=H_100_default,
           H_mode=H_mode_default,
           kappa=kappa_default,
           A_today=A_today_default):
    a, b, Z, y_today = beta_params_from_mode(H_today, H_100, H_mode, kappa)
    y = log2(H)
    u = clip((y - y_today) / Z, 0.0, 1.0)
    I = betainc_reg(u, a, b)
    return A_today + (1.0 - A_today) * I

# -----------------------------
# Main entry: A(E) in compute space
# -----------------------------
def A_of_E_CS(E, E_p=E_p_default,
              H_today=H_today_default,
              H_100=H_100_default,
              H_mode=H_mode_default,
              kappa=kappa_default,
              A_today=A_today_default,
              T0_months=T0_months_default,
              gamma_time=gamma_time_default,
              r0=r0_default, r1=r1_default,
              T0_E=None, gamma_E=None):
    """
    Automated share as a function of effective compute E (2025 FLOP).
    You can pass T0_E and gamma_E directly, or let the function calibrate them
    from calendar inputs and r0, r1.
    """
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = calibrate_compute_space(T0_months, gamma_time, r0, r1)
    H = H_of_E_CS(E, E_p, H_today, T0_E, gamma_E)
    return A_of_H(H, H_today, H_100, H_mode, kappa, A_today)

# R&D variant: uses RD-specific H_mode/kappa tail parameters
def A_of_E_CS_RD(E, E_p=E_p_default,
                 H_today=H_today_default,
                 H_100=H_100_default,
                 H_mode=H_mode_RD_default,
                 kappa=kappa_RD_default,
                 A_today=A_today_default,
                 T0_months=T0_months_default,
                 gamma_time=gamma_time_default,
                 r0=r0_default, r1=r1_default,
                 T0_E=None, gamma_E=None):
    """
    R&D automated share as a function of effective compute E (2025 FLOP).
    Mirrors A_of_E_CS but defaults to RD-specific tail parameters (H_mode, kappa).
    """
    if T0_E is None or gamma_E is None:
        T0_E, gamma_E = calibrate_compute_space(T0_months, gamma_time, r0, r1)
    H = H_of_E_CS(E, E_p, H_today, T0_E, gamma_E)
    return A_of_H(H, H_today, H_100, H_mode, kappa, A_today)

# -----------------------------
# Demo: plot A(E) percent vs OOM relative to present
# -----------------------------
if __name__ == "__main__":
    # Calibrate compute-space schedule with r0 = 1.08 OOM per year and r1 = 0 by default
    T0_E, gamma_E = calibrate_compute_space(
        T0_months=T0_months_default,
        gamma_time=gamma_time_default,
        r0=r0_default,
        r1=r1_default
    )
    E_p = E_p_default
    eta_p = math.log10(E_p)

    # Determine E range to include ~100% automation (H -> H_100)
    H_today = H_today_default
    H_100 = H_100_default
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
            # Choose 99% of the asymptotic N to capture the visible curve
            N_plot = 0.99 * N_inf
            deta_H100 = -math.log(1.0 - N_plot * gamma_E * T0_E) / gamma_E

    margin = 0.5  # extra OOMs to show beyond the target
    deta_min = -2.0
    deta_max = deta_H100 + margin

    # OOM grid relative to present
    deta = np.linspace(deta_min, deta_max, 501)
    eta = eta_p + deta
    E_grid = 10.0 ** eta

    A_pct = [100.0 * A_of_E_CS(E,
                               E_p=E_p,
                               T0_E=T0_E,
                               gamma_E=gamma_E)
             for E in E_grid]

    plt.figure(figsize=(6.6, 4.2))
    plt.plot(deta, A_pct, lw=2)
    plt.axvline(0.0, ls="--", alpha=0.5)
    if reachable_H100:
        plt.axvline(deta_H100, ls=":", color="red", alpha=0.7)
        plt.text(deta_H100, 5, "H_100", rotation=90, va="bottom", ha="right", color="red")
    plt.xlabel("E OOM relative to present  log10(E) - log10(E_p)")
    plt.ylabel("Automated share percent")
    plt.title("A(E) in percent vs OOM  E_p = 3.5e26 FLOP")
    plt.ylim(0, 100)
    plt.xlim(deta_min, deta_max)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Example: print implied H_max if subexponential in compute space
    H_today = H_today_default
    Hcap = H_max_compute_space(H_today, T0_E, gamma_E)
    if math.isfinite(Hcap):
        print(f"Implied H_max = {Hcap:.3g} minutes")
