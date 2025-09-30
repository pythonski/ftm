import math
import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from collections import deque

import numpy as np

import horizons as hz
import runtime as rt


# ---------------------------------------------
# Global configuration and defaults (edit here)
# ---------------------------------------------

# Time and discretization
DT_DEFAULT: float = 1.0 / 12.0  # years per step (monthly)
T_STEPS_DEFAULT: int = 600      # 50 years at monthly steps
TASKS_DEFAULT: int = 201        # number of percentile tasks on [0,1]

# Demography, technology, and preferences
G_L_DEFAULT: float = 0.010      # labor/population growth (per year)
G_TFP_DEFAULT: float = 0.010    # exogenous TFP drift (per year)
BETA_DISCOUNT_DEFAULT: float = 0.03  # pure rate of time preference (per year)
CRRA_ETA_DEFAULT: float = 1.50       # CRRA coefficient in per-capita consumption
LAMBDA_U_DEFAULT: float = 2.0        # penalty weight on unemployment rate squared
CONSUMPTION_WORKERS_ONLY_DEFAULT: bool = False

# Capital and hardware compute accumulation
DELTA_K_DEFAULT: float = 0.05   # physical capital depreciation (per year)
DELTA_Q_DEFAULT: float = 0.10   # physical compute depreciation (per year)
HARDWARE_DELAY_DEFAULT: float = 1.0  # deployment delay (years) for hardware efficiency in Q law

# Efficiency growth parameters and ceilings
R_H_DEFAULT: float = 1.0        # hardware efficiency responsiveness to knowledge growth
R_S_DEFAULT: float = 1.0        # software efficiency responsiveness to knowledge growth
U_H_CAP_DEFAULT: float = 1.0e3  # hard ceiling on hardware efficiency multiplier H(t)
U_S_CAP_DEFAULT: float = 1.0e3  # hard ceiling on software efficiency multiplier S(t)
H0_DEFAULT: float = 1.0         # initial hardware efficiency multiplier
S0_DEFAULT: float = 1.0         # initial software efficiency (eFLOP/FLOP) at 2025 baseline

# Knowledge stocks (drivers of efficiency growth)
Q_H0_DEFAULT: float = 1.0       # initial hardware knowledge stock
Q_S0_DEFAULT: float = 1.0       # initial software knowledge stock

# Initial macro stocks
K0_DEFAULT: float = 1.0         # initial physical capital (numeraire units)
TFP0_DEFAULT: float = 1.0       # initial TFP level (multiplier)
L0_DEFAULT: float = 1.0         # initial labor force
U0_DEFAULT: float = 0.0         # initial unemployed workers
C_T0_DEFAULT: float = 0.0       # initial training stock (accumulated)

# Effective compute anchor: choose Q0 so that S0 * Q0 = E_p_default
Q0_DEFAULT: float = hz.E_p_default / S0_DEFAULT

# Compute-space schedule and automation frontier params (pass-through to horizons)
T0_MONTHS_DEFAULT: float = hz.T0_months_default
GAMMA_TIME_DEFAULT: float = hz.gamma_time_default
R0_OOM_DEFAULT: float = hz.r0_default
R1_SLOPE_DEFAULT: float = hz.r1_default
H_TODAY_DEFAULT: float = hz.H_today_default
H_100_DEFAULT: float = hz.H_100_default
H_MODE_DEFAULT: float = hz.H_mode_default
KAPPA_DEFAULT: float = hz.kappa_default

# Runtime and training pipeline defaults (pass-through to runtime)
TAU_PER_E_DEFAULT: float = rt.tau_per_E_default
A_FF_DEFAULT: float = rt.a_ff_default
A_ATT_DEFAULT: float = rt.a_att_default
L_CONTEXT0_DEFAULT: int = rt.L0_default
L_CONTEXT_DEFAULT: int = rt.L_default
THETA_DEFAULT: float = rt.theta_default
K_RUNTIME_DEFAULT: float = rt.k_default
F_ACT_DEFAULT: float = rt.f_act_default
R_TPS_DEFAULT: float = rt.r_tps_default
U_FANOUT_DEFAULT: float = rt.u_fanout_default
M_COT_DEFAULT: float = rt.m_cot_default

# Goods production aggregator (cognitive tasks with capital leg)
ALPHA_G_DEFAULT: float = 0.5
RHO_G_DEFAULT: float = 0.0      # 0 -> Cobb-Douglas
PSI_G_DEFAULT: float = 0.7

# RD aggregators and experiments compute concavity (software)
ALPHA_S_DEFAULT: float = 0.5    # weight on experiments compute leg
RHO_S_DEFAULT: float = 0.0      # 0 -> Cobb-Douglas over legs
PSI_R_DEFAULT: float = 0.7      # CES param on cognitive inputs across tasks
XI_EXP_DEFAULT: float = 1.0     # concavity on experiments compute leg (E_S = C_expS^xi)

# Hardware R&D aggregator (cognitive with capital)
ALPHA_H_DEFAULT: float = 0.5
RHO_H_DEFAULT: float = 0.0
PSI_H_DEFAULT: float = 0.7

# Knowledge growth mapping from RD outputs
PHI_QS_DEFAULT: float = 1.0e-3
CHI_QS_DEFAULT: float = 1.0
PHI_QH_DEFAULT: float = 1.0e-3
CHI_QH_DEFAULT: float = 1.0

# Unemployment dynamics
DISP_K1_DEFAULT: float = 25.0   # slope of S-curve for displacement fraction
DISP_K2_DEFAULT: float = 0.01   # midpoint in terms of Δ automation
H0_FIND_DEFAULT: float = 0.50   # baseline job-finding hazard per year
SCAR_LAMBDA_DEFAULT: float = 0.50  # scarring rate per year
ENTRANTS_TO_U_DEFAULT: bool = True # add population growth entrants to U directly
REDEPLOY_FRACTION_DEFAULT: float = 0.0  # share of displaced redeployed immediately
PERMANENT_AUTO_DEFAULT: bool = True
AUTO_REMOVE_THRESHOLD_DEFAULT: float = 1.0  # frontier proxy threshold for permanent removal

# Share families and buckets
GOODS_BUCKETS: Tuple[str, ...] = ("C", "Q", "K")
COMPUTE_BUCKETS_BASE: Tuple[str, ...] = ("G", "T", "S", "expS")
LABOR_BUCKETS: Tuple[str, ...] = ("G", "H", "S")
CAPITAL_BUCKETS: Tuple[str, ...] = ("G", "H")
INCLUDE_HW_INFERENCE_DEFAULT: bool = False  # add compute bucket "H" if True

# Initial logits (controls initial shares via softmax)
B0_Y_DEFAULT: Dict[str, float] = {"C": 0.0, "Q": 0.0, "K": 0.0}
B0_C_DEFAULT: Dict[str, float] = {"G": 0.0, "T": 0.0, "S": 0.0, "expS": 0.0}
B0_L_DEFAULT: Dict[str, float] = {"G": 0.0, "H": 0.0, "S": 0.0}
B0_K_DEFAULT: Dict[str, float] = {"G": 0.0, "H": 0.0}

# Trend drifts for logits (g0) in each family (per year)
G0_Y_DEFAULT: Dict[str, float] = {"C": 0.0, "Q": 0.0, "K": 0.0}
G0_C_DEFAULT: Dict[str, float] = {"G": 0.0, "T": 0.0, "S": 0.0, "expS": 0.0}
G0_L_DEFAULT: Dict[str, float] = {"G": 0.0, "H": 0.0, "S": 0.0}
G0_K_DEFAULT: Dict[str, float] = {"G": 0.0, "H": 0.0}

# Optional bounds on nudges for numerical stability
U_MAX_ABS_DEFAULT: Optional[float] = None  # set to a small number (e.g. 0.1) to limit per-year nudges


# ---------------------------------------------
# Data classes
# ---------------------------------------------

@dataclass
class ShareLogits:
    b_Y: Dict[str, float] = field(default_factory=lambda: dict(B0_Y_DEFAULT))
    b_C: Dict[str, float] = field(default_factory=lambda: dict(B0_C_DEFAULT))
    b_L: Dict[str, float] = field(default_factory=lambda: dict(B0_L_DEFAULT))
    b_K: Dict[str, float] = field(default_factory=lambda: dict(B0_K_DEFAULT))


@dataclass
class ShareDrifts:
    g0_Y: Dict[str, float] = field(default_factory=lambda: dict(G0_Y_DEFAULT))
    g0_C: Dict[str, float] = field(default_factory=lambda: dict(G0_C_DEFAULT))
    g0_L: Dict[str, float] = field(default_factory=lambda: dict(G0_L_DEFAULT))
    g0_K: Dict[str, float] = field(default_factory=lambda: dict(G0_K_DEFAULT))


@dataclass
class Nudges:
    u_Y: Dict[str, float]
    u_C: Dict[str, float]
    u_L: Dict[str, float]
    u_K: Dict[str, float]


class DelayBuffer:
    def __init__(self, delay_years: float, dt_years: float, fill_value: float):
        size = max(1, int(round(delay_years / dt_years)))
        self._buf = deque([fill_value] * size, maxlen=size)

    def push(self, value: float) -> None:
        self._buf.append(value)

    def read(self) -> float:
        return self._buf[0]


@dataclass
class SimParams:
    dt: float = DT_DEFAULT
    T_steps: int = T_STEPS_DEFAULT
    num_tasks: int = TASKS_DEFAULT

    # Growth and preferences
    g_L: float = G_L_DEFAULT
    g_TFP: float = G_TFP_DEFAULT
    beta_discount: float = BETA_DISCOUNT_DEFAULT
    crra_eta: float = CRRA_ETA_DEFAULT
    lambda_U: float = LAMBDA_U_DEFAULT
    consumption_workers_only: bool = CONSUMPTION_WORKERS_ONLY_DEFAULT

    # Depreciation and delay
    delta_K: float = DELTA_K_DEFAULT
    delta_Q: float = DELTA_Q_DEFAULT
    d_H: float = HARDWARE_DELAY_DEFAULT

    # Efficiency caps and responsiveness
    r_H: float = R_H_DEFAULT
    r_S: float = R_S_DEFAULT
    U_H_cap: float = U_H_CAP_DEFAULT
    U_S_cap: float = U_S_CAP_DEFAULT

    # Initial stocks and conditions
    K0: float = K0_DEFAULT
    Q0: float = Q0_DEFAULT
    S0: float = S0_DEFAULT
    H0: float = H0_DEFAULT
    Q_H0: float = Q_H0_DEFAULT
    Q_S0: float = Q_S0_DEFAULT
    L0: float = L0_DEFAULT
    U0: float = U0_DEFAULT
    C_T0: float = C_T0_DEFAULT
    TFP0: float = TFP0_DEFAULT

    # Horizons schedule pass-through
    T0_months: float = T0_MONTHS_DEFAULT
    gamma_time: float = GAMMA_TIME_DEFAULT
    r0: float = R0_OOM_DEFAULT
    r1: float = R1_SLOPE_DEFAULT
    H_today: float = H_TODAY_DEFAULT
    H_100: float = H_100_DEFAULT
    H_mode: float = H_MODE_DEFAULT
    kappa: float = KAPPA_DEFAULT

    # Runtime pipeline pass-through
    tau_per_E: float = TAU_PER_E_DEFAULT
    a_ff: float = A_FF_DEFAULT
    a_att: float = A_ATT_DEFAULT
    L0_ctx: int = L_CONTEXT0_DEFAULT
    L_ctx: int = L_CONTEXT_DEFAULT
    theta: float = THETA_DEFAULT
    k_runtime: float = K_RUNTIME_DEFAULT
    f_act: float = F_ACT_DEFAULT
    r_tps: float = R_TPS_DEFAULT
    u_fanout: float = U_FANOUT_DEFAULT
    m_cot: float = M_COT_DEFAULT

    # Goods and RD aggregators
    alpha_G: float = ALPHA_G_DEFAULT
    rho_G: float = RHO_G_DEFAULT
    psi_G: float = PSI_G_DEFAULT

    alpha_S: float = ALPHA_S_DEFAULT
    rho_S: float = RHO_S_DEFAULT
    psi_R: float = PSI_R_DEFAULT
    xi_exp: float = XI_EXP_DEFAULT

    alpha_H: float = ALPHA_H_DEFAULT
    rho_H: float = RHO_H_DEFAULT
    psi_H: float = PSI_H_DEFAULT

    # Knowledge growth mapping
    phi_QS: float = PHI_QS_DEFAULT
    chi_QS: float = CHI_QS_DEFAULT
    phi_QH: float = PHI_QH_DEFAULT
    chi_QH: float = CHI_QH_DEFAULT

    # Unemployment
    disp_k1: float = DISP_K1_DEFAULT
    disp_k2: float = DISP_K2_DEFAULT
    h0_find: float = H0_FIND_DEFAULT
    scar_lambda: float = SCAR_LAMBDA_DEFAULT
    entrants_to_U: bool = ENTRANTS_TO_U_DEFAULT
    redeploy_frac: float = REDEPLOY_FRACTION_DEFAULT
    permanent_auto: bool = PERMANENT_AUTO_DEFAULT
    auto_remove_threshold: float = AUTO_REMOVE_THRESHOLD_DEFAULT

    # Share families
    include_hw_inference: bool = INCLUDE_HW_INFERENCE_DEFAULT

    # Logit drifts and initial logits
    drifts: ShareDrifts = field(default_factory=ShareDrifts)
    logits0: ShareLogits = field(default_factory=ShareLogits)

    # Nudge bounds
    u_max_abs: Optional[float] = U_MAX_ABS_DEFAULT


@dataclass
class SimState:
    t_index: int
    time_years: float

    # Macro and compute
    K: float
    Q: float
    S: float
    H: float
    C_T: float
    L: float
    TFP: float

    # Knowledge stocks
    Q_H: float
    Q_S: float

    # Labor market
    U: float
    mean_unemp_duration: float  # in years, for simple scarring hazard

    # Shares (logits)
    logits: ShareLogits

    # Auxiliaries
    A_frontier: float
    frac_auto_prev: float

    # Hardware deployment delay buffer
    H_delay: DelayBuffer

    # Last-period labor allocations per sector (for freed labor)
    last_L_alloc: Dict[str, np.ndarray]

    # Permanent automation labor rehire mask for goods tasks
    rehire_mask: np.ndarray

    # Output normalization baseline (raw Y at t=0)
    Y0_raw: Optional[float]


# ---------------------------------------------
# Helpers
# ---------------------------------------------

def softmax_from_logits(logits: Dict[str, float], buckets: Tuple[str, ...]) -> Dict[str, float]:
    xs = np.array([logits.get(z, 0.0) for z in buckets], dtype=float)
    m = float(np.max(xs))
    exps = np.exp(xs - m)
    s = float(np.sum(exps))
    if s <= 0.0:
        probs = np.full_like(exps, 1.0 / len(buckets))
    else:
        probs = exps / s
    return {z: float(p) for z, p in zip(buckets, probs)}


def compute_buckets(include_hw_inference: bool) -> Tuple[str, ...]:
    if include_hw_inference:
        return tuple(list(COMPUTE_BUCKETS_BASE) + ["H"])
    return COMPUTE_BUCKETS_BASE


def update_logits(logits: Dict[str, float], g0: Dict[str, float], u: Dict[str, float], dt: float, u_max_abs: Optional[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in set(list(logits.keys()) + list(g0.keys()) + list(u.keys())):
        nud = u.get(k, 0.0)
        if u_max_abs is not None:
            if nud > u_max_abs:
                nud = u_max_abs
            elif nud < -u_max_abs:
                nud = -u_max_abs
        out[k] = logits.get(k, 0.0) + (g0.get(k, 0.0) + nud) * dt
    return out


def penalty_to_ceiling(x: float, U_cap: float, x0: float) -> float:
    x = max(1e-15, min(x, U_cap - 1e-15))
    if U_cap <= x:  # should not happen due to min above
        return 0.0
    denom = math.log(U_cap / x0)
    if denom <= 0.0:
        return 0.0
    return max(0.0, min(1.0, math.log(U_cap / x) / denom))


def automation_frontier_C(C_effective: float, params: SimParams) -> float:
    T0_E, gamma_E = hz.calibrate_compute_space(
        T0_months=params.T0_months,
        gamma_time=params.gamma_time,
        r0=params.r0,
        r1=params.r1,
    )
    return hz.A_of_E_CS(
        C_effective,
        E_p=hz.E_p_default,
        H_today=params.H_today,
        H_100=params.H_100,
        H_mode=params.H_mode,
        kappa=params.kappa,
        T0_months=params.T0_months,
        gamma_time=params.gamma_time,
        r0=params.r0,
        r1=params.r1,
        T0_E=T0_E,
        gamma_E=gamma_E,
    )


def efficiency_from_percentile(p: float, params: SimParams) -> float:
    iota = rt.iota_of_percentile(
        p,
        tau_per_E=params.tau_per_E,
        H_today=params.H_today,
        H_100=params.H_100,
        H_mode=params.H_mode,
        kappa=params.kappa,
        E_p=hz.E_p_default,
        T0_months=params.T0_months,
        gamma_time=params.gamma_time,
        r0=params.r0,
        r1=params.r1,
        a_ff=params.a_ff,
        a_att=params.a_att,
        L=params.L_ctx,
        L0=params.L0_ctx,
        theta=params.theta,
        k=params.k_runtime,
        f_act=params.f_act,
        r_tps=params.r_tps,
        u_fanout=params.u_fanout,
        m_cot=params.m_cot,
    )
    return 1.0 / max(iota, 1e-30)


def efficiency_RD_from_percentile(p: float, params: SimParams) -> float:
    iota = rt.iota_of_percentile_RD(
        p,
        tau_per_E=params.tau_per_E,
        H_today=params.H_today,
        H_100=params.H_100,
        H_mode=hz.H_mode_RD_default,
        kappa=hz.kappa_RD_default,
        E_p=hz.E_p_default,
        T0_months=params.T0_months,
        gamma_time=params.gamma_time,
        r0=params.r0,
        r1=params.r1,
        a_ff=params.a_ff,
        a_att=params.a_att,
        L=params.L_ctx,
        L0=params.L0_ctx,
        theta=params.theta,
        k=params.k_runtime,
        f_act=params.f_act,
        r_tps=params.r_tps,
        u_fanout=params.u_fanout,
        m_cot=params.m_cot,
    )
    return 1.0 / max(iota, 1e-30)


def ces_two_leg(x: float, y: float, alpha: float, rho: float) -> float:
    x = max(0.0, x)
    y = max(0.0, y)
    alpha = min(max(alpha, 1e-9), 1.0 - 1e-9)
    if abs(rho) < 1e-12:
        return (x ** alpha) * (y ** (1.0 - alpha))
    return (alpha * (x ** rho) + (1.0 - alpha) * (y ** rho)) ** (1.0 / rho)


def ces_tasks_value(T_vec: np.ndarray, beta: np.ndarray, psi: float) -> float:
    T_nonneg = np.maximum(0.0, T_vec)
    beta = np.maximum(1e-15, beta)
    if abs(psi) < 1e-12:
        # limit psi -> 0: product of T_i^{beta_i} (normalized beta)
        w = beta / np.sum(beta)
        return float(np.prod(np.maximum(1e-12, T_nonneg) ** w))
    S = float(np.sum(beta * (T_nonneg ** psi)))
    return S ** (1.0 / psi)


def allocate_cognitive(L_total: float,
                       C_total: float,
                       eta: np.ndarray,
                       compute_allowed: np.ndarray,
                       beta: np.ndarray,
                       psi: float,
                       labor_allowed: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = eta.shape[0]
    L_total = max(0.0, L_total)
    C_total = max(0.0, C_total)
    beta = np.maximum(1e-15, beta)

    # Labor-only allocation weights across tasks (respect mask)
    if abs(psi - 1.0) < 1e-12:
        w_L = beta.copy()
    else:
        w_L = beta ** (1.0 / (1.0 - psi))
    if labor_allowed is None:
        allowed_L = np.ones(n, dtype=float)
    else:
        allowed_L = labor_allowed.astype(float)
    w_L = w_L * allowed_L
    w_L_sum = float(np.sum(w_L))
    if w_L_sum <= 0.0:
        L_i = np.zeros(n)
    else:
        L_i = (L_total * w_L) / w_L_sum

    # Compute-only allocation weights across allowed tasks
    allowed = compute_allowed.astype(float)
    if abs(psi - 1.0) < 1e-12:
        w_C_raw = beta * eta
    else:
        w_C_raw = (beta * eta) ** (1.0 / (1.0 - psi))
    w_C = w_C_raw * allowed
    denom = float(np.sum(w_C / np.maximum(1e-30, eta)))
    if denom <= 0.0 or C_total <= 0.0:
        C_i = np.zeros(n)
    else:
        s_C = C_total / denom
        C_i = (s_C * w_C) / np.maximum(1e-30, eta)

    T_i = L_i + eta * C_i
    return L_i, C_i, T_i


# ---------------------------------------------
# Initialization
# ---------------------------------------------

def initialize_state(params: SimParams) -> SimState:
    delay = DelayBuffer(params.d_H, params.dt, params.H0)
    logits = dataclasses.replace(params.logits0)  # shallow copy
    C_eff = params.S0 * params.Q0
    A0 = automation_frontier_C(C_eff, params)
    # initialize last allocations to zeros and full rehire mask
    zero_alloc = np.zeros(params.num_tasks, dtype=float)
    last_L_alloc = {"G": zero_alloc.copy(), "S": zero_alloc.copy(), "H": zero_alloc.copy()}
    rehire_mask = np.ones(params.num_tasks, dtype=float)
    return SimState(
        t_index=0,
        time_years=0.0,
        K=params.K0,
        Q=params.Q0,
        S=params.S0,
        H=params.H0,
        C_T=params.C_T0,
        L=params.L0,
        TFP=params.TFP0,
        Q_H=params.Q_H0,
        Q_S=params.Q_S0,
        U=params.U0,
        mean_unemp_duration=0.0,
        logits=logits,
        A_frontier=A0,
        frac_auto_prev=A0,
        H_delay=delay,
        last_L_alloc=last_L_alloc,
        rehire_mask=rehire_mask,
        Y0_raw=None, # Initialize Y0_raw to None
    )


# ---------------------------------------------
# One period step
# ---------------------------------------------

def step(state: SimState, nudges: Nudges, params: SimParams) -> Tuple[SimState, Dict[str, float]]:
    dt = params.dt

    # Shares from logits
    comp_buckets = compute_buckets(params.include_hw_inference)
    F_Y = softmax_from_logits(state.logits.b_Y, GOODS_BUCKETS)
    F_C = softmax_from_logits(state.logits.b_C, comp_buckets)
    F_L = softmax_from_logits(state.logits.b_L, LABOR_BUCKETS)
    F_K = softmax_from_logits(state.logits.b_K, CAPITAL_BUCKETS)

    # Effective compute and automation frontier
    C_eff = state.S * state.Q
    A_t = automation_frontier_C(C_eff, params)

    # Resource levels
    L_avail = max(0.0, state.L - state.U)
    L_G = F_L.get("G", 0.0) * L_avail
    L_S = F_L.get("S", 0.0) * L_avail
    L_H = F_L.get("H", 0.0) * L_avail

    K_G = F_K.get("G", 0.0) * state.K
    K_H = F_K.get("H", 0.0) * state.K

    C_G = F_C.get("G", 0.0) * C_eff
    C_T_flow = F_C.get("T", 0.0) * C_eff
    C_S_alloc = F_C.get("S", 0.0) * C_eff
    C_expS = F_C.get("expS", 0.0) * C_eff
    C_H_alloc = F_C.get("H", 0.0) * C_eff if params.include_hw_inference else 0.0

    # Percentile grid and efficiencies
    p_grid = np.linspace(0.0, 1.0, params.num_tasks)
    eta_G = np.array([efficiency_from_percentile(p, params) for p in p_grid], dtype=float)
    eta_S = np.array([efficiency_RD_from_percentile(p, params) for p in p_grid], dtype=float)
    eta_H = np.array([efficiency_RD_from_percentile(p, params) for p in p_grid], dtype=float)

    # Compute allowed masks
    compute_allowed_G = (p_grid <= A_t).astype(float)
    compute_allowed_S = np.ones_like(p_grid)
    compute_allowed_H = np.ones_like(p_grid) if params.include_hw_inference else np.zeros_like(p_grid)

    # Permanent automation rehire mask update for goods labor
    rehire_mask_next = state.rehire_mask.copy()
    if params.permanent_auto:
        automated_now = (p_grid <= A_t)
        rehire_mask_next[automated_now] = 0.0

    # Task weights (uniform)
    beta_tasks = np.ones(params.num_tasks, dtype=float) / float(params.num_tasks)

    # Intraperiod allocations: Goods (respect labor rehire mask)
    L_G_i, C_G_i, T_G_i = allocate_cognitive(L_G, C_G, eta_G, compute_allowed_G, beta_tasks, params.psi_G, labor_allowed=rehire_mask_next)
    C_G_cog = ces_tasks_value(T_G_i, beta_tasks, params.psi_G)
    Y_raw = state.TFP * ces_two_leg(K_G, C_G_cog, params.alpha_G, params.rho_G)

    # Initialize Y0 baseline if unset
    Y0_raw = state.Y0_raw if state.Y0_raw is not None else (Y_raw if state.t_index == 0 else Y_raw)
    Y_norm = Y_raw / max(1e-30, Y0_raw)

    # Software R&D
    L_S_i, C_S_i, T_S_i = allocate_cognitive(L_S, C_S_alloc, eta_S, compute_allowed_S, beta_tasks, params.psi_R)
    C_S_cog = ces_tasks_value(T_S_i, beta_tasks, params.psi_R)
    E_S = (C_expS ** params.xi_exp) if params.xi_exp != 1.0 else C_expS
    R_S = state.TFP * ces_two_leg(E_S, C_S_cog, params.alpha_S, params.rho_S)

    # Hardware R&D (always included; compute leg may be zero if not enabled)
    L_H_i, C_H_i, T_H_i = allocate_cognitive(L_H, C_H_alloc, eta_H, compute_allowed_H, beta_tasks, params.psi_H)
    C_H_cog = ces_tasks_value(T_H_i, beta_tasks, params.psi_H)
    R_H = state.TFP * ces_two_leg(K_H, C_H_cog, params.alpha_H, params.rho_H)

    # Goods budget-derived investments (use raw Y for real flows)
    I_Q = F_Y["Q"] * Y_raw
    I_K = F_Y["K"] * Y_raw

    # Efficiency penalties and growth rates
    P_H = penalty_to_ceiling(state.H, params.U_H_cap, params.H0)
    P_S = penalty_to_ceiling(state.S, params.U_S_cap, params.S0)

    # Knowledge growth mapping
    g_Q_S = params.phi_QS * (max(0.0, R_S) ** params.chi_QS)
    g_Q_H = params.phi_QH * (max(0.0, R_H) ** params.chi_QH)

    g_H = params.r_H * P_H * g_Q_H
    g_S = params.r_S * P_S * g_Q_S

    # Update efficiencies
    H_next = state.H * math.exp(g_H * dt)
    S_next = state.S * math.exp(g_S * dt)

    # Hardware deployment delay: Q uses H(t - d_H)
    state.H_delay.push(H_next)
    H_deployed = state.H_delay.read()

    # Update Q and K
    Q_next = state.Q + dt * (I_Q * H_deployed - params.delta_Q * state.Q)
    K_next = state.K + dt * (I_K - params.delta_K * state.K)

    # Update training stock
    C_T_next = state.C_T + dt * C_T_flow

    # Update labor force and TFP
    L_next = state.L * math.exp(params.g_L * dt)
    TFP_next = state.TFP * math.exp(params.g_TFP * dt)

    # Unemployment dynamics
    frac_auto_c = A_t
    delta_auto = frac_auto_c - state.frac_auto_prev
    disp_frac = 1.0 / (1.0 + math.exp(-params.disp_k1 * (delta_auto - params.disp_k2)))

    # Freed labor from task reallocations
    freed_G = float(np.sum(np.maximum(0.0, state.last_L_alloc["G"] - L_G_i)))
    freed_S = float(np.sum(np.maximum(0.0, state.last_L_alloc["S"] - L_S_i)))
    freed_H = float(np.sum(np.maximum(0.0, state.last_L_alloc["H"] - L_H_i)))
    freed_total = freed_G + freed_S + freed_H

    displaced = disp_frac * freed_total
    redeployed = params.redeploy_frac * displaced

    entrants = max(0.0, L_next - state.L) if params.entrants_to_U else 0.0

    # Scarring hazard using mean duration proxy (per-year hazard)
    h_find = params.h0_find * math.exp(-params.scar_lambda * state.mean_unemp_duration)
    hires_flow = dt * h_find * state.U

    U_flow = -hires_flow + (displaced - redeployed) + entrants
    U_next = max(0.0, state.U + U_flow)

    # Update mean unemployment duration: survivors age by dt, new inflow has 0 duration
    survivors = max(0.0, state.U - hires_flow)
    if U_next > 1e-12:
        d_next = ((survivors) * (state.mean_unemp_duration + dt)) / U_next
    else:
        d_next = 0.0

    # Update knowledge stocks (exponential growth by g_Q_*)
    Q_S_next = state.Q_S * math.exp(g_Q_S * dt)
    Q_H_next = state.Q_H * math.exp(g_Q_H * dt)

    # Update logits via trends + nudges
    b_Y_next = update_logits(state.logits.b_Y, params.drifts.g0_Y, nudges.u_Y, dt, params.u_max_abs)
    b_C_next = update_logits(state.logits.b_C, params.drifts.g0_C, nudges.u_C, dt, params.u_max_abs)
    b_L_next = update_logits(state.logits.b_L, params.drifts.g0_L, nudges.u_L, dt, params.u_max_abs)
    b_K_next = update_logits(state.logits.b_K, params.drifts.g0_K, nudges.u_K, dt, params.u_max_abs)

    next_logits = ShareLogits(b_Y=b_Y_next, b_C=b_C_next, b_L=b_L_next, b_K=b_K_next)

    # Compute per-capita consumption and utility contribution
    C_goods_raw = F_Y["C"] * Y_raw
    C_goods_norm = F_Y["C"] * Y_norm
    pop_divisor = (state.L - state.U) if params.consumption_workers_only else state.L
    c_pc_norm = C_goods_norm / max(1e-12, pop_divisor)

    if params.crra_eta == 1.0:
        per_period_utility = math.log(max(1e-12, c_pc_norm))
    else:
        per_period_utility = (c_pc_norm ** (1.0 - params.crra_eta) - 1.0) / (1.0 - params.crra_eta)

    u_rate = state.U / max(1e-12, state.L)
    per_period_obj = per_period_utility - params.lambda_U * (u_rate ** 2)

    diagnostics = {
        "Y_raw": Y_raw,
        "Y_norm": Y_norm,
        "C_goods_raw": C_goods_raw,
        "C_goods_norm": C_goods_norm,
        "I_Q": I_Q,
        "I_K": I_K,
        "C": C_eff,
        "C_G": C_G,
        "C_T_flow": C_T_flow,
        "C_S": C_S_alloc,
        "C_expS": C_expS,
        "C_H": C_H_alloc,
        "A": A_t,
        "u_rate": u_rate,
        "U": state.U,
        "hires": hires_flow,
        "displaced": displaced,
        "freed_total": freed_total,
        "entrants": entrants,
        "utility": per_period_utility,
        "objective": per_period_obj,
        "H_deployed": H_deployed,
        "g_H": g_H,
        "g_S": g_S,
        "R_S": R_S,
        "R_H": R_H,
        "C_G_cog": C_G_cog,
        "C_S_cog": C_S_cog,
        "C_H_cog": C_H_cog,
        "F_Y_C": F_Y["C"],
        "F_Y_Q": F_Y["Q"],
        "F_Y_K": F_Y["K"],
    }

    next_state = SimState(
        t_index=state.t_index + 1,
        time_years=state.time_years + dt,
        K=K_next,
        Q=Q_next,
        S=S_next,
        H=H_next,
        C_T=C_T_next,
        L=L_next,
        TFP=TFP_next,
        Q_H=Q_H_next,
        Q_S=Q_S_next,
        U=U_next,
        mean_unemp_duration=d_next,
        logits=next_logits,
        A_frontier=A_t,
        frac_auto_prev=frac_auto_c,
        H_delay=state.H_delay,
        last_L_alloc={"G": L_G_i, "S": L_S_i, "H": L_H_i},
        rehire_mask=rehire_mask_next,
        Y0_raw=Y0_raw,
    )

    return next_state, diagnostics


# ---------------------------------------------
# Example nudges factory (zeros)
# ---------------------------------------------

def zero_nudges(params: SimParams) -> Nudges:
    comp_buckets = compute_buckets(params.include_hw_inference)
    return Nudges(
        u_Y={z: 0.0 for z in GOODS_BUCKETS},
        u_C={z: 0.0 for z in comp_buckets},
        u_L={z: 0.0 for z in LABOR_BUCKETS},
        u_K={z: 0.0 for z in CAPITAL_BUCKETS},
    )


# ---------------------------------------------
# Simulation loop
# ---------------------------------------------

def run_simulation(params: SimParams,
                   nudges_sequence: Optional[List[Nudges]] = None) -> Tuple[List[SimState], Dict[str, np.ndarray]]:
    state = initialize_state(params)
    states: List[SimState] = [state]
    if nudges_sequence is None:
        z = zero_nudges(params)
        nudges_sequence = [z for _ in range(params.T_steps)]

    # Histories
    T = params.T_steps
    times = np.zeros(T + 1)
    Y_hist = np.zeros(T + 1)
    U_hist = np.zeros(T + 1)
    A_hist = np.zeros(T + 1)
    C_hist = np.zeros(T + 1)
    obj_hist = np.zeros(T + 1)
    disc_weights = np.zeros(T + 1)

    times[0] = state.time_years
    Y_hist[0] = 1.0 # Set initial Y history to 1.0
    U_hist[0] = state.U
    A_hist[0] = state.A_frontier
    C_hist[0] = state.S * state.Q
    obj_hist[0] = 0.0
    disc_weights[0] = 1.0

    discounted_objective = 0.0

    for t in range(T):
        nud = nudges_sequence[t]
        next_state, diag = step(state, nud, params)

        # Discount weight exp(-(beta - g_L) * t)
        w = math.exp(-(params.beta_discount - params.g_L) * next_state.time_years)
        discounted_objective += w * diag["objective"]

        times[t + 1] = next_state.time_years
        Y_hist[t + 1] = diag["Y_norm"] # Read Y_norm from diagnostics
        U_hist[t + 1] = next_state.U
        A_hist[t + 1] = next_state.A_frontier
        C_hist[t + 1] = next_state.S * next_state.Q
        obj_hist[t + 1] = discounted_objective
        disc_weights[t + 1] = w

        states.append(next_state)
        state = next_state

    history = {
        "time": times,
        "Y": Y_hist,
        "U": U_hist,
        "A": A_hist,
        "C": C_hist,
        "disc_weight": disc_weights,
        "obj_cum": obj_hist,
    }
    return states, history
