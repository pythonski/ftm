import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple

__all__ = [
    "VacancyMatchingParams",
    "VacancyMatchingLabourMarket",
    "compute_freed_labour_by_sector",
    "second_pass_reallocate",
]


def _logistic(x: float, k: float, x0: float) -> float:
    """Standard logistic S-curve used for the displacement fraction.

    Parameters
    ----------
    x : float
        Input value (Δ_auto in the paper).
    k : float
        Steepness of the curve.
    x0 : float
        Mid-point shift (p in the paper).
    """
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


def _softplus(x: np.ndarray, a: float) -> np.ndarray:
	"""Smooth positive-part operator a*log(1+exp(x/a)).
	Numerically-stable implementation using the identity:
	softplus(y) = log1p(exp(-|y|)) + max(y, 0), with y = x/a.
	When a<=0, falls back to max(0, x) elementwise.
	"""
	if a <= 0:
		return np.maximum(0.0, x)
	y = x / max(a, 1e-18)
	return a * (np.log1p(np.exp(-np.abs(y))) + np.maximum(y, 0.0))


@dataclass
class VacancyMatchingParams:
    """Container for all the behavioural parameters of the vacancy-matching labour market.

    The default values are *stylised* – they are not calibrated to any real
    economy and should be treated as placeholders only.  They are, however,
    chosen so that the model remains numerically stable for typical time-steps
    (``dt ≃ 0.1`` years).
    """

    # Displacement S-curve  -------------------------------------------------
    logistic_k: float = 150.0  # Steepness – larger → sharper transition
    logistic_p: float = 0.00   # Horizontal shift (mid-point)
    disp_smoothing_alpha: float = 1.0  # EMA smoothing for Δa (1.0 = no smoothing)

    # Immediate redeployment -----------------------------------------------
    immediate_reemployment_frac: float = 0.20  # Fraction of displaced workers re-hired instantly

    # Vacancy posting process ----------------------------------------------
    zeta_V: float = 1e-4   # Vacancy intensity per unit of GWP
    delta_V: float = 0.10  # Annual vacancy closing rate

    # Matching function -----------------------------------------------------
    m: float = 0.30        # Total factor productivity of the matching function
    alpha: float = 0.40    # Elasticity of matches w.r.t. unemployed workers (rest is vacancies)

    # Second pass dynamics --------------------------------------------------
    second_pass_enabled: bool = True  # Whether to perform second pass reallocation


class VacancyMatchingLabourMarket:
    """Implements a simple stock-flow labour market with unemployment frictions.

    The model tracks two state variables:

    * ``U`` – the stock of unemployed workers (persons).
    * ``V`` – the stock of open vacancies (job positions).

    Dynamics follow the standard *posting + matching* framework.
    """

    def __init__(self, params: VacancyMatchingParams, dt: float):
        self.params = params
        self.dt = dt  # Simulation time-step (years)

        # State variables ---------------------------------------------------
        self.U: float = 0.0  # unemployed workers
        self.V: float = 0.0  # open vacancies

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def step(
        self,
        freed_total: float,
        delta_auto: float,
        current_gwp: float,
    ) -> Dict[str, float]:
        """Advance the labour-market state by one simulation step.

        Parameters
        ----------
        freed_total : float
            Total number of previously employed workers whose tasks became
            automated between *t-1* and *t*.
        delta_auto : float
            Change in the fraction of automated tasks in the overall economy
            between *t-1* and *t*.
        current_gwp : float
            Gross world product at time *t* (monetary units per year).

        Returns
        -------
        Dict[str, float]
            A dictionary with diagnostic statistics for the current step.
        """
        p = self.params

        # 1) Determine how many of the freed workers are displaced ----------
        # Optionally smooth Δa_t with an EMA to reduce pulses
        alpha = max(0.0, min(1.0, getattr(p, 'disp_smoothing_alpha', 1.0)))
        if not hasattr(self, '_ema_delta_a'):
            self._ema_delta_a = delta_auto
        self._ema_delta_a = alpha * delta_auto + (1.0 - alpha) * self._ema_delta_a
        disp_frac = _logistic(self._ema_delta_a, p.logistic_k, p.logistic_p)
        # Net displaced after immediate redeployment (treat as a flow per year)
        displaced_flow = (1.0 - p.immediate_reemployment_frac) * disp_frac * freed_total

        # 2) Matching function → hires (flow per year) ---------------------
        hires_flow = p.m * (self.U ** p.alpha) * (max(self.V, 0.0) ** (1.0 - p.alpha))

        # 3) Update unemployment stock with Δt scaling ----------------------
        dt = self.dt
        self.U = max(0.0, self.U + dt * (displaced_flow - hires_flow))

        # Keep diagnostics compatible
        displaced_net = dt * displaced_flow
        redeployed = dt * (p.immediate_reemployment_frac * disp_frac * freed_total)
        hires = dt * hires_flow

        # 4) Vacancy posting process (RK4 integration) ---------------------
        def f(V):
            # Optional cap to avoid explosive vacancy growth when Y spikes
            zeta_eff = min(p.zeta_V, 1e-6 + p.zeta_V)  # no-op cap placeholder; tune if needed
            return zeta_eff * current_gwp - p.delta_V * V
        dt = self.dt
        V0 = self.V
        k1 = f(V0)
        k2 = f(V0 + 0.5 * dt * k1)
        k3 = f(V0 + 0.5 * dt * k2)
        k4 = f(V0 + dt * k3)
        V_new = V0 + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self.V = max(0.0, V_new)

        return {
            "freed_total": freed_total,
            "disp_frac": disp_frac,
            "displaced": displaced_net,
            "redeployed": redeployed,
            "hires": hires,
            "U": self.U,
            "V": self.V,
        }


# ------------------------------------------------------------------
# Helper utilities
# ------------------------------------------------------------------

def _sector_freed(prev: np.ndarray, curr: np.ndarray, a: float) -> float:
    """Vectorised helper: labour freed in a single sector for one step.
    Uses softplus with smoothness *a*; when *a*<=0, reverts to positive part.
    """
    delta = prev - curr
    return float(_softplus(delta, a).sum())


def compute_freed_labour_by_sector(
    prev_state: Dict[str, np.ndarray],
    curr_state: Dict[str, np.ndarray],
    a: float = 0.0,
) -> Tuple[Dict[str, float], float]:
    """Compute freed labour for all sectors between two consecutive steps.

    The *state* dictionaries must map the sector identifiers ``'G'``, ``'H'``,
    ``'S'`` and ``'T'`` to *task-level* labour-input vectors **including** the
    dummy *compute* task at index 0.

    Parameters
    ----------
    prev_state, curr_state : dict
        Maps sector → task-level labour vectors (including index 0 dummy task).
    a : float
        Softplus smoothness; when 0, uses a hard positive-part max(0, x).

    Returns
    -------
    Tuple[Dict[str, float], float]
        A pair *(freed_by_sector, freed_total)*.
    """
    freed_by_sec: Dict[str, float] = {}

    total = 0.0
    for s in ("G", "H", "S", "T"):
        if s in prev_state and s in curr_state:
            freed = _sector_freed(prev_state[s], curr_state[s], a)
        else:
            freed = 0.0
        freed_by_sec[s] = freed
        total += freed

    return freed_by_sec, total 


# ------------------------------------------------------------------
# Integration helpers (optional)
# ------------------------------------------------------------------

def second_pass_reallocate(model, lm, t_idx: int) -> None:
    """Perform a *second-pass* allocation after updating unemployment.

    This helper mutates the *model* in-place and should be called **after** the
    first pass of production for the current step has been completed **and**
    after *lm.step*(...) has been invoked.

    The implementation follows the procedure outlined in the specification:

    1. Reduce the effective labour supply by the unemployment stock ``U``.
    2. Re-run the sector allocation / production routines for the current time
       index.

    Notes
    -----
    * The helper assumes that the *model* object implements the same public API
      as :class:`~ftm.core.model.SimulateTakeOff` (namely the methods
      *goods_production*, *hardware_rnd_production* and *software_rnd_production*
      plus the *production* convenience wrapper).
    * Capital and compute budgets are **not** adjusted during the second pass –
      only labour inputs change.  This is consistent with the idea that capital
      and compute budgets are set at the beginning of the year.
    * If *second_pass_enabled* is False in the labour market parameters, this
      function returns early without performing any reallocation.
    """

    # Check if second pass is enabled
    if not lm.params.second_pass_enabled:
        return

    # 1) Shrink total labour by the unemployment stock -----------------------
    # Get unemployment from the appropriate attribute (depends on model type)
    if hasattr(lm, 'U'):
        # Vacancy matching model
        U = lm.U
    elif hasattr(lm, 'unemployed_labour'):
        # Legacy unemployment model
        U = lm.unemployed_labour
    else:
        print("[second-pass] Warning: Could not find unemployment stock, skipping second pass")
        return
        
    L_effective = max(0.0, model.labour[t_idx] - U)
    print(f"[second-pass] t={model.index_to_time(t_idx):.2f} year | U={U:.2e} | L_total: {model.labour[t_idx]:.2e} → {L_effective:.2e}")
    model.labour[t_idx] = L_effective

    # 2) Propagate the change to sub-budgets used inside production ----------
    # Fractional allocations (frac_labour_*) remain unchanged – only the total
    # size of the pie changes.
    model.labour_goods[t_idx] = L_effective * model.frac_labour_goods[t_idx]
    model.labour_hardware_rnd[t_idx] = L_effective * model.frac_labour_hardware_rnd[t_idx]
    model.labour_software_rnd[t_idx] = L_effective * model.frac_labour_software_rnd[t_idx]

    # 3) Re-run the sector production routines ------------------------------
    print("[second-pass] Re-running production routines...")
    model.goods_production(t_idx)
    model.hardware_rnd_production(t_idx)
    model.software_rnd_production(t_idx)
    print("[second-pass] Done.") 