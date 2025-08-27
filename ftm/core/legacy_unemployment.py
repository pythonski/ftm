import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple

__all__ = [
    "LegacyUnemploymentParams",
    "LegacyUnemploymentModel",
    "compute_freed_labour_by_sector",
]


def _logistic_displacement(delta_auto: float, k: float, mid: float) -> float:
    """Logistic displacement function to determine what fraction of freed labour becomes displaced.
    
    Parameters
    ----------
    delta_auto : float
        Change in automation fraction between timesteps
    k : float
        Steepness parameter for the logistic curve
    mid : float
        Midpoint of the logistic curve (automation rate at which 50% become displaced)
    
    Returns
    -------
    float
        Fraction of freed labour that becomes displaced (0-1)
    """
    return 1.0 / (1.0 + np.exp(-k * (delta_auto - mid)))


@dataclass
class LegacyUnemploymentParams:
    """Container for all the behavioural parameters of the legacy unemployment model.
    
    The default values are based on the original unemployment mechanism described
    in the model documentation.
    """
    
    # Redeployment parameters
    redeployment_rate: float = 0.5  # Fraction of displaced workers that can be redeployed immediately
    
    # Job finding parameters (scarring form)
    job_finding_base_rate: float = 0.1  # Baseline yearly hazard h0 that an unemployed worker finds a job
    scarring_lambda: float = 0.3        # Exponential scarring coefficient λ in h = h0·e^{-λ·d}
    
    # Displacement function parameters (single S-curve on Δ automation)
    displacement_k: float = 10   # Steepness of the logistic displacement curve
    displacement_mid: float = 0.05  # Midpoint of the logistic curve
    # Second pass toggle (for compatibility with second_pass_reallocate)
    second_pass_enabled: bool = True  # Whether to perform second-pass reallocation
    
    # Convex unemployment penalty weight in the objective (applied as λ_U·u^2)
    lambda_U: float = 0.0


class LegacyUnemploymentModel:
    """Implements the legacy unemployment mechanism as described in the original model.
    
    This model tracks:
    - unemployed_labour: The stock of unemployed workers
    - unemployment_rate: The percentage of the workforce that is unemployed
    - labour_available: The effective labour supply after subtracting unemployed workers
    """
    
    def __init__(self, params: LegacyUnemploymentParams, dt: float):
        self.params = params
        self.dt = dt  # Simulation time-step (years)
        
        # State variables
        self.unemployed_labour: float = 0.0
        self.unemployment_rate: float = 0.0
        self.labour_available: float = 0.0
        # For compatibility with second_pass_reallocate (expects lm.U)
        self.U: float = 0.0
        # Track average unemployment duration (years) for scarring
        self._avg_duration: float = 0.0
    
    def step(
        self,
        freed_total: float,
        delta_auto: float,
        current_gwp: float,
        current_labour: float,
        gwp_growth: float,
        automation_fraction: float,
    ) -> Dict[str, float]:
        """Advance the unemployment state by one simulation step.
        
        Parameters
        ----------
        freed_total : float
            Total number of previously employed workers whose tasks became
            automated between t-1 and t.
        delta_auto : float
            Change in the fraction of automated tasks in the overall economy
            between t-1 and t.
        current_gwp : float
            Gross world product at time t (monetary units per year).
        current_labour : float
            Total labour force at time t.
        gwp_growth : float
            Current GWP growth rate (unused in scarring variant).
        automation_fraction : float
            Current fraction of tasks that are automated.
        
        Returns
        -------
        Dict[str, float]
            A dictionary with diagnostic statistics for the current step.
        """
        p = self.params
        dt = self.dt
        
        # Track labour-force growth as unemployed inflow -----------------------
        if not hasattr(self, '_last_labour_observed'):
            self._last_labour_observed = current_labour
        labour_growth_inflow = max(0.0, current_labour - self._last_labour_observed)
        self._last_labour_observed = current_labour
        
        # 1) Displacement: single S-curve on Δ automation ---------------------
        displacement_frac = 1.0 / (1.0 + np.exp(-p.displacement_k * (delta_auto - p.displacement_mid)))
        displaced = displacement_frac * freed_total
        
        # 2) Immediate redeployment (disabled at full automation) --------------
        full_auto = automation_fraction >= 0.9999
        redeployment_rate_eff = 0.0 if full_auto else p.redeployment_rate
        redeployed = redeployment_rate_eff * displaced
        
        # 3) Job-finding hazard with exponential scarring ----------------------
        # Hazard h = h0 · exp(-λ · d), where d is avg unemployment duration (years)
        if full_auto:
            hazard = 0.0
        else:
            h0 = max(0.0, min(1.0, p.job_finding_base_rate))
            hazard = h0 * np.exp(-p.scarring_lambda * max(0.0, self._avg_duration))
            hazard = max(0.0, min(1.0, hazard))
        
        # 4) Update unemployment stock (random matching from the pool) ---------
        U_prev = self.unemployed_labour
        unemployed_base = U_prev + labour_growth_inflow
        hires_from_unemployed = unemployed_base * hazard
        survivors = max(0.0, unemployed_base - hires_from_unemployed)
        new_entrants = max(0.0, displaced - redeployed)
        new_unemployed = survivors + new_entrants
        
        # 5) Update average unemployment duration (cohort-average) -------------
        # Assume hires are a random sample from the pool; survivors age by dt; new entrants start at 0.
        total_duration_prev = U_prev * self._avg_duration
        prehire_total_duration = total_duration_prev  # labour_growth_inflow enters with 0 duration
        survival_frac = 0.0 if unemployed_base <= 0.0 else (survivors / unemployed_base)
        total_duration_after_hires = survival_frac * prehire_total_duration + survivors * dt
        total_duration_final = total_duration_after_hires  # new entrants add 0 duration
        self._avg_duration = (total_duration_final / new_unemployed) if new_unemployed > 1e-12 else 0.0
        
        # 6) Commit state and diagnostics -------------------------------------
        self.unemployed_labour = new_unemployed
        self.U = self.unemployed_labour
        self.unemployment_rate = new_unemployed / current_labour if current_labour > 0 else 0.0
        self.labour_available = max(0.0, current_labour - new_unemployed)
        
        return {
            "freed_total": freed_total,
            "displacement_frac": displacement_frac,
            "displaced": displaced,
            "redeployed": redeployed,
            "hires_from_unemployed": hires_from_unemployed,
            "unemployed_labour": self.unemployed_labour,
            "unemployment_rate": self.unemployment_rate,
            "labour_available": self.labour_available,
        }


def _sector_freed(prev: np.ndarray, curr: np.ndarray) -> float:
    """Vectorised helper: labour freed in a single sector for one step."""
    # Positive values → labour no longer required; negative values ignored.
    delta = np.maximum(0.0, prev - curr)
    return float(delta.sum())


def compute_freed_labour_by_sector(
    prev_state: Dict[str, np.ndarray],
    curr_state: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], float]:
    """Compute freed labour for all sectors between two consecutive steps.
    
    The state dictionaries must map the sector identifiers 'G', 'H', 'S' to
    task-level labour-input vectors including the dummy compute task at index 0.
    
    Returns
    -------
    Tuple[Dict[str, float], float]
        A pair (freed_by_sector, freed_total) where
        - freed_by_sector: dict with per-sector freed labour counts
        - freed_total: float with economy-wide freed labour
    """
    freed_by_sec: Dict[str, float] = {}
    
    total = 0.0
    for s in ("G", "H", "S"):
        if s in prev_state and s in curr_state:
            freed = _sector_freed(prev_state[s], curr_state[s])
        else:
            freed = 0.0
        freed_by_sec[s] = freed
        total += freed
    
    return freed_by_sec, total 