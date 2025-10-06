import numpy as np
import inspect
import matplotlib.pyplot as plt
import pandas as pd
import math
import matplotlib.ticker as _mticker
import os
import sys
import plotly.graph_objects as go  # type: ignore  # Added for interactive overlay plots
# NEW: import compute-space schedule and runtime requirement modules
try:
  _PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
  _NEW_MODEL_DIR = os.path.join(_PROJECT_ROOT, 'new_model')
  if _NEW_MODEL_DIR not in sys.path:
    sys.path.append(_NEW_MODEL_DIR)
  import horizons as hz_sched
  import runtime as rt_sched
except Exception as _e:
  hz_sched = None
  rt_sched = None
  print(f"[new_model] Warning: failed to import horizons/runtime: {_e}")
from .energy import (
  EnergyPriceModel,
  energy_per_flop_joule,
  largest_run_energy_kwh,
  runtime_energy_kwh,
  electricity_cost_real,
)
from .optimization import (
  solve_allocation,
  ces_production_function,
  nested_ces_production_function,
  adjust_task_weights,
  compute_shares,
)
from .replicator import replicator_step
from .logit_allocation import (
  initialize_logits_from_fractions,
  apply_growth_rates_and_nudges,
  compute_marginal_returns,
  logits_to_fractions,
  objective_function,
)

from . import utils
from .utils import get_option, get_parameter_table, init_cli_arguments, handle_cli_arguments
from .legacy_unemployment import (
  LegacyUnemploymentParams,
  LegacyUnemploymentModel,
)
from .legacy_unemployment import compute_freed_labour_by_sector, second_pass_reallocate

# TODO Temporary really hacky way to handle the state (as a middle step in the transition to the final code)
class StateDef:
  pass

class VarDef:
  def __init__(self, shape, dtype = float):
    self.shape = shape
    self.dtype = dtype

class SimulateTakeOff():
  """ Class to run a simulation of how automation and the economy
      will feed into each other.

      The basic idea:
        - We update the SotA in hardware and software based on last years' rnd production
        - We update production factors given reinvesment: capital, labour and compute
        - We allocate those between AI training, production, hardware RnD and software RnD
        - We check which tasks can be automated given the training budget
        - We use a CES production function to estimate goods production
        - We use a CES production function to estimate rnd production
  """
  def __init__(self,

      # Automation thesholds
      full_automation_requirements_training,
      flop_gap_training,
      goods_vs_rnd_requirements_training,

      full_automation_requirements_runtime,
      flop_gap_runtime,
      goods_vs_rnd_requirements_runtime,

      runtime_training_tradeoff,
      runtime_training_max_tradeoff,

      # Production
      labour_substitution_goods,
      labour_substitution_rnd,
      capital_substitution_goods,
      capital_substitution_rnd,
      research_experiments_substitution_software,
      compute_software_rnd_experiments_efficiency,

      # R&D parameters
      hardware_returns,
      software_returns,
      hardware_performance_ceiling,
      software_ceiling,
      rnd_parallelization_penalty,
      hardware_delay,

      frac_capital_hardware_rnd_ceiling,
      frac_labour_hardware_rnd_ceiling,
      frac_compute_hardware_rnd_ceiling,

      frac_labour_software_rnd_ceiling,
      frac_compute_software_rnd_ceiling,

      frac_gwp_compute_ceiling,
      frac_compute_training_ceiling,

      # Initial values
      initial_frac_capital_hardware_rnd,
      initial_frac_labour_hardware_rnd,
      initial_frac_compute_hardware_rnd,

      initial_frac_labour_software_rnd,
      initial_frac_compute_software_rnd,

      initial_biggest_training_run,
      ratio_initial_to_cumulative_input_hardware_rnd,
      ratio_initial_to_cumulative_input_software_rnd,
      initial_hardware_production,
      ratio_hardware_to_initial_hardware_production,
      initial_buyable_hardware_performance,
      initial_gwp,
      initial_population,
      
      initial_cognitive_share_goods,
      initial_cognitive_share_hardware_rnd,
      initial_experiment_share_software_rnd,
      initial_compute_share_goods,
      initial_compute_share_rnd,

      # Other
      initial_capital_growth,
      labour_growth,
      tfp_growth,
      compute_depreciation,
      money_cap_training_before_wakeup,

      # Fractional inputs (optional with defaults for replicator framework)
      frac_capital_hardware_rnd_growth = 0,
      frac_labour_hardware_rnd_growth = 0,
      frac_compute_hardware_rnd_growth = 0,

      frac_labour_software_rnd_growth = 0,
      frac_compute_software_rnd_growth = 0,

      frac_gwp_compute_growth = 0,
      frac_compute_training_growth = 0,

      frac_capital_hardware_rnd_growth_rampup = 0,
      frac_labour_hardware_rnd_growth_rampup = 0,
      frac_compute_hardware_rnd_growth_rampup = 0,

      frac_labour_software_rnd_growth_rampup = 0,
      frac_compute_software_rnd_growth_rampup = 0,

      frac_gwp_compute_growth_rampup = 0,
      frac_compute_training_growth_rampup = 0,

      # Gap steepness (each how many OOM the requirements distribution jumps)
      training_requirements_steepness = 0,
      runtime_requirements_steepness = 0,

      rampup_trigger = 0,

      # Simulation resolution
      t_start = None,
      t_end = None,
      t_step = None, # Time between steps in years

      dynamic_t_end = False,
      t_end_max = None, # If dynamic_t_end is True, the simulation won't continue past this year
      t_end_min = None, # If dynamic_t_end is True, the simulation won't stop before this year

      compute_shares = True,

      disable_automation = None,

      # Metadata
      title = None,

      n_labour_tasks = 1000,

      # Metadata / feature flags
      runtime_training_tradeoff_enabled = True,
      rampup_enabled = True,

      # Fractional inputs cooldown growth rates
      frac_capital_hardware_rnd_growth_cooldown = 0,
      frac_labour_hardware_rnd_growth_cooldown = 0,
      frac_compute_hardware_rnd_growth_cooldown = 0,

      frac_labour_software_rnd_growth_cooldown = 0,
      frac_compute_software_rnd_growth_cooldown = 0,

      frac_gwp_compute_growth_cooldown = -0.05,
      frac_compute_training_growth_cooldown = -0.25,

      # Cool-down trigger parameters
      cooldown_threshold = 0.6,
      cooldown_window = 2,
      cooldown_enabled = True,

      # --- NEW ---
      allocation_rule = 'replicator',  # 'replicator', 'legacy', or 'logit_growth'
      # --- NEW: cooldown parameters ---
      cooldown_payoff_scale = 0.5,
      cooldown_goods_boost = 0.0,
      
      # --- NEW: replicator dynamics parameters ---
      kappa_hardware = 0.1,
      kappa_labour = 0.1,
      kappa_compute = 0.3,
      # Stability clamp for payoff deltas in replicator step
      pi_clip = 5.0,
      
      # --- NEW: logit_growth allocation parameters ---
      # Objective function tradeoff
      lambda_unemployment_objective = 1.0,  # Weight on unemployment term in objective
      use_perturbation_returns = True,  # Use full perturbation method (slower but accurate)
      # Base growth rates (yearly multipliers)
      base_growth_frac_gwp_compute = 1.5,
      base_growth_frac_compute_training = 4.5,
      base_growth_frac_compute_software_rnd = 3.0,
      base_growth_frac_compute_hardware_rnd = 1.2,
      base_growth_frac_compute_experiments = 2.0,
      base_growth_frac_labour_software_rnd = 2.5,
      base_growth_frac_labour_hardware_rnd = 1.3,
      base_growth_frac_capital_hardware_rnd = 1.3,
      # Max yearly changes (as multipliers: +X% means 1+X)
      max_change_frac_gwp_compute = {'pos': 1.30, 'neg': 0.70},
      max_change_frac_compute_training = {'pos': 1.30, 'neg': 0.80},
      max_change_frac_compute_software_rnd = {'pos': 3.00, 'neg': 0.70},
      max_change_frac_compute_hardware_rnd = {'pos': 1.20, 'neg': 0.90},
      max_change_frac_compute_experiments = {'pos': 1.40, 'neg': 0.75},
      max_change_frac_labour_software_rnd = {'pos': 1.30, 'neg': 0.70},
      max_change_frac_labour_hardware_rnd = {'pos': 1.25, 'neg': 0.75},
      max_change_frac_capital_hardware_rnd = {'pos': 1.50, 'neg': 0.70},
      
      # --- NEW: data add-on parameters ---
      data_addon_enabled = True,
      # Chinchilla scaling law parameters
      chinchilla_a = 1.0,                    # Loss coefficient for model size
      chinchilla_b = 1.0,                    # Loss coefficient for data size
      chinchilla_alpha = 0.34,               # Exponent for model size in loss
      chinchilla_beta = 0.28,                # Exponent for data size in loss  
      chinchilla_compute_const = 6.0,        # Compute constant (6ND)
      
      # Data sources and costs
      d_net = 5.1e14,                        # Stock of scrappable web text (tokens)
      initial_data_stock = 3.0e13,           # Initial curated tokens already in hand
      lambda_net = 1.2e14,                   # Web-scrape bandwidth (tokens/year)
      kappa_0 = 1e-9,                        # Base compute cost per token (FLOP/token)
      kappa_1 = 1e-6,                        # Post-internet synthetic cost multiplier  
      gamma_data = 0.5,                      # Post-internet cost exponent
      
      # Task-specific data requirements
      phi_lambda = 2.0,                      # Exponential phi parameter: φ(p) = (1 - e^{-λp}) / (1 - e^{-λ})
      extended_data_model = False,           # If True, split total data σ(p) into web vs synthetic via φ(p)
      phi_mode = 'power',                    # 'power': φ(p)=p^xi; 'exp': φ(p)=(1-e^{-λp})/(1-e^{-λ})
      phi_xi = 1.0,                          # Exponent ξ>0 for φ(p)=p^ξ (when phi_mode='power')
      
      # Data allocation parameters
      initial_frac_compute_data = 0.001,     # Initial fraction of compute for data
      frac_compute_data_ceiling = 0.1,       # Maximum fraction of compute for data
      initial_frac_compute_experiments = 0.10,  # Initial fraction of compute for experiments
      frac_compute_experiments_ceiling = 0.30,   # Max fraction of compute for experiments
      frac_compute_data_growth = 0,          # Growth rate for data fraction (legacy)
      frac_compute_data_growth_rampup = 0,   # Ramp-up growth rate for data fraction (legacy)
      frac_compute_data_growth_cooldown = -0.1,  # Cool-down growth rate for data fraction (legacy)
      
      # Shocks module – pass a CSV path or a list[dict]
      shocks = None,
      
      # Plot customization
      t_cap = None,
      t_cap_overlays = 2032,  # General cap for all overlay plots that overrides individual t_cap values
      
      # --- NEW: energy/OPEX parameters ---
      energy_price_csv_path = 'Table_3._Energy_Prices_by_Sector_and_Source.csv',
      energy_price_sector = 'commercial',  # 'commercial' | 'industrial' | 'average'
      energy_price_units = 'real_2024',   # 'real_2024' | 'nominal'
      energy_extrapolate = 'flat',
      pJ_per_flop_2024 = 3.0e-12,         # delivered J/FLOP baseline at ~2024
      energy_scaling_alpha = 1.0,         # exponent linking FLOP/$ to J/FLOP
      landauer_floor_mult = 100.0,        # × Landauer per-bit floor
      landauer_bits_lost = 1,
      landauer_temp_K = 273.0,
      
      # --- NEW: unemployment parameters ---
      unemployment_enabled=False,
      unemployment_params: dict = None,
      unemployment_type: str = 'legacy',  # 'vacancy_matching' or 'legacy'
      unemployment_params_legacy: dict = None,

      # --- NEW: employment adjustment cost parameters (deprecated) ---
      freed_softplus_a: float = 0.0,
      chi_F: float = 0.0,
      chi_D: float = 0.0,
      ):

    if t_start is None: t_start = get_option('t_start', 2022)
    if t_end   is None: t_end   = get_option('t_end',   2100)
    if t_step  is None: t_step  = get_option('t_step',  0.1)

    if disable_automation is None: disable_automation = get_option('disable_automation', False)

    if dynamic_t_end is None: dynamic_t_end = get_option('dynamic_t_end', False)

    if dynamic_t_end:
      # We'll compute it at the end of the simulation
      t_end = None

    # Add all inputs to model parameters
    for item in inspect.signature(SimulateTakeOff).parameters:
      setattr(self, item, eval(item))

    # Checks
    self.check_input_validity()

    # Process input parameters
    self.process_input_parameters()

    # Allocate memory for the simulation state
    self.create_simulation_state()

    # Store allocation rule
    self.allocation_rule = allocation_rule

    # Initialise shocks (empty list when none supplied)
    self.shocks = self._load_shocks(self.shocks)

    # Initialise energy price model
    try:
      csv_path = self.energy_price_csv_path
      if not os.path.isabs(csv_path):
        # Resolve relative to workspace/project root if needed
        csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', self.energy_price_csv_path))
      self._energy_prices = EnergyPriceModel(
        csv_path=csv_path,
        sector=self.energy_price_sector,
        units=self.energy_price_units,
        extrapolate=self.energy_extrapolate,
      )
    except Exception as e:
      print(f"[energy] Warning: failed to init price model: {e}")
      self._energy_prices = None

    # --- NEW ---
    # Initialise the labour market model (if enabled)
    self.unemployment_enabled = unemployment_enabled
    self.unemployment_type = 'legacy'
    
    if self.unemployment_enabled:
      if unemployment_params is None:
        unemployment_params = {}
      # Use legacy unemployment model only
      if hasattr(self, 'unemployment_params_legacy') and self.unemployment_params_legacy is not None:
        legacy_params = LegacyUnemploymentParams(**self.unemployment_params_legacy)
      else:
        legacy_param_names = {
          'redeployment_rate', 'job_finding_base_rate', 'scarring_lambda',
          'displacement_k', 'displacement_mid', 'second_pass_enabled',
          'lambda_U'
        }
        legacy_params_dict = {k: v for k, v in unemployment_params.items() if k in legacy_param_names}
        legacy_params = LegacyUnemploymentParams(**legacy_params_dict)
      self.labour_market = LegacyUnemploymentModel(legacy_params, self.t_step)
    else:
      self.labour_market = None

    print(f"Unemployment enabled in __init__: {self.unemployment_enabled} (type: {self.unemployment_type})")

  def check_input_validity(self):
    assert self.flop_gap_training >= 1
    assert self.flop_gap_runtime >= 1

    assert self.hardware_delay >= 0

    assert self.dynamic_t_end or self.t_start < self.t_end
    assert self.t_step > 0

    assert type(self.n_labour_tasks) is int, "n_labour_tasks must be an integer"
    assert self.n_labour_tasks > 0, "n_labour_tasks must be positive"

    # Check that the ceilings are compatible
    assert self.frac_labour_hardware_rnd_ceiling + self.frac_labour_software_rnd_ceiling < 1
    assert self.frac_compute_hardware_rnd_ceiling + self.frac_compute_software_rnd_ceiling \
         + self.frac_compute_training_ceiling + getattr(self, 'frac_compute_data_ceiling', 0.1) < 1

  def process_input_parameters(self):
    # Labour tasks
    self.n_labour_tasks_goods = self.n_labour_tasks
    self.n_labour_tasks_rnd = self.n_labour_tasks

    # Process training and runtime flops
    self.process_automation_costs()

    # Process data requirements using Chinchilla scaling laws
    if getattr(self, 'data_addon_enabled', True):
      self.process_data_requirements()

    # Define initial quantities
    self.initial_software = 1
    self.initial_tfp_goods = 1
    self.initial_tfp_rnd = 1
    self.investment_rate = 0.2
    self.initial_hardware = \
      self.initial_hardware_production \
      * self.ratio_hardware_to_initial_hardware_production

    # Set the initial R&D inputs to roughly match their real values
    # (note that the simulation doesn't care about these values; we could set
    # both of these to 1 and there would be no changes in the dynamics of the model)
    frac_gwp_hardware_rnd_2020 = 0.2e-2
    frac_gwp_software_rnd_2020 = 0.02e-2
    self.initial_rnd_input_hardware = self.initial_gwp * frac_gwp_hardware_rnd_2020
    self.initial_rnd_input_software = self.initial_gwp * frac_gwp_software_rnd_2020

    # Economy shares
    self.initial_capital_share_goods = 1 - self.initial_cognitive_share_goods
    self.initial_capital_share_hardware_rnd = 1 - self.initial_cognitive_share_hardware_rnd
    self.initial_cognitive_share_software_rnd = 1 - self.initial_experiment_share_software_rnd

    self.initial_compute_share_goods = \
      self.initial_compute_share_goods \
      * self.initial_cognitive_share_goods # TERRIBLE HACK
    self.initial_compute_share_hardware_rnd = \
      self.initial_compute_share_rnd \
      * self.initial_cognitive_share_hardware_rnd # TERRIBLE HACK
    self.initial_compute_share_software_rnd = \
      self.initial_compute_share_rnd \
      * self.initial_cognitive_share_software_rnd # TERRIBLE HACK

    self.initial_labour_share_goods = \
      self.initial_cognitive_share_goods - self.initial_compute_share_goods
    self.initial_labour_share_hardware_rnd = \
      self.initial_cognitive_share_hardware_rnd - self.initial_compute_share_hardware_rnd
    self.initial_labour_share_software_rnd = \
      self.initial_cognitive_share_software_rnd - self.initial_compute_share_software_rnd


    # Returns to hardware and software need to be adjusted
    # by the paralellization penalty
    self.hardware_returns = \
      self.hardware_returns / self.rnd_parallelization_penalty
    self.software_returns = \
      self.software_returns / self.rnd_parallelization_penalty

    # To make the parallel penalty equivalent to the original model we need
    # to adjust the outer R&D substitution parameter
    self.capital_substitution_rnd *= self.rnd_parallelization_penalty

    # Hardware delay is adjusted by timestep
    self.hardware_delay_idx = round(self.hardware_delay / self.t_step)

    # Deactivate runtime training tradeoff
    if self.runtime_training_tradeoff <= 0 or np.isnan(self.runtime_training_tradeoff):
      self.runtime_training_tradeoff = None
      self.runtime_training_max_tradeoff = None

  def process_automation_costs(self):
    """ Initialize the training and runtime flops for goods and rnd
    """

    seconds_per_year = 60*60*24*365

    # Define requirements and gap for goods and R&D
    self.full_automation_training_flops_goods = self.full_automation_requirements_training
    self.full_automation_runtime_flops_goods = self.full_automation_requirements_runtime * seconds_per_year

    self.full_automation_training_flops_rnd = \
      self.full_automation_requirements_training / self.goods_vs_rnd_requirements_training
    self.full_automation_runtime_flops_rnd = \
      self.full_automation_requirements_runtime * seconds_per_year / self.goods_vs_rnd_requirements_runtime

    self.automation_training_flop_gap_goods = self.flop_gap_training
    self.automation_training_flop_gap_rnd = self.flop_gap_training

    self.automation_runtime_flop_gap_goods = self.flop_gap_runtime
    self.automation_runtime_flop_gap_rnd = self.flop_gap_runtime

    # NEW: Use compute-space schedule from new_model (horizons/runtime) if available
    if (hz_sched is not None) and (rt_sched is not None):
      # Build percentile grids (exclude the initial compute-only slot; added later)
      print("Using new module")
      n_g = int(self.n_labour_tasks_goods)
      n_r = int(self.n_labour_tasks_rnd)
      p_grid_g = np.linspace(0.0, 1.0, n_g)
      p_grid_r = np.linspace(0.0, 1.0, n_r)

      # Goods tails: base (unscaled) requirements
      tau_g_base = np.asarray([rt_sched.tau_of_percentile(float(p)) for p in p_grid_g], dtype=float)
      iota_g_base_per_s = np.asarray([rt_sched.iota_of_percentile(float(p)) for p in p_grid_g], dtype=float)

      # R&D tails: RD-specific defaults
      tau_r_base = np.asarray([rt_sched.tau_of_percentile_RD(float(p)) for p in p_grid_r], dtype=float)
      iota_r_base_per_s = np.asarray([rt_sched.iota_of_percentile_RD(float(p)) for p in p_grid_r], dtype=float)

      # Scale to match caller-provided full-automation anchors (preserve top values)
      eps = 1e-12
      s_tau_g = (self.full_automation_training_flops_goods / max(tau_g_base[-1], eps)) if tau_g_base.size > 0 else 1.0
      s_tau_r = (self.full_automation_training_flops_rnd  / max(tau_r_base[-1], eps)) if tau_r_base.size > 0 else 1.0

      s_rt_g = (self.full_automation_runtime_flops_goods / max(iota_g_base_per_s[-1] * seconds_per_year, eps)) if iota_g_base_per_s.size > 0 else 1.0
      s_rt_r = (self.full_automation_runtime_flops_rnd  / max(iota_r_base_per_s[-1] * seconds_per_year, eps)) if iota_r_base_per_s.size > 0 else 1.0

      # Apply scaling and unit conversion
      req_train_g = np.maximum(1.0, tau_g_base * s_tau_g)
      req_train_r = np.maximum(1.0, tau_r_base * s_tau_r)

      req_rt_g = np.maximum(1.0, iota_g_base_per_s * seconds_per_year * s_rt_g)
      req_rt_r = np.maximum(1.0, iota_r_base_per_s * seconds_per_year * s_rt_r)

      # Enforce monotonicity (non-decreasing)
      req_train_g = np.maximum.accumulate(req_train_g)
      req_train_r = np.maximum.accumulate(req_train_r)
      req_rt_g    = np.maximum.accumulate(req_rt_g)
      req_rt_r    = np.maximum.accumulate(req_rt_r)

      # Optional steepness shaping to preserve legacy control knobs
      if getattr(self, 'training_requirements_steepness', 0) != 0:
        req_train_g = SimulateTakeOff.add_steepness(
          self.full_automation_training_flops_goods,
          self.automation_training_flop_gap_goods,
          req_train_g,
          self.training_requirements_steepness,
        )
        req_train_r = SimulateTakeOff.add_steepness(
          self.full_automation_training_flops_rnd,
          self.automation_training_flop_gap_rnd,
          req_train_r,
          self.training_requirements_steepness,
        )

      if getattr(self, 'runtime_requirements_steepness', 0) != 0:
        req_rt_g = SimulateTakeOff.add_steepness(
          self.full_automation_runtime_flops_goods,
          self.automation_runtime_flop_gap_goods,
          req_rt_g,
          self.runtime_requirements_steepness,
        )
        req_rt_r = SimulateTakeOff.add_steepness(
          self.full_automation_runtime_flops_rnd,
          self.automation_runtime_flop_gap_rnd,
          req_rt_r,
          self.runtime_requirements_steepness,
        )

      # Insert the initial compute-only task baseline
      self.automation_training_flops_goods = np.insert(req_train_g, 0, 1.0)
      self.automation_runtime_flops_goods  = np.insert(req_rt_g,    0, 1.0)
      self.automation_training_flops_rnd   = np.insert(req_train_r, 0, 1.0)
      self.automation_runtime_flops_rnd    = np.insert(req_rt_r,    0, 1.0)

      # Monotonicity validation (mirrors legacy checks)
      if np.any(np.diff(self.automation_training_flops_goods) < 0.) \
      or np.any(np.diff(self.automation_runtime_flops_goods) < 0.) \
      or np.any(np.diff(self.automation_training_flops_rnd) < 0.) \
      or np.any(np.diff(self.automation_runtime_flops_rnd) < 0.):
        raise ValueError("Assumption not met: the automation costs must be monotonically increasing.")

      return

    # Define distribution of requirements
    self.automation_training_flops_goods = \
      SimulateTakeOff.quantiles_from_gap(
          self.full_automation_training_flops_goods,
          self.automation_training_flop_gap_goods,
          )
    self.automation_runtime_flops_goods = \
      SimulateTakeOff.quantiles_from_gap(
          self.full_automation_runtime_flops_goods,
          self.automation_runtime_flop_gap_goods,
          )
    self.automation_training_flops_rnd = \
      SimulateTakeOff.quantiles_from_gap(
          self.full_automation_training_flops_rnd,
          self.automation_training_flop_gap_rnd,
          )
    self.automation_runtime_flops_rnd = \
      SimulateTakeOff.quantiles_from_gap(
          self.full_automation_runtime_flops_rnd,
          self.automation_runtime_flop_gap_rnd,
          )

    self.automation_training_flops_goods =\
      SimulateTakeOff.process_quantiles(self.automation_training_flops_goods,
                                        self.n_labour_tasks_goods)

    self.automation_runtime_flops_goods =\
      SimulateTakeOff.process_quantiles(self.automation_runtime_flops_goods,
                                        self.n_labour_tasks_goods)

    self.automation_training_flops_rnd =\
      SimulateTakeOff.process_quantiles(self.automation_training_flops_rnd,
                                        self.n_labour_tasks_rnd)

    self.automation_runtime_flops_rnd =\
      SimulateTakeOff.process_quantiles(self.automation_runtime_flops_rnd,
                                        self.n_labour_tasks_rnd)

    self.automation_training_flops_goods =\
      SimulateTakeOff.add_steepness(
          self.full_automation_training_flops_goods,
          self.automation_training_flop_gap_goods,
          self.automation_training_flops_goods,
          self.training_requirements_steepness)

    self.automation_runtime_flops_goods =\
      SimulateTakeOff.add_steepness(
          self.full_automation_runtime_flops_goods,
          self.automation_runtime_flop_gap_goods,
          self.automation_runtime_flops_goods,
          self.runtime_requirements_steepness)

    self.automation_training_flops_rnd =\
      SimulateTakeOff.add_steepness(
          self.full_automation_training_flops_rnd,
          self.automation_training_flop_gap_rnd,
          self.automation_training_flops_rnd,
          self.training_requirements_steepness)

    self.automation_runtime_flops_rnd =\
      SimulateTakeOff.add_steepness(
          self.full_automation_runtime_flops_rnd,
          self.automation_runtime_flop_gap_rnd,
          self.automation_runtime_flops_rnd,
          self.runtime_requirements_steepness)

    # The first task is always automatable
    self.automation_training_flops_goods = \
      np.insert(self.automation_training_flops_goods, 0, 1.0)
    self.automation_runtime_flops_goods = \
      np.insert(self.automation_runtime_flops_goods, 0, 1.0)
    self.automation_training_flops_rnd = \
      np.insert(self.automation_training_flops_rnd, 0, 1.0)
    self.automation_runtime_flops_rnd = \
      np.insert(self.automation_runtime_flops_rnd, 0, 1.0)

    # Check that the automation costs are monotonic
    if np.any(np.diff(self.automation_training_flops_goods) < 0.) \
    or np.any(np.diff(self.automation_runtime_flops_goods) < 0.) \
    or np.any(np.diff(self.automation_training_flops_rnd) < 0.) \
    or np.any(np.diff(self.automation_runtime_flops_rnd) < 0.):
      raise ValueError("Assumption not met: the automation costs must be monotonically increasing.")

  def process_data_requirements(self):
    from .data_model import process_data_requirements as _proc
    return _proc(self)

  ##############################################################################

  def create_simulation_state(self):
    # Create dynamic empty vectors to hold the results of the simulation

    self.state_def = StateDef()

    self.state_def.timesteps = self.state_var()

    self.create_simulation_state_investment()
    self.create_simulation_state_automation()
    self.create_simulation_state_production()

    # Freed labour diagnostics
    self.state_def.freed_total = self.state_var()
    self.state_def.freed_G = self.state_var()
    self.state_def.freed_H = self.state_var()
    self.state_def.freed_S = self.state_var()
    self.state_def.freed_T = self.state_var()
    # Displacement fraction (from labour market step)
    self.state_def.disp_frac = self.state_var()

    self.process_state()

  def create_simulation_state_investment(self):

    self.create_simulation_state_rnd()
    self.create_simulation_state_total_input()
    self.create_simulation_state_fractional_inputs()

  def create_simulation_state_rnd(self):
    # Hardware RnD
    self.state_def.cumulative_rnd_input_hardware = self.state_var()
    self.state_def.hardware_performance = self.state_var()

    # Software RnD
    self.state_def.cumulative_rnd_input_software = self.state_var()
    self.state_def.software = self.state_var()

  def create_simulation_state_fractional_inputs(self):

    self.state_def.rampup = self.state_var(dtype=bool)
    self.rampup_start = None
    self.rampup_mid = None
    self.cooldown_start = None  # first timestep entering cooldown

    # Goods vs compute investment split
    self.state_def.frac_gwp_compute = self.state_var()

    # Total R&D fractional inputs
    self.state_def.frac_capital_hardware_rnd = self.state_var()
    self.state_def.frac_labour_hardware_rnd = self.state_var()
    self.state_def.frac_compute_hardware_rnd = self.state_var()

    self.state_def.frac_labour_software_rnd = self.state_var()
    self.state_def.frac_compute_software_rnd = self.state_var()
    self.state_def.frac_compute_experiments = self.state_var()

    # Training compute
    self.state_def.frac_compute_training = self.state_var()

    # Data compute
    self.state_def.frac_compute_data = self.state_var()

    # Goods production fractional inputs
    self.state_def.frac_capital_goods = self.state_var()
    self.state_def.frac_labour_goods = self.state_var()
    self.state_def.frac_compute_goods = self.state_var()

    # Cool-down phase indicator (mirrors ramp-up but for slow automation periods)
    self.state_def.cooldown = self.state_var(dtype=bool)
    
    # ROI tracking for year-on-year cooldown
    self.state_def.roi_ai_yearly = self.state_var()
    self.state_def.roi_below_years = self.state_var(dtype=int)
    
    # Logits for logit_growth allocation rule (stored as dicts, not arrays)
    # These will be initialized in allocate_fractional_inputs when allocation_rule == 'logit_growth'
    self.logits = None

  def create_simulation_state_total_input(self):
    self.state_def.capital = self.state_var()
    self.state_def.labour = self.state_var()
    self.state_def.compute_investment = self.state_var()
    self.state_def.hardware = self.state_var()
    self.state_def.compute = self.state_var()

    self.state_def.tfp_goods = self.state_var()
    self.state_def.tfp_rnd = self.state_var()
    self.state_def.money_spent_training = self.state_var()

    # --- OPEX / energy tracking ---
    self.state_def.electricity_price_per_kwh = self.state_var()
    self.state_def.energy_per_flop_joule = self.state_var()
    self.state_def.largest_training_energy_kwh = self.state_var()
    self.state_def.largest_training_electricity_cost_real = self.state_var()
    self.state_def.runtime_energy_kwh = self.state_var()
    self.state_def.runtime_electricity_cost_real = self.state_var()

    # --- Data stocks ---
    self.state_def.data_web = self.state_var()
    self.state_def.data_synthetic = self.state_var()
    self.state_def.data_total = self.state_var()
    self.state_def.compute_data = self.state_var()

    # --- Unemployment state ---
    self.state_def.U = self.state_var()
    self.state_def.V = self.state_var()

    # --- Algorithmic trend diagnostics (annual) ---
    self.state_def.software_annual_multiplier = self.state_var()
    self.state_def.compute_requirement_divide_per_year = self.state_var()

  def create_simulation_state_automation(self):
    self.state_def.biggest_training_run = self.state_var()
    self.state_def.automatable_tasks_goods_no_tradeoff = self.state_var(dtype=int)
    self.state_def.automatable_tasks_rnd_no_tradeoff = self.state_var(dtype=int)
    self.state_def.automatable_tasks_goods = self.state_var(dtype=int)
    self.state_def.automatable_tasks_rnd = self.state_var(dtype=int)
    self.state_def.frac_automatable_tasks = self.state_var()
    self.state_def.frac_automatable_tasks_goods_no_tradeoff = self.state_var()
    self.state_def.frac_automatable_tasks_rnd_no_tradeoff = self.state_var()
    self.state_def.frac_automatable_tasks_goods = self.state_var()
    self.state_def.frac_automatable_tasks_rnd = self.state_var()
    self.state_def.task_compute_to_labour_ratio_goods = self.state_var((self.n_labour_tasks_goods+1,))
    self.state_def.task_compute_to_labour_ratio_rnd = self.state_var((self.n_labour_tasks_rnd+1,))
    self.agi_year = None
    self.sub_agi_year = None

  def create_simulation_state_production(self):
    # Goods production
    self.state_def.capital_goods = self.state_var()
    self.state_def.labour_goods = self.state_var()
    self.state_def.compute_goods = self.state_var()

    self.state_def.labour_task_input_goods = self.state_var((self.n_labour_tasks_goods+1,))
    self.state_def.compute_task_input_goods = self.state_var((self.n_labour_tasks_goods+1,))
    self.state_def.task_input_goods = self.state_var((self.n_labour_tasks_goods+1,))

    self.state_def.frac_tasks_automated_goods = self.state_var()

    self.state_def.automation_multiplier_goods = self.state_var()
    self.state_def.gwp = self.state_var()

    self.state_def.capital_share_goods = self.state_var()
    self.state_def.cognitive_share_goods = self.state_var()
    self.state_def.labour_share_goods = self.state_var()
    self.state_def.compute_share_goods = self.state_var()

    # Hardware RnD production
    self.state_def.capital_hardware_rnd = self.state_var()
    self.state_def.labour_hardware_rnd = self.state_var()
    self.state_def.compute_hardware_rnd = self.state_var()

    self.state_def.labour_task_input_hardware_rnd = self.state_var((self.n_labour_tasks_rnd + 1,))
    self.state_def.compute_task_input_hardware_rnd = self.state_var((self.n_labour_tasks_rnd + 1,))
    self.state_def.task_input_hardware_rnd = self.state_var((self.n_labour_tasks_rnd + 1,))

    self.state_def.frac_tasks_automated_rnd = self.state_var()
    self.state_def.rnd_input_hardware = self.state_var()
    self.state_def.automation_multiplier_rnd = self.state_var()

    self.state_def.capital_share_hardware_rnd = self.state_var()
    self.state_def.cognitive_share_hardware_rnd = self.state_var()
    self.state_def.labour_share_hardware_rnd = self.state_var()
    self.state_def.compute_share_hardware_rnd = self.state_var()

    self.state_def.experiment_share_software_rnd = self.state_var()
    self.state_def.cognitive_share_software_rnd = self.state_var()
    self.state_def.labour_share_software_rnd = self.state_var()
    self.state_def.compute_share_software_rnd = self.state_var()

    # Software RnD production
    self.state_def.capital_software_rnd = self.state_var()
    self.state_def.labour_software_rnd = self.state_var()
    self.state_def.compute_software_rnd = self.state_var()
    self.state_def.compute_software_rnd_experiments = self.state_var()

    self.state_def.labour_task_input_software_rnd = self.state_var((self.n_labour_tasks_rnd + 1,))
    self.state_def.compute_task_input_software_rnd = self.state_var((self.n_labour_tasks_rnd + 1,))
    self.state_def.task_input_software_rnd = self.state_var((self.n_labour_tasks_rnd + 1,))

    self.state_def.rnd_input_software = self.state_var()

  def state_var(self, item_shape = (), dtype = float):
    return VarDef(shape = item_shape, dtype = dtype)

  def process_state(self):
    self.state_lists = []

    self.state_list_len = 0
    self.actual_state_list_len = int(100/self.t_step)

    for attribute, var_def in self.state_def.__dict__.items():
      if var_def.shape == ():
        l = [var_def.dtype() for i in range(self.actual_state_list_len)]
      else:
        l = [np.zeros(var_def.shape, dtype=var_def.dtype) for i in range(self.actual_state_list_len)]
      self.state_lists.append(l)

      setattr(self, attribute, l)

  def reset_state(self):
    for l in self.state_lists:
      v = l[0]
      for i in range(self.state_list_len):
        l[i] = type(v)() if np.isscalar(v) else np.zeros_like(v)
    self.state_list_len = 0

  def post_process_state(self):
    for attribute in self.state_def.__dict__.keys():
      # Convert the lists into Numpy arrays
      setattr(self, attribute, np.array(getattr(self, attribute)[:self.state_list_len]))

  def tick(self):
    # ensure we have enough space for the arrays

    self.state_list_len += 1

    while self.state_list_len > self.actual_state_list_len:
      size_to_add = self.actual_state_list_len
      self.actual_state_list_len += size_to_add

      for l in self.state_lists:
        v = l[0]
        l += [type(v)() if np.isscalar(v) else np.zeros_like(v) for x in range(size_to_add)]

  ########################################################################

  def run_simulation(self):
    print("Starting simulation...")
    # Treat NumPy's floating-point warnings as exceptions
    with np.errstate(invalid = 'raise'):
      self.reset_state()

      try:
        t_idx = 0
        while self.continue_simulation(t_idx):
          t_year = self.index_to_time(t_idx)

          self.tick()

          self.timesteps[t_idx] = t_year
          self.t_idx = t_idx
          if t_idx == 0:
            self.initialize_inputs()
          else:
            self.reinvest_output_in_inputs(t_idx)
          # Apply any shocks scheduled for this simulation year
          self.apply_shocks(t_idx)
          self.automate_tasks(t_idx)
          self.production(t_idx)
          self.update_energy_accounts(t_idx)

          # --- UNEMPLOYMENT SHOCK (optional second-pass) --------------------
          if self.unemployment_enabled and t_idx > 0:
            # 1. Tally freed labour from the first pass
            prev_labour_state = {
              'G': self.labour_task_input_goods[t_idx-1],
              'H': self.labour_task_input_hardware_rnd[t_idx-1],
              'S': self.labour_task_input_software_rnd[t_idx-1],
              'T': np.zeros_like(self.labour_task_input_goods[t_idx-1]), # No labour in training
            }
            curr_labour_state = {
              'G': self.labour_task_input_goods[t_idx],
              'H': self.labour_task_input_hardware_rnd[t_idx],
              'S': self.labour_task_input_software_rnd[t_idx],
              'T': np.zeros_like(self.labour_task_input_goods[t_idx]), # No labour in training
            }

            freed_by_sec, freed_total = compute_freed_labour_by_sector(prev_labour_state, curr_labour_state, getattr(self, 'freed_softplus_a', 0.0))
            # Store freed labour diagnostics for this step
            self.freed_total[t_idx] = freed_total
            self.freed_G[t_idx] = freed_by_sec.get('G', 0.0)
            self.freed_H[t_idx] = freed_by_sec.get('H', 0.0)
            self.freed_S[t_idx] = freed_by_sec.get('S', 0.0)
            self.freed_T[t_idx] = freed_by_sec.get('T', 0.0)

            # 2. Compute change in automation %
            delta_auto = self.frac_automatable_tasks[t_idx] - self.frac_automatable_tasks[t_idx-1]

            # 3. Advance the labour market state based on type
            if self.unemployment_type == 'legacy':
              # Calculate GWP growth for legacy model
              gwp_growth = (self.gwp[t_idx] / self.gwp[t_idx-1] - 1.0) if self.gwp[t_idx-1] > 0 else 0.0
              automation_fraction_eff = max(
                float(self.frac_automatable_tasks[t_idx]),
                float(0.5 * (self.frac_tasks_automated_goods[t_idx] + self.frac_tasks_automated_rnd[t_idx]))
              )
              # If both goods and R&D frontiers are fully automatable, treat as full automation
              try:
                if (
                  int(self.automatable_tasks_goods[t_idx]) >= int(self.n_labour_tasks_goods) + 1 and
                  int(self.automatable_tasks_rnd[t_idx])  >= int(self.n_labour_tasks_rnd)  + 1
                ):
                  automation_fraction_eff = 1.0
              except Exception:
                pass
              
              lm_stats = self.labour_market.step(
                freed_total, delta_auto, self.gwp[t_idx], 
                self.labour[t_idx], gwp_growth, automation_fraction_eff
              )
              
              # Store legacy unemployment state variables
              self.U[t_idx] = lm_stats['unemployed_labour']
              self.V[t_idx] = 0.0  # Legacy model doesn't track vacancies
              try:
                self.disp_frac[t_idx] = lm_stats.get('displacement_frac', lm_stats.get('disp_frac', 0.0))
              except Exception:
                pass
              
              # Re-run production with reduced labour supply (second pass)
              second_pass_reallocate(self, self.labour_market, t_idx)

            else:
              # Use vacancy matching model
              lm_stats = self.labour_market.step(freed_total, delta_auto, self.gwp[t_idx])

              # Store market state variables
              self.U[t_idx] = lm_stats['U']
              self.V[t_idx] = lm_stats['V']
              # Store displacement fraction for payoff adjustments
              try:
                self.disp_frac[t_idx] = lm_stats.get('disp_frac', 0.0)
              except Exception:
                pass

              # Re-run production with reduced labour supply (second pass)
              second_pass_reallocate(self, self.labour_market, t_idx)

            # At full automation, prevent labour force from growing beyond employed workers
            if self.unemployment_type == 'legacy':
              try:
                automation_fraction_eff = max(
                  float(self.frac_automatable_tasks[t_idx]),
                  float(0.5 * (self.frac_tasks_automated_goods[t_idx] + self.frac_tasks_automated_rnd[t_idx]))
                )
                # If both goods and R&D frontiers are fully automatable, treat as full automation
                if (
                  int(self.automatable_tasks_goods[t_idx]) >= int(self.n_labour_tasks_goods) + 1 and
                  int(self.automatable_tasks_rnd[t_idx])  >= int(self.n_labour_tasks_rnd)  + 1
                ):
                  automation_fraction_eff = 1.0
                
                if automation_fraction_eff >= 0.9999:
                  # Full automation: cap labour force at employed level for next step
                  employed_now = max(0.0, self.labour[t_idx] - self.U[t_idx])
                  # Set a flag to use this constrained labour next step
                  if not hasattr(self, '_labour_constraint_next'):
                    self._labour_constraint_next = {}
                  self._labour_constraint_next[t_idx + 1] = employed_now
                  
                  if isinstance(getattr(self, 'title', None), str) and self.title.lower() == 'aggressive':
                    print(f"[constraint] t={self.index_to_time(t_idx):.2f} | FULL AUTO: L_next will be {employed_now:.2e}")
                    
              except Exception as e:
                if isinstance(getattr(self, 'title', None), str) and self.title.lower() == 'aggressive':
                  print(f"[constraint] Exception: {e}")

            # Print share of current workforce still employed (aggressive scenario)
            if isinstance(getattr(self, 'title', None), str) and self.title.lower() == 'aggressive':
              workforce_total = self.labour[t_idx] + self.U[t_idx]
              employed_pct = 0.0 if workforce_total <= 0 else 100.0 * self.labour[t_idx] / workforce_total
              print(f"[aggressive] t={self.index_to_time(t_idx):.2f} | employed: {employed_pct:.2f}% of current workforce")

          elif self.unemployment_enabled:
            # On the first step, just initialise the state
            self.U[t_idx] = 0
            self.V[t_idx] = 0

          t_idx += 1

      except FloatingPointError as e:
        self.handle_exception(e)
      finally:
        self.n_timesteps = t_idx
        self.t_end = self.index_to_time(t_idx)

    self.post_process_state()

    # Compute takeoff metrics
    self.compute_metrics()

  def continue_simulation(self, t_idx):
    t_year = self.index_to_time(t_idx)

    # Hard cap: stop at t_cap + 3 if provided
    if hasattr(self, 't_cap') and self.t_cap is not None:
      if t_year >= self.t_cap + 3:
        return False

    if not self.dynamic_t_end:
      # Stop when the caller wants us to stop
      return t_year < self.t_end
    else:
      # Stop when we can compute all metrics
      # TODO I don't like this :(

      # Give us a chance
      if t_idx == 0:
        return True

      # OK, that was enough
      if (self.t_end_max is not None and t_year >= self.t_end_max) or t_idx > 100000:
        return False

      if (self.t_end_min is not None and t_year < self.t_end_min):
        return True

      # Do we have AGI?
      if self.agi_year is None:
        return True

      # Can we already compute the cog_output_multiplier metric?
      if self.automation_multiplier_rnd[t_idx-1] <= 10:
        return True

      # Haven't we automated every task yet? (We'll extend the simulation for a year, in order to be able to compute growth rates)
      one_year_ago_idx = int(math.floor(t_idx - 1/self.t_step))
      if self.frac_tasks_automated_goods[one_year_ago_idx-1] < 1 or self.frac_tasks_automated_rnd[one_year_ago_idx-1] < 1:
        return True

      # Can't we compute the gwp_growth metric?
      if not self.disable_automation:
        delta = int(1 / self.t_step)
        gwp_growth = np.log(np.divide(self.gwp[delta:self.t_idx], self.gwp[:self.t_idx-delta]))
        if np.all(gwp_growth <= 0.05) or np.all(gwp_growth <= 0.20):
          return True

      return False

  def handle_exception(self, e):
    import traceback

    print("An overflow has happened and the simulation has stopped.")
    print(e)
    print(traceback.format_exc(), end = '')

    # Pickle the model for further inspection
    import dill as pickle
    import os

    if not hasattr(SimulateTakeOff, 'dump_count'):
      SimulateTakeOff.dump_count = 0

    cache_dir = os.path.join(get_option('cache_dir'), 'dumps')
    os.makedirs(cache_dir, exist_ok=True)
    self.exception = e
    pickle_file = os.path.join(cache_dir, f'model_{SimulateTakeOff.dump_count}.pickle')
    with open(pickle_file, 'wb') as f:
      pickle.dump(self, f)

    SimulateTakeOff.dump_count = (SimulateTakeOff.dump_count + 1) % 4 # limit the number of pickle files

    print(f"You can find a copy of the model in {pickle_file}")
    print()

  ########################################################################

  # INPUT INITIALIZATION
  def initialize_inputs(self):
    self.initialize_rnd_state()
    self.initialize_total_inputs()
    self.initialize_fractional_inputs()

  def initialize_rnd_state(self):

    ## Hardware

    self.cumulative_rnd_input_hardware[0]  =                \
      self.initial_rnd_input_hardware                       \
      ** self.rnd_parallelization_penalty                   \
      / self.ratio_initial_to_cumulative_input_hardware_rnd \
      / self.rnd_parallelization_penalty

    ## Software
    self.software[0] = self.initial_software

    self.cumulative_rnd_input_software[0]  =                \
      self.initial_rnd_input_software                       \
      ** self.rnd_parallelization_penalty                   \
      / self.ratio_initial_to_cumulative_input_software_rnd \
      / self.rnd_parallelization_penalty

  def initialize_total_inputs(self):
    self.labour[0] = self.initial_population

    # Capital is initialized so that its rate of growth in the first time step
    # matches the gwp rate of growth
    self.capital[0] =\
      self.initial_gwp * self.investment_rate \
      / (np.exp(self.initial_capital_growth)-1)

    self.hardware[0] = self.initial_hardware

    self.compute_investment[0] = \
      self.initial_hardware_production * self.t_step \
      / self.initial_buyable_hardware_performance

    self.compute[0] = self.hardware[0] * self.initial_software

    self.tfp_goods[0] = self.initial_tfp_goods
    self.tfp_rnd[0] = self.initial_tfp_rnd

    self.money_spent_training[0] = \
      self.initial_biggest_training_run / (self.initial_software * self.initial_buyable_hardware_performance)

    # Data stocks initialization
    if getattr(self, 'data_addon_enabled', True):
      self.data_web[0] = min(self.initial_data_stock, self.d_net)
      self.data_synthetic[0] = max(0, self.initial_data_stock - self.d_net)
      self.data_total[0] = self.data_web[0] + self.data_synthetic[0]
      self.compute_data[0] = self.compute[0] * self.frac_compute_data[0]
    else:
      self.data_web[0] = 0.0
      self.data_synthetic[0] = 0.0
      self.data_total[0] = 0.0
      self.frac_compute_data[0] = 0.0
      self.compute_data[0] = 0.0

  def initialize_fractional_inputs(self):

    self.rampup[0] = False

    # Split of gwp between capital and compute
    self.frac_gwp_compute[0] = self.compute_investment[0] / self.initial_gwp / self.t_step

    # R&D fractional inputs
    self.frac_capital_hardware_rnd[0] = self.initial_frac_capital_hardware_rnd
    self.frac_labour_hardware_rnd[0] = self.initial_frac_labour_hardware_rnd
    self.frac_compute_hardware_rnd[0] = self.initial_frac_compute_hardware_rnd

    self.frac_labour_software_rnd[0] = self.initial_frac_labour_software_rnd
    self.frac_compute_software_rnd[0] = self.initial_frac_compute_software_rnd
    self.frac_compute_experiments[0] = getattr(self, 'initial_frac_compute_experiments', 0.10)

    # Training compute is initialized to match initial largest training run
    self.frac_compute_training[0] = self.initial_biggest_training_run / self.compute[0]

    ## Initial compute must be greater than initial training run
    if self.initial_biggest_training_run > self.compute[0]:
      raise ValueError("Initial biggest training run is bigger than available compute")

    # Data compute initialization
    self.frac_compute_data[0] = self.initial_frac_compute_data

    # Goods production fractional inputs
    self.frac_capital_goods[0] = \
      1 - self.frac_capital_hardware_rnd[0]
    self.frac_labour_goods[0] = \
      1 - self.frac_labour_hardware_rnd[0] - self.frac_labour_software_rnd[0]
    self.frac_compute_goods[0] = \
      1 - self.frac_compute_hardware_rnd[0] - self.frac_compute_software_rnd[0] \
        - self.frac_compute_training[0] - self.frac_compute_data[0] - self.frac_compute_experiments[0]

    # Initialize cool-down state
    self.cooldown[0] = False
    
    # Initialize ROI tracking
    self.roi_ai_yearly[0] = np.inf
    self.roi_below_years[0] = 0
    
    # NOTE: The "Current share" column in the allocation table represents
    # real-world 2024 values that the growth dynamics will drive toward over time,
    # NOT the model's initial t=0 calibration. Initial shares are set above based
    # on scenario parameters (initial_biggest_training_run, initial_frac_*, etc.)
    # to match the model's 2022 starting conditions.

  #############################################################################

  # TASK AUTOMATION
  def automate_tasks(self, t_idx):
    # Compute largest training run
    self.biggest_training_run[t_idx] = \
      self.compute[t_idx] * self.frac_compute_training[t_idx]

    # Ensure it never decreases
    if t_idx > 0:
      self.biggest_training_run[t_idx] = max(self.biggest_training_run[t_idx],
                                             self.biggest_training_run[t_idx-1])

    # Update index of automatable tasks from compute constraints
    automatable_from_compute_goods = np.sum(self.automation_training_flops_goods < self.biggest_training_run[t_idx])
    automatable_from_compute_rnd = np.sum(self.automation_training_flops_rnd < self.biggest_training_run[t_idx])
    
    if getattr(self, 'data_addon_enabled', True):
      # Update index of automatable tasks from total data constraints (no web/synthetic split)
      if getattr(self, 'extended_data_model', False):
        # Enforce Σ_W(p) ≤ D_W and Σ_S(p) ≤ D_S separately
        idx_w_g = np.searchsorted(self.cum_data_requirements_goods_web,   self.data_web[t_idx],       side='right')
        idx_s_g = np.searchsorted(self.cum_data_requirements_goods_synth, self.data_synthetic[t_idx], side='right')
        automatable_from_data_goods = min(idx_w_g, idx_s_g)
        idx_w_r = np.searchsorted(self.cum_data_requirements_rnd_web,     self.data_web[t_idx],       side='right')
        idx_s_r = np.searchsorted(self.cum_data_requirements_rnd_synth,   self.data_synthetic[t_idx], side='right')
        automatable_from_data_rnd = min(idx_w_r, idx_s_r)
      else:
        automatable_from_data_goods = np.searchsorted(self.cum_data_requirements_goods, self.data_total[t_idx], side='right')
        automatable_from_data_rnd = np.searchsorted(self.cum_data_requirements_rnd, self.data_total[t_idx], side='right')
      
      # Binding constraint is the minimum of compute and data constraints
      self.automatable_tasks_goods_no_tradeoff[t_idx] = min(automatable_from_compute_goods, automatable_from_data_goods)
      self.automatable_tasks_rnd_no_tradeoff[t_idx] = min(automatable_from_compute_rnd, automatable_from_data_rnd)
    else:
      # Data add-on disabled: compute-only frontier
      self.automatable_tasks_goods_no_tradeoff[t_idx] = automatable_from_compute_goods
      self.automatable_tasks_rnd_no_tradeoff[t_idx] = automatable_from_compute_rnd

    # With runtime-training tradeoff
    automatable_from_compute_goods_tradeoff = \
      np.sum(
          self.automation_training_flops_goods < \
          self.biggest_training_run[t_idx] \
          * (self.runtime_training_max_tradeoff \
          if self.runtime_training_tradeoff is not None \
          else 1.)
      )

    automatable_from_compute_rnd_tradeoff = \
      np.sum(
          self.automation_training_flops_rnd < \
          self.biggest_training_run[t_idx] \
          * (self.runtime_training_max_tradeoff \
          if self.runtime_training_tradeoff is not None \
          else 1.)
      )
      
    if getattr(self, 'data_addon_enabled', True):
      if getattr(self, 'extended_data_model', False):
        idx_w_g = np.searchsorted(self.cum_data_requirements_goods_web,   self.data_web[t_idx],       side='right')
        idx_s_g = np.searchsorted(self.cum_data_requirements_goods_synth, self.data_synthetic[t_idx], side='right')
        automatable_from_data_goods = min(idx_w_g, idx_s_g)
        idx_w_r = np.searchsorted(self.cum_data_requirements_rnd_web,     self.data_web[t_idx],       side='right')
        idx_s_r = np.searchsorted(self.cum_data_requirements_rnd_synth,   self.data_synthetic[t_idx], side='right')
        automatable_from_data_rnd = min(idx_w_r, idx_s_r)
        self.automatable_tasks_goods[t_idx] = min(automatable_from_compute_goods_tradeoff, automatable_from_data_goods)
        self.automatable_tasks_rnd[t_idx]  = min(automatable_from_compute_rnd_tradeoff,    automatable_from_data_rnd)
      else:
        self.automatable_tasks_goods[t_idx] = min(automatable_from_compute_goods_tradeoff, automatable_from_data_goods)
        self.automatable_tasks_rnd[t_idx] = min(automatable_from_compute_rnd_tradeoff, automatable_from_data_rnd)
    else:
      self.automatable_tasks_goods[t_idx] = automatable_from_compute_goods_tradeoff
      self.automatable_tasks_rnd[t_idx] = automatable_from_compute_rnd_tradeoff

    # Update fraction of automated tasks
    self.frac_automatable_tasks_goods_no_tradeoff[t_idx] =  \
      (self.automatable_tasks_goods_no_tradeoff[t_idx] - 1) \
      / self.n_labour_tasks_goods # We dont count the initial compute task

    self.frac_automatable_tasks_rnd_no_tradeoff[t_idx] =  \
      (self.automatable_tasks_rnd_no_tradeoff[t_idx] - 1) \
      / self.n_labour_tasks_rnd # We dont count the initial compute task

    self.frac_automatable_tasks_goods[t_idx] =  \
      (self.automatable_tasks_goods[t_idx] - 1) \
      / self.n_labour_tasks_goods # We dont count the initial compute task

    self.frac_automatable_tasks_rnd[t_idx] =  \
      (self.automatable_tasks_rnd[t_idx] - 1) \
      / self.n_labour_tasks_rnd # We dont count the initial compute task

    self.frac_automatable_tasks[t_idx] = \
      (self.automatable_tasks_goods[t_idx] \
      + self.automatable_tasks_rnd[t_idx] - 2)  \
      / (self.n_labour_tasks_goods
         + self.n_labour_tasks_rnd) # We dont count the initial compute task

    runtime_requirements_goods = SimulateTakeOff.compute_runtime_requirements(
      self.runtime_training_tradeoff,
      self.automation_training_flops_goods,
      self.automation_runtime_flops_goods,
      self.biggest_training_run[t_idx],
    )
    self.task_compute_to_labour_ratio_goods[t_idx] = 1. / runtime_requirements_goods

    runtime_requirements_rnd = SimulateTakeOff.compute_runtime_requirements(
      self.runtime_training_tradeoff,
      self.automation_training_flops_rnd,
      self.automation_runtime_flops_rnd,
      self.biggest_training_run[t_idx],
    )
    self.task_compute_to_labour_ratio_rnd[t_idx] = 1. / runtime_requirements_rnd

  def _kappa_tokens(self, total_data):
    from .data_model import kappa_tokens as _kappa
    return _kappa(self, total_data)

  def _approx_pi_compute_data(self, t_idx):
    from .data_model import approx_pi_compute_data as _pi
    return _pi(self, t_idx)

  @staticmethod
  def compute_runtime_requirements(runtime_training_tradeoff, automation_training_flops, automation_runtime_flops, biggest_training_run):
    with np.errstate(under = 'ignore'):
      # Ignore underflows (we are taking care of them below with np.maximum)
      runtime_requirements = automation_runtime_flops
      if runtime_training_tradeoff is not None:
        safe_run = np.maximum(biggest_training_run, 1e-12)
        runtime_requirements = runtime_requirements * (automation_training_flops/safe_run)**runtime_training_tradeoff
    runtime_requirements = np.maximum(1., runtime_requirements)  # Requirements cannot fall below 1
    return runtime_requirements

  ##############################################################################

  # PRODUCTION
  def production(self, t_idx):
    self.goods_production(t_idx)
    self.hardware_rnd_production(t_idx)
    self.software_rnd_production(t_idx)

  def goods_production(self, t_idx):
    # Compute goods production budgets
    self.capital_goods[t_idx] = self.capital[t_idx] * self.frac_capital_goods[t_idx]
    self.labour_goods[t_idx] = self.labour[t_idx] * self.frac_labour_goods[t_idx]
    self.compute_goods[t_idx] = self.compute[t_idx] * self.frac_compute_goods[t_idx]

    # Initialize task weights to match the initial economy share ratio
    if t_idx == 0:

      no_automation_labour_task_input_goods = np.zeros(self.n_labour_tasks_goods + 1)
      no_automation_labour_task_input_goods[1:] = self.labour_goods[0] / self.n_labour_tasks_goods

      no_automation_compute_task_input_goods = np.zeros(self.n_labour_tasks_goods + 1)
      no_automation_compute_task_input_goods[0] = self.compute_goods[0]

      initial_capital_to_cognitive_share_ratio_goods = \
        self.initial_capital_share_goods / self.initial_cognitive_share_goods
      initial_compute_to_labour_share_ratio_goods = \
        self.initial_compute_share_goods / self.initial_labour_share_goods

      self.capital_task_weights_goods, \
      self.labour_task_weights_goods = \
        SimulateTakeOff.adjust_task_weights(
          self.capital_goods[0],
          no_automation_labour_task_input_goods,
          no_automation_compute_task_input_goods,
          self.task_compute_to_labour_ratio_goods[0][:],
          self.capital_substitution_goods,
          self.labour_substitution_goods,
          initial_capital_to_cognitive_share_ratio_goods,
          initial_compute_to_labour_share_ratio_goods,
        )

    # Compute optimal task allocation
    L_budget = max(1e-12, self.labour_goods[t_idx])
    C_budget = max(1e-12, self.compute_goods[t_idx])
    self.labour_task_input_goods[t_idx][:], \
    self.compute_task_input_goods[t_idx][:] = \
      SimulateTakeOff.solve_allocation(
          L_budget,
          C_budget,
          self.labour_task_weights_goods,
          self.labour_substitution_goods,
          self.task_compute_to_labour_ratio_goods[t_idx],
          max(1, int(self.automatable_tasks_goods[t_idx]))
          )

    self.task_input_goods[t_idx][:] = \
      self.labour_task_input_goods[t_idx][:] + \
      self.task_compute_to_labour_ratio_goods[t_idx]*self.compute_task_input_goods[t_idx][:]

    self.frac_tasks_automated_goods[t_idx] =\
      (np.sum(self.task_compute_to_labour_ratio_goods[t_idx]*self.compute_task_input_goods[t_idx] > 10 * self.labour_task_input_goods[t_idx]) - 1) \
      / self.n_labour_tasks_goods
    ## We substract 1 to account for the initial compute task

    # Keep track of economy share ratios
    if self.compute_shares:
      self.capital_share_goods[t_idx],   \
      self.cognitive_share_goods[t_idx], \
      self.labour_share_goods[t_idx],    \
      self.compute_share_goods[t_idx] =  \
        SimulateTakeOff.compute_shares(
            self.capital_goods[t_idx],
            self.labour_task_input_goods[t_idx],
            self.compute_task_input_goods[t_idx],
            self.capital_task_weights_goods, \
            self.labour_task_weights_goods,
            self.task_compute_to_labour_ratio_goods[t_idx],
            self.capital_substitution_goods,
            self.labour_substitution_goods,
        )

    # Compute output
    output = \
      SimulateTakeOff.nested_ces_production_function(
          self.capital_goods[t_idx],
          self.task_input_goods[t_idx],
          self.capital_task_weights_goods,
          self.labour_task_weights_goods,
          self.capital_substitution_goods,
          self.labour_substitution_goods,
          self.tfp_goods[t_idx],
          )

    ## Compute how much worse is the output without automation
    # Compute optimal task allocation
    no_automation_labour_task_input_goods, \
    no_automation_compute_task_input_goods = \
      SimulateTakeOff.solve_allocation(
          L_budget,
          C_budget,
          self.labour_task_weights_goods,
          self.labour_substitution_goods,
          self.task_compute_to_labour_ratio_goods[t_idx],
          AT=1 # Only first task is automatable
          )

    no_automation_task_input_goods = \
      no_automation_labour_task_input_goods + \
      self.task_compute_to_labour_ratio_goods[t_idx]*no_automation_compute_task_input_goods

    no_automation_output = \
      SimulateTakeOff.nested_ces_production_function(
          self.capital_goods[t_idx],
          no_automation_task_input_goods,
          self.capital_task_weights_goods,
          self.labour_task_weights_goods,
          self.capital_substitution_goods,
          self.labour_substitution_goods,
          self.tfp_goods[t_idx],
          )

    self.automation_multiplier_goods[t_idx] = output / no_automation_output

    if self.disable_automation:
      output = no_automation_output

    ## Compute the ratio of output to gwp
    if t_idx == 0:
      self.output_to_gwp_factor = self.initial_gwp / output

    self.gwp[t_idx] = output * self.output_to_gwp_factor


  def hardware_rnd_production(self, t_idx):
    # Compute hardware rnd production budgets
    self.capital_hardware_rnd[t_idx] = self.capital[t_idx] * self.frac_capital_hardware_rnd[t_idx]
    self.labour_hardware_rnd[t_idx] = self.labour[t_idx] * self.frac_labour_hardware_rnd[t_idx]
    self.compute_hardware_rnd[t_idx] = self.compute[t_idx] * self.frac_compute_hardware_rnd[t_idx]

    # Initialize task weights to match the initial economy share ratio
    if t_idx == 0:
      no_automation_labour_task_input_rnd = np.zeros(self.n_labour_tasks_rnd + 1)
      no_automation_labour_task_input_rnd[1:] = self.labour_hardware_rnd[0] / self.n_labour_tasks_rnd

      no_automation_compute_task_input_rnd = np.zeros(self.n_labour_tasks_rnd + 1)
      no_automation_compute_task_input_rnd[0] = self.compute_hardware_rnd[0]

      initial_capital_to_cognitive_share_ratio_hardware_rnd = \
        self.initial_capital_share_hardware_rnd / self.initial_cognitive_share_hardware_rnd
      initial_compute_to_labour_share_ratio_hardware_rnd = \
        self.initial_compute_share_hardware_rnd / self.initial_labour_share_hardware_rnd

      self.capital_task_weights_hardware_rnd, \
      self.labour_task_weights_hardware_rnd, =\
        SimulateTakeOff.adjust_task_weights(
          self.capital_hardware_rnd[0],
          no_automation_labour_task_input_rnd,
          no_automation_compute_task_input_rnd,
          self.task_compute_to_labour_ratio_rnd[0][:],
          self.capital_substitution_rnd,
          self.labour_substitution_rnd,
          initial_capital_to_cognitive_share_ratio_hardware_rnd,
          initial_compute_to_labour_share_ratio_hardware_rnd,
        )

    # Compute optimal task allocation
    L_budget = max(1e-12, self.labour_hardware_rnd[t_idx])
    C_budget = max(1e-12, self.compute_hardware_rnd[t_idx])
    self.labour_task_input_hardware_rnd[t_idx][:], \
    self.compute_task_input_hardware_rnd[t_idx][:] = \
      SimulateTakeOff.solve_allocation(
          L_budget,
          C_budget,
          self.labour_task_weights_hardware_rnd,
          self.labour_substitution_rnd,
          self.task_compute_to_labour_ratio_rnd[t_idx],
          max(1, int(self.automatable_tasks_rnd[t_idx]))
          )

    self.task_input_hardware_rnd[t_idx][:] = \
      self.labour_task_input_hardware_rnd[t_idx][:] + \
      self.task_compute_to_labour_ratio_rnd[t_idx]*self.compute_task_input_hardware_rnd[t_idx][:]

    # Note down fraction of tasks automated
    self.frac_tasks_automated_rnd[t_idx] =\
      (np.sum(self.task_compute_to_labour_ratio_rnd[t_idx]*self.compute_task_input_hardware_rnd[t_idx] > 10 * self.labour_task_input_hardware_rnd[t_idx]) - 1) \
      / self.n_labour_tasks_rnd
    ## We substract 1 to account for the initial compute task

    # Keep track of economy shares
    if self.compute_shares:
      self.capital_share_hardware_rnd[t_idx], \
      self.cognitive_share_hardware_rnd[t_idx], \
      self.labour_share_hardware_rnd[t_idx], \
      self.compute_share_hardware_rnd[t_idx] =\
        SimulateTakeOff.compute_shares(
            self.capital_hardware_rnd[t_idx],
            self.labour_task_input_hardware_rnd[t_idx],
            self.compute_task_input_hardware_rnd[t_idx],
            self.capital_task_weights_hardware_rnd, \
            self.labour_task_weights_hardware_rnd,
            self.task_compute_to_labour_ratio_rnd[t_idx],
            self.capital_substitution_rnd,
            self.labour_substitution_rnd,
        )

    # Compute output

    output_hardware = \
      SimulateTakeOff.nested_ces_production_function(
          self.capital_hardware_rnd[t_idx],
          self.task_input_hardware_rnd[t_idx],
          self.capital_task_weights_hardware_rnd,
          self.labour_task_weights_hardware_rnd,
          self.capital_substitution_rnd,
          self.labour_substitution_rnd,
          self.tfp_rnd[t_idx],
          )

    ## Compute how much worse is the hardware output without automation
    # Compute optimal task allocation
    no_automation_labour_task_input_rnd, \
    no_automation_compute_task_input_rnd = \
      SimulateTakeOff.solve_allocation(
          L_budget,
          C_budget,
          self.labour_task_weights_hardware_rnd,
          self.labour_substitution_rnd,
          self.task_compute_to_labour_ratio_rnd[t_idx],
          AT=1 # Only first task is automatable
          )

    no_automation_task_input_hardware_rnd = \
      no_automation_labour_task_input_rnd + \
      self.task_compute_to_labour_ratio_rnd[t_idx]*no_automation_compute_task_input_rnd

    no_automation_output = \
      SimulateTakeOff.nested_ces_production_function(
          self.capital_hardware_rnd[t_idx],
          no_automation_task_input_hardware_rnd,
          self.capital_task_weights_hardware_rnd,
          self.labour_task_weights_hardware_rnd,
          self.capital_substitution_rnd,
          self.labour_substitution_rnd,
          self.tfp_rnd[t_idx],
          )

    self.automation_multiplier_rnd[t_idx] = output_hardware / no_automation_output

    if self.disable_automation:
      output_hardware = no_automation_output

    if t_idx == 0:
      self.rnd_input_to_hardware_investment_factor = \
        self.initial_rnd_input_hardware / output_hardware

    self.rnd_input_hardware[t_idx] = \
      output_hardware * self.rnd_input_to_hardware_investment_factor

  def software_rnd_production(self, t_idx):
  
    # Compute software rnd production budgets
    self.labour_software_rnd[t_idx] = self.labour[t_idx] * self.frac_labour_software_rnd[t_idx]
    self.compute_software_rnd[t_idx] = self.compute[t_idx] * self.frac_compute_software_rnd[t_idx]
    # Software experiments compute budget comes from compute experiments fraction
    self.compute_software_rnd_experiments[t_idx] = self.compute[t_idx] * getattr(self, 'frac_compute_experiments', [0])[t_idx]
    
    # Initialize task weights to match the initial economy share ratio
    if t_idx == 0:
      no_automation_labour_task_input_rnd = np.zeros(self.n_labour_tasks_rnd + 1)
      no_automation_labour_task_input_rnd[1:] = self.labour_software_rnd[0] / self.n_labour_tasks_rnd

      no_automation_compute_task_input_rnd = np.zeros(self.n_labour_tasks_rnd + 1)
      no_automation_compute_task_input_rnd[0] = self.compute_software_rnd[0]

      initial_experiment_to_cognitive_share_ratio_software_rnd = \
        self.initial_experiment_share_software_rnd / self.initial_cognitive_share_software_rnd
      initial_compute_to_labour_share_ratio_software_rnd = \
        self.initial_compute_share_software_rnd / self.initial_labour_share_software_rnd
      
      self.research_experiments_task_weights_software, \
      self.labour_task_weights_software_rnd, =\
        SimulateTakeOff.adjust_task_weights(
          self.compute_software_rnd_experiments[0],
          no_automation_labour_task_input_rnd,
          no_automation_compute_task_input_rnd,
          self.task_compute_to_labour_ratio_rnd[0][:],
          self.research_experiments_substitution_software,
          self.labour_substitution_rnd,
          initial_experiment_to_cognitive_share_ratio_software_rnd,
          initial_compute_to_labour_share_ratio_software_rnd,
        )
    
    
    # Compute optimal task allocation
    L_budget = max(1e-12, self.labour_software_rnd[t_idx])
    C_budget = max(1e-12, self.compute_software_rnd[t_idx])
    self.labour_task_input_software_rnd[t_idx][:], \
    self.compute_task_input_software_rnd[t_idx][:] = \
      SimulateTakeOff.solve_allocation(
          L_budget,
          C_budget,
          self.labour_task_weights_software_rnd,
          self.labour_substitution_rnd,
          self.task_compute_to_labour_ratio_rnd[t_idx],
          max(1, int(self.automatable_tasks_rnd[t_idx]))
          )

    self.task_input_software_rnd[t_idx][:] = \
      self.labour_task_input_software_rnd[t_idx][:]  \
      + self.task_compute_to_labour_ratio_rnd[t_idx] \
      * self.compute_task_input_software_rnd[t_idx][:]
    
    # Keep track of economy shares
    if self.compute_shares:
      self.experiment_share_software_rnd[t_idx], \
      self.cognitive_share_software_rnd[t_idx], \
      self.labour_share_software_rnd[t_idx], \
      self.compute_share_software_rnd[t_idx] =\
        SimulateTakeOff.compute_shares(
            self.compute_software_rnd_experiments[t_idx],
            self.labour_task_input_software_rnd[t_idx],
            self.compute_task_input_software_rnd[t_idx],
            self.research_experiments_task_weights_software, \
            self.labour_task_weights_software_rnd,
            self.task_compute_to_labour_ratio_rnd[t_idx],
            self.research_experiments_substitution_software,
            self.labour_substitution_rnd,
        )
      
    
    # Compute research output
    research_output = \
      SimulateTakeOff.ces_production_function(
          self.task_input_software_rnd[t_idx][:],
          self.labour_task_weights_software_rnd,
          self.labour_substitution_rnd,
          )

    # Combine with experiments
    output_software = \
      SimulateTakeOff.ces_production_function(
          np.array([self.compute_software_rnd_experiments[t_idx], research_output]),
          self.research_experiments_task_weights_software,
          self.research_experiments_substitution_software,
          self.tfp_rnd[t_idx]
          )

    ## Compute how much worse is the software output without automation
    # Compute optimal task allocation
    no_automation_labour_task_input_software_rnd, \
    no_automation_compute_task_input_software_rnd = \
      SimulateTakeOff.solve_allocation(
          L_budget,
          C_budget,
          self.labour_task_weights_software_rnd,
          self.labour_substitution_rnd,
          self.task_compute_to_labour_ratio_rnd[t_idx],
          AT=1
          )

    no_automation_task_input_software_rnd = \
      no_automation_labour_task_input_software_rnd[:]  \
      + self.task_compute_to_labour_ratio_rnd[t_idx] \
      * no_automation_compute_task_input_software_rnd[:]

    no_automation_research_output = \
      SimulateTakeOff.ces_production_function(
          no_automation_task_input_software_rnd[:],
          self.labour_task_weights_software_rnd,
          self.labour_substitution_rnd,
          )

    # Combine with experiments
    no_automation_output = \
      SimulateTakeOff.ces_production_function(
          np.array([self.compute_software_rnd_experiments[t_idx], no_automation_research_output]),
          self.research_experiments_task_weights_software,
          self.research_experiments_substitution_software,
          self.tfp_rnd[t_idx]
          )

    if self.disable_automation:
      output_software = no_automation_output

    if t_idx == 0:
      self.rnd_input_to_software_investment_factor = \
        self.initial_rnd_input_software / output_software

    self.rnd_input_software[t_idx] =\
      output_software * self.rnd_input_to_software_investment_factor

  ###########################################################################

  ## REINVEST OUTPUT IN INPUTS
  def reinvest_output_in_inputs(self, t_idx):
    self.update_rnd(t_idx)
    # Update algorithmic-trend diagnostics after R&D updates
    self.update_algorithmic_trend(t_idx)
    self.allocate_fractional_inputs(t_idx)
    self.calculate_total_inputs(t_idx)

  def update_rnd(self, t_idx):

    def _update_rnd(
        current_performance,
        initial_performance,
        research_input,
        cumulative_adjusted_input,
        returns,
        performance_ceiling
        ):
      adjusted_input =\
        research_input**self.rnd_parallelization_penalty
      new_cumulative_adjusted_input =\
        cumulative_adjusted_input + adjusted_input*self.t_step
      growth_in_cumulative_inputs =\
        new_cumulative_adjusted_input / \
        cumulative_adjusted_input
      ceiling_penalty = \
        1 \
        if performance_ceiling == np.inf \
        else \
        (np.log10(performance_ceiling) - np.log10(current_performance)) /\
        (np.log10(performance_ceiling) - np.log10(initial_performance))
      performance_growth_rate = \
        growth_in_cumulative_inputs**(returns * ceiling_penalty)
      new_performance = \
        min(
            current_performance * performance_growth_rate,
            performance_ceiling
        )

      return new_performance, new_cumulative_adjusted_input

    # Hardware

    # In the first time step, we move forward the buyable hardware
    # performance to adjust for the delay in hardware performance
    if t_idx == 1:
      improved_hardware_performance, _ = \
        _update_rnd(
        self.initial_buyable_hardware_performance,
        self.initial_buyable_hardware_performance,
        self.rnd_input_hardware[t_idx-1],
        self.cumulative_rnd_input_hardware[t_idx-1],
        self.hardware_returns,
        self.hardware_performance_ceiling
        )

      initial_hardware_improvement_rate = \
        improved_hardware_performance \
        / self.initial_buyable_hardware_performance

      self.initial_hardware_performance = \
        self.initial_buyable_hardware_performance \
        * initial_hardware_improvement_rate**self.hardware_delay_idx

      self.hardware_performance[0] = self.initial_hardware_performance

    self.hardware_performance[t_idx],\
    self.cumulative_rnd_input_hardware[t_idx] = \
      _update_rnd(
        self.hardware_performance[t_idx-1],
        self.initial_hardware_performance,
        self.rnd_input_hardware[t_idx-1],
        self.cumulative_rnd_input_hardware[t_idx-1],
        self.hardware_returns,
        self.hardware_performance_ceiling
        )

    # Software
    self.software[t_idx],\
    self.cumulative_rnd_input_software[t_idx] = \
      _update_rnd(
        self.software[t_idx-1],
        self.initial_software,
        self.rnd_input_software[t_idx-1],
        self.cumulative_rnd_input_software[t_idx-1],
        self.software_returns,
        self.software_ceiling
        )

  def allocate_fractional_inputs(self, t_idx):
    """Allocate capital, labour and compute shares.
    
    Supports three allocation rules:
    - 'replicator': replicator dynamics on shares (existing)
    - 'logit_growth': growth rates with logit-based nudges (new)
    - 'legacy': placeholder for old allocation logic
    """

    # ------------------------------------------------------------------
    # Decide which allocation rule to apply
    # ------------------------------------------------------------------
    if self.allocation_rule == 'logit_growth':
      return self._allocate_logit_growth(t_idx)
    elif self.allocation_rule != 'replicator':
      # Placeholder: legacy allocation logic not maintained in this branch
      # For now just copy previous fractions forward unchanged so the
      # simulation can proceed.
      if t_idx == 0:
        return

      idx_prev = t_idx - 1
      for name in [
          'frac_capital_goods','frac_capital_hardware_rnd',
          'frac_labour_goods','frac_labour_hardware_rnd','frac_labour_software_rnd',
          'frac_compute_goods','frac_compute_hardware_rnd','frac_compute_software_rnd','frac_compute_training','frac_compute_data',
          'frac_gwp_compute']:
        getattr(self, name)[t_idx] = getattr(self, name)[idx_prev]
      self.rampup[t_idx] = False
      self.cooldown[t_idx] = False
      self.roi_ai_yearly[t_idx] = self.roi_ai_yearly[idx_prev]
      self.roi_below_years[t_idx] = self.roi_below_years[idx_prev]
      return

    # ---------------- REPPLICATOR ----------------
    # Skip on the very first step – nothing to update yet
    if t_idx == 0:
      return

    idx_prev = t_idx - 1

    # ---------------- 1. Build marginal-return (π) vectors --------------
    pi_capital = np.array([
      self.capital_share_goods[idx_prev],
      self.capital_share_hardware_rnd[idx_prev],
    ], dtype=float)

    pi_labour = np.array([
      self.labour_share_goods[idx_prev],
      self.labour_share_hardware_rnd[idx_prev],
      self.labour_share_software_rnd[idx_prev],
    ], dtype=float)

    pi_compute_sw = self.compute_share_software_rnd[idx_prev] + self.experiment_share_software_rnd[idx_prev]

    if idx_prev >= 1:
      gwp_now   = self.gwp[idx_prev]
      gwp_prev2 = self.gwp[idx_prev-1]
      growth    = (gwp_now - gwp_prev2) / max(gwp_prev2, 1e-12)
      train_prev_share = self.frac_compute_training[idx_prev-1]
      pi_train = growth / max(train_prev_share, 1e-12)
      #pi_train *= getattr(self, 'training_payoff_scale', 1.0)
    else:
      pi_train = pi_compute_sw
      #pi_train *= getattr(self, 'training_payoff_scale', 1.0)

    # Compute pi for data allocation (0 when data add-on disabled)
    pi_data = self._approx_pi_compute_data(t_idx) if getattr(self, 'data_addon_enabled', True) else 0.0

    pi_compute = np.array([
      self.compute_share_goods[idx_prev],            # goods
      self.compute_share_hardware_rnd[idx_prev],     # HW R&D
      self.compute_share_software_rnd[idx_prev],     # SW R&D (inference)
      pi_train,                                      # training
      self.experiment_share_software_rnd[idx_prev],  # experiments
      pi_data,                                       # data
    ], dtype=float)

    # Unemployment objective penalty (legacy): subtract λ_U·u^2 from AI uses' payoffs
    if self.unemployment_enabled and self.unemployment_type == 'legacy':
      try:
        U_prev = float(self.U[idx_prev])
        L_prev = float(self.labour[idx_prev])
        denom = max(U_prev + L_prev, 1e-12)
        u_rate = 0.0 if denom <= 0 else max(0.0, min(1.0, U_prev / denom))
        lamU = float(getattr(self.labour_market.params, 'lambda_U', 0.0))
        penalty = lamU * (u_rate ** 2)
        if penalty > 0:
          # Penalise AI-oriented uses (indices ≥1)
          pi_capital[1] -= penalty
          pi_labour[1:] -= penalty
          pi_compute[1:] -= penalty
      except Exception:
        pass

    # ---------------- 2. Previous allocation vectors -------------------
    F_cap_prev = np.array([
      self.frac_capital_goods[idx_prev],
      self.frac_capital_hardware_rnd[idx_prev],
    ], dtype=float)

    F_lab_prev = np.array([
      self.frac_labour_goods[idx_prev],
      self.frac_labour_hardware_rnd[idx_prev],
      self.frac_labour_software_rnd[idx_prev],
    ], dtype=float)

    F_cmp_prev = np.array([
      self.frac_compute_goods[idx_prev],
      self.frac_compute_hardware_rnd[idx_prev],
      self.frac_compute_software_rnd[idx_prev],
      self.frac_compute_training[idx_prev],
      getattr(self, 'frac_compute_experiments', [0])[idx_prev],
      self.frac_compute_data[idx_prev] if getattr(self, 'data_addon_enabled', True) else 0.0,
    ], dtype=float)

    # ---------------- 2.1  ROI-based cooldown trigger (year-on-year) -------------------
    cooldown_on = self.cooldown[idx_prev] if self.cooldown_enabled else False

    if self.cooldown_enabled:
      t_year = self.index_to_time(t_idx)
      
      # Check if we're at a year boundary (integer year)
      is_year_boundary = abs(t_year - round(t_year)) < 1e-9  # Tightened tolerance
      
      if is_year_boundary:
        # Compute ROI at year boundary
        total_ai_frac = (
          F_cap_prev[1] +            # Capital → HW R&D
          F_lab_prev[1:].sum() +     # Labour  → HW+SW R&D
          F_cmp_prev[1:].sum()       # Compute → HW+SW R&D + Training
        )

        if total_ai_frac > 0:
          roi_ai = (
            pi_capital[1] * F_cap_prev[1] +
            np.dot(pi_labour[1:], F_lab_prev[1:]) +
            np.dot(pi_compute[1:], F_cmp_prev[1:])
          ) / total_ai_frac
        else:
          roi_ai = np.inf  # no AI allocation yet
        
        # Store ROI for this year
        self.roi_ai_yearly[t_idx] = roi_ai
        
        # Update consecutive years counter
        if roi_ai < self.cooldown_threshold:
          self.roi_below_years[t_idx] = self.roi_below_years[idx_prev] + 1
        else:
          self.roi_below_years[t_idx] = 0
        
        # Print ROI at year boundary
        print(f"Year {int(t_year)}: ROI_AI = {roi_ai:.3f}, threshold = {self.cooldown_threshold:.3f}")
        
        # Check cooldown condition
        cooldown_on = self.roi_below_years[t_idx] >= self.cooldown_window
        
        # Print cooldown status
        if cooldown_on:
          print(f"  → COOLDOWN ACTIVE! (years below threshold: {self.roi_below_years[t_idx]})")
        elif self.roi_below_years[t_idx] > 0:
          print(f"  → ROI below threshold for {self.roi_below_years[t_idx]} years")
      else:
        # Not at year boundary, copy previous values
        self.roi_ai_yearly[t_idx] = self.roi_ai_yearly[idx_prev]
        self.roi_below_years[t_idx] = self.roi_below_years[idx_prev]

      # When active, down-scale AI payoffs and optionally boost goods
      if cooldown_on:
        D = getattr(self, 'cooldown_payoff_scale', 0.5)
        epsilon = getattr(self, 'cooldown_goods_boost', 0.0)

        # Scale AI uses (indices ≥1) for each resource
        pi_capital[1] *= D
        pi_labour[1:] *= D
        pi_compute[1:] *= D

        # Optional goods boost
        boost_factor = 1.0 + epsilon
        pi_capital[0] *= boost_factor
        pi_labour[0]   *= boost_factor
        pi_compute[0]  *= boost_factor

        # Record the first timestep entering cooldown
        if self.cooldown_start is None:
          self.cooldown_start = self.index_to_time(t_idx)

    # ---------------- 3. RK-4 update -----------------------------------
    dt = self.t_step
    clip = getattr(self, 'pi_clip', 5.0)
    F_cap_new = SimulateTakeOff.replicator_step(F_cap_prev, pi_capital, getattr(self, 'kappa_hardware', 0.1), dt, clip)
    F_lab_new = SimulateTakeOff.replicator_step(F_lab_prev, pi_labour,  getattr(self, 'kappa_labour', 0.1),  dt, clip)
    F_cmp_new = SimulateTakeOff.replicator_step(F_cmp_prev, pi_compute, getattr(self, 'kappa_compute', 0.3), dt, clip)

    # ------------------------------------------------------------------
    # Enforce per-use ceilings (legacy constraints) on the new vectors
    # ------------------------------------------------------------------
    def _apply_caps(F: np.ndarray, caps: np.ndarray) -> np.ndarray:
      """Project *F* onto the simplex under element-wise ceilings *caps*.

      The function clips the vector to the specified *caps* and then
      redistributes any overflow to components that still have capacity
      remaining.  Components whose cap is *np.inf* are treated as having
      unlimited head-room and will absorb any remaining overflow.
      """

      F_clipped = F.copy()
      overflow = 0.0

      # 1) Hard-clip to ceilings and collect overflow
      for i, cap in enumerate(caps):
        if F_clipped[i] > cap:
          overflow += F_clipped[i] - cap
          F_clipped[i] = cap

      if overflow == 0.0:
        # Nothing exceeded – early exit after renormalisation
        F_clipped /= F_clipped.sum()
        return F_clipped

      # 2) Identify receivers (still below their caps)
      headroom = caps - F_clipped
      # Replace infinite head-room with 1.0 so that it participates in the
      # weighting without creating NaNs.
      headroom = np.where(np.isinf(headroom), 1.0, headroom)
      mask = headroom > 1e-15

      total_headroom = headroom[mask].sum()
      if total_headroom < overflow - 1e-12:
        raise RuntimeError("Sum of ceilings < 1 – cannot redistribute overflow")

      # 3) Redistribute proportionally to head-room (or equally when only
      # infinite caps are present since their head-room is set to 1.0 above).
      F_clipped[mask] += overflow * headroom[mask] / total_headroom

      # 4) Final renormalisation
      F_clipped /= F_clipped.sum()
      return F_clipped

    # Per-resource ceiling vectors (np.inf == no cap)
    cap_caps = np.array([np.inf, self.frac_capital_hardware_rnd_ceiling], dtype=float)
    lab_caps = np.array([
        np.inf,
        self.frac_labour_hardware_rnd_ceiling,
        self.frac_labour_software_rnd_ceiling,
      ], dtype=float)
    cmp_caps = np.array([
        np.inf,
        self.frac_compute_hardware_rnd_ceiling,
        self.frac_compute_software_rnd_ceiling,
        self.frac_compute_training_ceiling,
        getattr(self, 'frac_compute_experiments_ceiling', np.inf),
        self.frac_compute_data_ceiling if getattr(self, 'data_addon_enabled', True) else 0.0,
      ], dtype=float)

    # Apply the caps
    F_cap_new = _apply_caps(F_cap_new, cap_caps)
    F_lab_new = _apply_caps(F_lab_new, lab_caps)
    F_cmp_new = _apply_caps(F_cmp_new, cmp_caps)

    # ---------------- 4. Store results ---------------------------------
    # Capital
    self.frac_capital_goods[t_idx]        = F_cap_new[0]
    self.frac_capital_hardware_rnd[t_idx] = F_cap_new[1]

    # Labour
    self.frac_labour_goods[t_idx]         = F_lab_new[0]
    self.frac_labour_hardware_rnd[t_idx]  = F_lab_new[1]
    self.frac_labour_software_rnd[t_idx]  = F_lab_new[2]

    # Compute
    self.frac_compute_goods[t_idx]        = F_cmp_new[0]
    self.frac_compute_hardware_rnd[t_idx] = F_cmp_new[1]
    self.frac_compute_software_rnd[t_idx] = F_cmp_new[2]
    self.frac_compute_training[t_idx]     = F_cmp_new[3]
    self.frac_compute_experiments[t_idx]  = F_cmp_new[4]
    self.frac_compute_data[t_idx]         = (F_cmp_new[5] if getattr(self, 'data_addon_enabled', True) else 0.0)

    # GWP-vs-compute split kept constant for now
    self.frac_gwp_compute[t_idx] = self.frac_gwp_compute[idx_prev]

    # House-keeping: set flags
    self.rampup[t_idx] = False
    self.cooldown[t_idx] = cooldown_on

    # -------------- 5. Sub-AGI / AGI timeline markers ------------------
    if t_idx > 2:
      t_year = self.index_to_time(t_idx)
      if self.frac_automatable_tasks_goods_no_tradeoff[idx_prev] >= 0.2 and \
         not self.frac_automatable_tasks_goods_no_tradeoff[idx_prev-1] >= 0.2:
        self.sub_agi_year = t_year

      if self.frac_automatable_tasks_goods_no_tradeoff[idx_prev] >= 1 and \
         not self.frac_automatable_tasks_goods_no_tradeoff[idx_prev-1] >= 1:
        self.agi_year = t_year

        return
  
  def _allocate_logit_growth(self, t_idx):
    """Allocate resources using logit-based growth rates with return-driven nudges.
    
    This implements the new allocation mechanism where:
    1. Shares evolve via base growth rates (exogenous trends)
    2. Growth rates are nudged based on marginal returns
    3. Returns are computed from an objective function (output growth - unemployment change)
    4. Shares are derived from logits via softmax
    5. Constraints apply: ceilings on shares and max yearly changes
    """
    
    # This should only be called for t_idx > 0 (from reinvest_output_in_inputs)
    if t_idx == 0:
      return  # Should not happen, but safety check
    
    idx_prev = t_idx - 1
    
    # Initialize logits on first call from previous step's fractions
    if self.logits is None:
      initial_fracs = {
        'capital': {
          'goods': float(self.frac_capital_goods[idx_prev]),
          'hardware_rnd': float(self.frac_capital_hardware_rnd[idx_prev]),
        },
        'labour': {
          'goods': float(self.frac_labour_goods[idx_prev]),
          'hardware_rnd': float(self.frac_labour_hardware_rnd[idx_prev]),
          'software_rnd': float(self.frac_labour_software_rnd[idx_prev]),
        },
        'compute': {
          'goods': float(self.frac_compute_goods[idx_prev]),
          'hardware_rnd': float(self.frac_compute_hardware_rnd[idx_prev]),
          'software_rnd': float(self.frac_compute_software_rnd[idx_prev]),
          'training': float(self.frac_compute_training[idx_prev]),
        }
      }
      
      if getattr(self, 'data_addon_enabled', True):
        initial_fracs['compute']['data'] = float(self.frac_compute_data[idx_prev])
      
      # Initialize logits from fractions
      self.logits = initialize_logits_from_fractions(initial_fracs)
      # Continue with update below
    
    # Build base growth rates dictionary
    base_growth_rates = {
      'capital': {
        'goods': 1.0,  # Goods is residual
        'hardware_rnd': getattr(self, 'base_growth_frac_capital_hardware_rnd', 1.3),
      },
      'labour': {
        'goods': 1.0,  # Goods is residual
        'hardware_rnd': getattr(self, 'base_growth_frac_labour_hardware_rnd', 1.3),
        'software_rnd': getattr(self, 'base_growth_frac_labour_software_rnd', 2.5),
      },
      'compute': {
        'goods': 1.0,  # Goods is residual
        'hardware_rnd': getattr(self, 'base_growth_frac_compute_hardware_rnd', 1.2),
        'software_rnd': getattr(self, 'base_growth_frac_compute_software_rnd', 3.0),
        'training': getattr(self, 'base_growth_frac_compute_training', 4.5),
        'experiments': getattr(self, 'base_growth_frac_compute_experiments', 2.0),
      }
    }
    
    if getattr(self, 'data_addon_enabled', True):
      base_growth_rates['compute']['data'] = 2.0  # Default for data
    
    # Compute marginal returns via perturbation (or proxy)
    use_perturbation = getattr(self, 'use_perturbation_returns', True)
    marginal_returns = compute_marginal_returns(self, t_idx, use_perturbation=use_perturbation)
    
    # Build kappa dictionary
    kappa_dict = {
      'capital': getattr(self, 'kappa_hardware', 0.1),
      'labour': getattr(self, 'kappa_labour', 0.1),
      'compute': getattr(self, 'kappa_compute', 0.3),
    }
    
    # Build max yearly changes dictionary
    max_yearly_changes = {
      'capital': {
        'hardware_rnd': getattr(self, 'max_change_frac_capital_hardware_rnd', {'pos': 1.50, 'neg': 0.70}),
      },
      'labour': {
        'hardware_rnd': getattr(self, 'max_change_frac_labour_hardware_rnd', {'pos': 1.25, 'neg': 0.75}),
        'software_rnd': getattr(self, 'max_change_frac_labour_software_rnd', {'pos': 1.30, 'neg': 0.70}),
      },
      'compute': {
        'hardware_rnd': getattr(self, 'max_change_frac_compute_hardware_rnd', {'pos': 1.20, 'neg': 0.90}),
        'software_rnd': getattr(self, 'max_change_frac_compute_software_rnd', {'pos': 3.00, 'neg': 0.70}),
        'training': getattr(self, 'max_change_frac_compute_training', {'pos': 1.30, 'neg': 0.80}),
        'experiments': getattr(self, 'max_change_frac_compute_experiments', {'pos': 1.40, 'neg': 0.75}),
      }
    }
    
    # Build ceilings dictionary
    ceilings = {
      'capital': {
        'hardware_rnd': self.frac_capital_hardware_rnd_ceiling,
      },
      'labour': {
        'hardware_rnd': self.frac_labour_hardware_rnd_ceiling,
        'software_rnd': self.frac_labour_software_rnd_ceiling,
      },
      'compute': {
        'hardware_rnd': self.frac_compute_hardware_rnd_ceiling,
        'software_rnd': self.frac_compute_software_rnd_ceiling,
        'training': self.frac_compute_training_ceiling,
        'experiments': getattr(self, 'frac_compute_experiments_ceiling', 0.30),
      }
    }
    
    if getattr(self, 'data_addon_enabled', True):
      ceilings['compute']['data'] = self.frac_compute_data_ceiling
    
    # Apply growth rates and nudges
    new_logits = apply_growth_rates_and_nudges(
      self, t_idx,
      self.logits, base_growth_rates,
      marginal_returns, kappa_dict,
      max_yearly_changes, ceilings
    )
    
    # Convert logits to fractions
    new_fractions = logits_to_fractions(new_logits)
    
    # Store new values
    self.logits = new_logits
    
    # Capital (ensure valid and normalized)
    cap_goods = max(1e-15, float(new_fractions['capital']['goods']))
    cap_hw = max(1e-15, float(new_fractions['capital']['hardware_rnd']))
    cap_total = cap_goods + cap_hw
    self.frac_capital_goods[t_idx] = cap_goods / cap_total
    self.frac_capital_hardware_rnd[t_idx] = cap_hw / cap_total
    
    # Labour (ensure valid and normalized)
    lab_goods = max(1e-15, float(new_fractions['labour']['goods']))
    lab_hw = max(1e-15, float(new_fractions['labour']['hardware_rnd']))
    lab_sw = max(1e-15, float(new_fractions['labour']['software_rnd']))
    lab_total = lab_goods + lab_hw + lab_sw
    self.frac_labour_goods[t_idx] = lab_goods / lab_total
    self.frac_labour_hardware_rnd[t_idx] = lab_hw / lab_total
    self.frac_labour_software_rnd[t_idx] = lab_sw / lab_total
    
    # Compute (ensure valid and normalized)
    comp_goods = max(1e-15, float(new_fractions['compute']['goods']))
    comp_hw = max(1e-15, float(new_fractions['compute']['hardware_rnd']))
    comp_sw = max(1e-15, float(new_fractions['compute']['software_rnd']))
    comp_train = max(1e-15, float(new_fractions['compute']['training']))
    comp_exper = max(1e-15, float(new_fractions['compute'].get('experiments', 0.0)))
    
    if getattr(self, 'data_addon_enabled', True):
      comp_data = max(1e-15, float(new_fractions['compute']['data']))
    else:
      comp_data = 0.0
    
    comp_total = comp_goods + comp_hw + comp_sw + comp_train + comp_exper + comp_data
    self.frac_compute_goods[t_idx] = comp_goods / comp_total
    self.frac_compute_hardware_rnd[t_idx] = comp_hw / comp_total
    self.frac_compute_software_rnd[t_idx] = comp_sw / comp_total
    self.frac_compute_training[t_idx] = comp_train / comp_total
    self.frac_compute_experiments[t_idx] = comp_exper / comp_total
    self.frac_compute_data[t_idx] = comp_data / comp_total
    
    # GWP-vs-compute split (keep constant for now, or apply its own growth rate)
    self.frac_gwp_compute[t_idx] = self.frac_gwp_compute[idx_prev]
    
    # House-keeping
    self.rampup[t_idx] = False
    self.cooldown[t_idx] = False
    self.roi_ai_yearly[t_idx] = 0.0
    self.roi_below_years[t_idx] = 0
    
    return

  def calculate_total_inputs(self, t_idx):

    # Compute
    self.compute_investment[t_idx] = \
      self.gwp[t_idx-1] * self.frac_gwp_compute[t_idx] * self.t_step

    if t_idx-self.hardware_delay_idx >= 0:
      buyable_hardware_performance = \
        self.hardware_performance[t_idx-self.hardware_delay_idx]
    else:
      buyable_hardware_performance = \
        self.hardware_performance[0] * (self.hardware_performance[1] \
        / self.hardware_performance[0])**(t_idx-self.hardware_delay_idx)

    new_hardware = self.compute_investment[t_idx] * buyable_hardware_performance

    self.hardware[t_idx] = \
      self.hardware[t_idx-1] \
      * ((1.-self.compute_depreciation)**self.t_step) \
      + new_hardware
    self.compute[t_idx] = self.hardware[t_idx] * self.software[t_idx]

    # Non-compute inputs
    capital_investment = \
      self.gwp[t_idx-1] * self.investment_rate * self.t_step
    self.capital[t_idx] =\
      self.capital[t_idx-1] + capital_investment

    # Check if labour force should be constrained (set by full automation in previous step)
    if (hasattr(self, '_labour_constraint_next') and 
        t_idx in self._labour_constraint_next):
      self.labour[t_idx] = self._labour_constraint_next[t_idx]
      if isinstance(getattr(self, 'title', None), str) and self.title.lower() == 'aggressive':
        print(f"[labour-calc] t={self.index_to_time(t_idx):.2f} | CONSTRAINED: L={self.labour[t_idx]:.2e}")
    else:
      # Normal population growth
      self.labour[t_idx] = self.labour[t_idx-1] * np.exp(self.labour_growth * self.t_step)
      if isinstance(getattr(self, 'title', None), str) and self.title.lower() == 'aggressive':
        print(f"[labour-calc] t={self.index_to_time(t_idx):.2f} | NORMAL GROWTH: L={self.labour[t_idx]:.2e}")

    # Total factor production
    self.tfp_goods[t_idx] = \
      self.tfp_goods[t_idx-1] * np.exp(self.tfp_growth * self.t_step)
    self.tfp_rnd[t_idx] = \
      self.tfp_rnd[t_idx-1] * np.exp(self.tfp_growth * self.t_step)

    # Track money spent training
    self.money_spent_training[t_idx] = \
      self.compute[t_idx] * self.frac_compute_training[t_idx] / (self.software[t_idx] * buyable_hardware_performance)

    # Update data stocks
    if getattr(self, 'data_addon_enabled', True):
      self.compute_data[t_idx] = self.compute[t_idx] * self.frac_compute_data[t_idx]
      
      # Web data intake (bandwidth limited)
      if self.data_web[t_idx-1] < self.d_net:
        web_intake = min(self.lambda_net * self.t_step, self.d_net - self.data_web[t_idx-1])
      else:
        web_intake = 0.0
      self.data_web[t_idx] = self.data_web[t_idx-1] + web_intake
      
      # Synthetic data production
      kappa_current = self._kappa_tokens(self.data_synthetic[t_idx-1])
      synthetic_production = self.compute_data[t_idx] / kappa_current
      self.data_synthetic[t_idx] = self.data_synthetic[t_idx-1] + synthetic_production * self.t_step
      
      # Total data stock
      self.data_total[t_idx] = self.data_web[t_idx] + self.data_synthetic[t_idx]
    else:
      self.compute_data[t_idx] = 0.0
      self.data_web[t_idx] = 0.0
      self.data_synthetic[t_idx] = 0.0
      self.data_total[t_idx] = 0.0

  def update_energy_accounts(self, t_idx):
    """Update electricity price, energy/FLOP, and OPEX metrics for this step."""
    try:
      t_year = self.index_to_time(t_idx)
      # Price ($/kWh)
      if self._energy_prices is not None:
        p_kwh = self._energy_prices.price_per_kwh(t_year)
      else:
        p_kwh = 0.0
      self.electricity_price_per_kwh[t_idx] = p_kwh

      # Delivered energy per FLOP (J/FLOP)
      Epf = energy_per_flop_joule(
        self, t_idx,
        E0_2024=float(self.pJ_per_flop_2024),
        alpha=float(self.energy_scaling_alpha),
        floor_mult=float(self.landauer_floor_mult),
        bits_lost=int(self.landauer_bits_lost),
        T_K=float(self.landauer_temp_K),
      )
      self.energy_per_flop_joule[t_idx] = Epf

      # Largest training run energy and cost
      E_kwh_train = largest_run_energy_kwh(self, t_idx, Epf)
      self.largest_training_energy_kwh[t_idx] = E_kwh_train
      self.largest_training_electricity_cost_real[t_idx] = electricity_cost_real(p_kwh, E_kwh_train)

      # Runtime (inference + production-side compute) energy and cost for this step
      E_kwh_runtime = runtime_energy_kwh(self, t_idx, Epf)
      self.runtime_energy_kwh[t_idx] = E_kwh_runtime
      self.runtime_electricity_cost_real[t_idx] = electricity_cost_real(p_kwh, E_kwh_runtime)
    except Exception as e:
      # Keep arrays defined; on failure set zeros
      self.electricity_price_per_kwh[t_idx] = 0.0
      self.energy_per_flop_joule[t_idx] = 0.0
      self.largest_training_energy_kwh[t_idx] = 0.0
      self.largest_training_electricity_cost_real[t_idx] = 0.0
      self.runtime_energy_kwh[t_idx] = 0.0
      self.runtime_electricity_cost_real[t_idx] = 0.0

  def update_algorithmic_trend(self, t_idx):
    """Compute and print the annual algorithmic improvement implied by software.

    Interpretation: if software rises by ×M per year, the compute required
    to reach a fixed performance falls by ÷M per year.
    """
    try:
      delta = int(round(1 / self.t_step))
      if t_idx >= delta:
        s_now = max(1e-12, float(self.software[t_idx]))
        s_prev = max(1e-12, float(self.software[t_idx - delta]))
        mult = s_now / s_prev
        self.software_annual_multiplier[t_idx] = mult
        # Divide-rate for required FLOPs at fixed performance
        self.compute_requirement_divide_per_year[t_idx] = mult

        t_year = self.index_to_time(t_idx)
        is_year_boundary = abs(t_year - round(t_year)) < 1e-9
        if is_year_boundary:
          print(f"Year {int(t_year)}: Algorithmic gain ≈ ×{mult:.2f}/yr (requirements ÷{mult:.2f}/yr)")
      else:
        self.software_annual_multiplier[t_idx] = np.nan
        self.compute_requirement_divide_per_year[t_idx] = np.nan
    except Exception:
      # Keep arrays valid in case of issues
      self.software_annual_multiplier[t_idx] = np.nan
      self.compute_requirement_divide_per_year[t_idx] = np.nan

  ###########################################################################

  ## AUXILIARY FUNCTIONS

  @staticmethod
  def quantiles_from_gap(top, gap):
      unit = gap**(1/7)
      quantiles = {
          1.0: top,
          0.5: top/(unit**4),
          0.2: top/(unit**7),
          0.1: top/(unit**8.5),
          0.05: top/(unit**9.5),
          0.0: top/(unit**10.5),
          }
      return quantiles

  @staticmethod
  def process_quantiles(quantile_dict, n_items):
    """ Input is a dictionary of quantiles {q1:v1, ..., qn:vn}
        Returns a numpy array of size n_items whose quantiles match the dictionary
        The rest of entries are geometrically interpolated
        Assumes vi > vj when qi > qj.
    """

    q = np.linspace(0, 1, n_items)

    keys = sorted(list(quantile_dict.keys()))
    values = sorted(list(quantile_dict.values()))

    # Ensure numeric arrays (avoid object dtype causing np.log10 errors)
    keys = np.asarray(keys, dtype=float)
    values = np.asarray(values, dtype=float)

    # Values must be strictly positive for log10
    if np.any(values <= 0):
      raise ValueError("Quantile values must be positive for log10 interpolation")

    # Logarithmic interpolation
    result = 10**np.interp(q, keys, np.log10(values))

    return result

  @staticmethod
  def add_steepness(full_requirements, gap, requirements, steepness):
    """ Takes an array of requirements and converts it into a sum of units
        steps separated by `steepness` OOMs, but maintaining both ends of the
        FLOP gap
    """

    if steepness == 0: return requirements

    gap_low = full_requirements/gap
    gap_high = full_requirements

    result = 10**(np.log10(gap_low) + np.ceil((np.log10(requirements) - np.log10(gap_low))/steepness) * steepness)
    result[result > gap_high] = gap_high

    return result

  @staticmethod
  def solve_allocation(L, C, β, ρ, η, AT):
      from .optimization import solve_allocation as _solve
      return _solve(L, C, β, ρ, η, AT)

  @staticmethod
  def odds_to_probs(o):
    from .optimization import odds_to_probs as _odds
    return _odds(o)

  @staticmethod
  def adjust_task_weights(
      capital,
      labour_task_input,
      compute_task_input,
      task_compute_to_labour_ratio,
      capital_substitution,
      labour_substitution,
      capital_to_cognitive_share_ratio,
      compute_to_labour_share_ratio,
    ):
    from .optimization import adjust_task_weights as _adj
    return _adj(
      capital,
      labour_task_input,
      compute_task_input,
      task_compute_to_labour_ratio,
      capital_substitution,
      labour_substitution,
      capital_to_cognitive_share_ratio,
      compute_to_labour_share_ratio,
    )

  @staticmethod
  def compute_shares(
          capital,
          labour_task_input,
          compute_task_input,
          capital_task_weights,
          labour_task_weights,
          task_compute_to_labour_ratio,
          capital_substitution,
          labour_substitution,
      ):
    from .optimization import compute_shares as _shares
    return _shares(
      capital,
      labour_task_input,
      compute_task_input,
      capital_task_weights,
      labour_task_weights,
      task_compute_to_labour_ratio,
      capital_substitution,
      labour_substitution,
    )

  @staticmethod
  def ces_production_function(inputs, alphas, rho, tfp=1):
    from .optimization import ces_production_function as _ces
    return _ces(inputs, alphas, rho, tfp)

  @staticmethod
  def nested_ces_production_function(
    capital, cognitive_inputs,
    outer_weights, inner_weights,
    outer_rho, inner_rho,
    tfp=1):
    from .optimization import nested_ces_production_function as _nces
    return _nces(capital, cognitive_inputs, outer_weights, inner_weights, outer_rho, inner_rho, tfp)

  @staticmethod
  def first_index(condition):
    if np.any(condition):
      return np.argmax(condition)
    return None # TODO return np.nan

  def first_time(self, condition):
    idx = SimulateTakeOff.first_index(condition)
    if idx is None: return np.nan
    return self.index_to_time(idx)

  def time_to_index(self, t):
    return round((t - self.t_start) / self.t_step)

  def index_to_time(self, idx):
    return self.t_start + idx * self.t_step

  ###########################################################################

  def compute_metrics(self):
    self.compute_takeoff_metrics()
    self.compute_timeline_metrics()

  timeline_metrics = [
    'sub_agi_year',
    'agi_year',
    'automation_gns_20%',
    'automation_gns_100%',
    'automation_rnd_20%',
    'automation_rnd_100%',
    'rampup_start',
  ]

  def compute_timeline_metrics(self):
    unsorted_metrics = {}

    for th in [0.2, 1.0]:
      t_year_gns = self.first_time(self.frac_tasks_automated_goods >= th)
      unsorted_metrics[f'automation_gns_{int(th*100)}%'] = t_year_gns

      t_year_rnd = self.first_time(self.frac_tasks_automated_rnd >= th)
      unsorted_metrics[f'automation_rnd_{int(th*100)}%'] = t_year_rnd

    unsorted_metrics['sub_agi_year'] = self.sub_agi_year
    unsorted_metrics['agi_year']     = self.agi_year
    unsorted_metrics['rampup_start'] = self.rampup_start

    print(f"Ramp-up start time: {self.rampup_start}")

    self.timeline_metrics = {}
    for k in SimulateTakeOff.timeline_metrics:
      v = unsorted_metrics[k]
      self.timeline_metrics[k] = v if (v is not None) else np.nan

  def length_between_thresholds(
        self,
        series1,
        series2,
    ):
    """ Utility function to measure the amount of time between
        two thresholds being crossed
    """
    if not np.any(series1) or not np.any(series2):
      return np.nan
    idx1 = np.argmax(series1)
    idx2 = np.argmax(series2)
    return (idx2 - idx1) * self.t_step

  takeoff_metrics = [
    'full_automation_gns',
    'full_automation_rnd',
    'sub_agi_to_agi',
    'cog_output_multiplier',
    'gwp_growth',
  ]

  def compute_takeoff_metrics(self):
    """ Computes indicator metrics measuring length of AI takeoff
    """
    # Initialize takeoff metrics dict
    self.takeoff_metrics = {}

    # Time from AI that can perform 20% of tasks to AI that can perform 100%.

    self.takeoff_metrics["full_automation_gns"] = \
      self.length_between_thresholds(
          self.frac_tasks_automated_goods > 0.2,
          self.frac_tasks_automated_goods >= 1.,
      )

    self.takeoff_metrics["full_automation_rnd"] = \
      self.length_between_thresholds(
          self.frac_tasks_automated_rnd > 0.2,
          self.frac_tasks_automated_rnd >= 1.,
      )

    # Time from powerful sub-AGI to AGI
    self.takeoff_metrics['sub_agi_to_agi'] = self.agi_year - self.sub_agi_year if (self.agi_year is not None and self.sub_agi_year is not None) else np.nan

    # Years from "total cognitive output is 2X human cognitive output" to
    # "total cognitive output is 10X human cognitive output"
    self.takeoff_metrics["cog_output_multiplier"] = \
      self.length_between_thresholds(
          self.automation_multiplier_rnd > 2,
          self.automation_multiplier_rnd > 10,
      )

    # Time from 5% GWP growth to 20% GWP growth
    delta = int(1 / self.t_step)
    if self.t_idx > delta:
      self.gwp_growth = np.log(self.gwp[delta:self.t_idx] / self.gwp[:self.t_idx-delta])
      self.takeoff_metrics["gwp_growth"] = \
        self.length_between_thresholds(
            self.gwp_growth > 0.05,
            self.gwp_growth > 0.20,
        )
    else:
      self.gwp_growth = np.array([])
      self.takeoff_metrics["gwp_growth"] = np.nan

    # GWP doubling times
    self.compute_doubling_times()

  def compute_doubling_times(self):
    if len(self.gwp) < 2 or self.gwp[0] <= 0 or self.gwp[1] <= 0:
      self.doubling_times = []
      return
      
    self.doubling_times = [self.t_step / np.log2(self.gwp[1]/self.gwp[0])]

    if self.rampup_start is not None:
      reference_idx = self.time_to_index(self.rampup_start)
      for idx in range(reference_idx, len(self.timesteps)):
        if self.gwp[idx] > 2*self.gwp[reference_idx]:
          self.doubling_times.append(self.index_to_time(idx) - self.index_to_time(reference_idx))
          reference_idx = idx

    # Round doubling times
    self.doubling_times = [round(dt, 2) for dt in self.doubling_times]

    # We are only interested in the first five doubling times
    self.doubling_times = self.doubling_times[:5]

  ###########################################################################

  ## VISUALIZATION ##

  def plot(self, metric, plot_growth = False, new_figure=True, line_color='black', crop_after_full_automation = True, year_shift=0, t_cap=None):
    from .plotting import plot_model_metric
    return plot_model_metric(self, metric, plot_growth, new_figure, line_color, crop_after_full_automation, year_shift, t_cap)

  def _plot_vlines(self, line_color = 'black'):
    from .plotting import plot_vlines
    return plot_vlines(self, line_color=line_color)

  def plot_compute_decomposition(self, new_figure = True, crop_after_full_automation = True, crop_at_year = None, t_cap = None):
    from .plotting import plot_compute_decomposition
    return plot_compute_decomposition(self, new_figure, crop_after_full_automation, crop_at_year, t_cap)

  def plot_compute_decomposition_bioanchors_style(self, new_figure = True):
    from .plotting import plot_compute_decomposition_bioanchors_style
    return plot_compute_decomposition_bioanchors_style(self, new_figure)

  def get_summary_table(self):
    from .plotting import get_summary_table
    return get_summary_table(self)

  def display_summary_table(self):
    from .plotting import display_summary_table
    return display_summary_table(self)

  def get_takeoff_metrics(self):
    from .plotting import get_takeoff_metrics
    return get_takeoff_metrics(self)

  def display_takeoff_metrics(self):
    from .plotting import display_takeoff_metrics
    return display_takeoff_metrics(self)

  def plot_fractional_inputs(self):
    from .plotting import plot_fractional_inputs
    return plot_fractional_inputs(self)

  def plot_fraction_paths_overlay(self, save_path=None, t_cap=None):
    """Plot all non-goods fractional allocation paths over time (replicator).

    Goods fractions are excluded; we overlay the following shares:
      • frac_capital_hardware_rnd
      • frac_labour_hardware_rnd
      • frac_labour_software_rnd
      • frac_compute_hardware_rnd
      • frac_compute_software_rnd
      • frac_compute_training
    X-axis shows calendar years (shifted by +3 as in other plots) with tick
    marks every five years.
    
    Also creates individual plots for each fraction in the same folder.
    """
    from .plotting import _ensure_unique_legend

    series = {
      'K→Hardware R&D'   : self.frac_capital_hardware_rnd,
      'L→Hardware R&D'   : self.frac_labour_hardware_rnd,
      'L→Software R&D'   : self.frac_labour_software_rnd,
      'C→Hardware R&D'   : self.frac_compute_hardware_rnd,
      'C→Software R&D'   : self.frac_compute_software_rnd,
      'C→Training'       : self.frac_compute_training,
    }

    # Use t_cap_overlays if available, otherwise use the passed t_cap
    effective_t_cap = getattr(self, 't_cap_overlays', None) if hasattr(self, 't_cap_overlays') and self.t_cap_overlays is not None else t_cap

    # Build final cap year = min(model.t_cap + 3, effective_t_cap, t_cap) where provided
    cap_year = None
    if hasattr(self, 't_cap') and self.t_cap is not None:
      cap_year = self.t_cap + 3
    if effective_t_cap is not None:
      cap_year = effective_t_cap if cap_year is None else min(cap_year, effective_t_cap)
    if t_cap is not None:
      cap_year = t_cap if cap_year is None else min(cap_year, t_cap)

    # Apply cap if specified
    if cap_year is not None:
      idx_cap = min(self.time_to_index(cap_year), self.t_idx)
      x = self.timesteps[:idx_cap]
      series = {label: arr[:idx_cap] for label, arr in series.items()}
    else:
      x = self.timesteps

    # Create overlay plot
    plt.figure(figsize=(14,8), dpi=80)
    for label, arr in series.items():
      plt.plot(x, arr, label=label)

    plt.ylim(0, 1)
    plt.ylabel('Fraction of resource')
    plt.title('Allocation fractions (replicator dynamics)')

    # X-axis ticks every 5 years
    ax = plt.gca()
    ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))

    self._plot_vlines()
    _ensure_unique_legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.tight_layout()

    if save_path is not None:
      plt.savefig(save_path, dpi=300, bbox_inches='tight')
      plt.close()
      
      # Create individual plots for each fraction
      import os
      folder_path = os.path.dirname(save_path)
      
      # Define colors for individual plots
      colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown']
      
      for i, (label, arr) in enumerate(series.items()):
        plt.figure(figsize=(14,8), dpi=80)
        plt.plot(x, arr, color=colors[i % len(colors)], linewidth=2)
        
        # Set y-axis from 0 to the maximum value of this specific fraction
        max_val = np.max(arr)
        plt.ylim(0, max_val * 1.05)  # Add 5% padding above the max for better visualization
        plt.ylabel('Fraction of resource')
        plt.title(f'{label} over time')
        
        # X-axis ticks every 5 years
        ax = plt.gca()
        ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
        
        self._plot_vlines()
        _ensure_unique_legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
        plt.tight_layout()
        
        # Create filename for individual plot
        filename = label.replace('→', '_to_').replace(' ', '_').lower()
        individual_save_path = os.path.join(folder_path, f'{filename}.png')
        plt.savefig(individual_save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    return

  def save_csv_data(self, save_dir, t_cap=None):
    from .export import save_csv_data as _save
    return _save(self, save_dir, t_cap)

  def _load_shocks(self, shocks):
    from .shocks import load_shocks as _load
    return _load(shocks)

  def apply_shocks(self, t_idx):
    from .shocks import apply_shocks as _apply
    return _apply(self, t_idx)

  def _apply_shock(self, shock):
    from .shocks import apply_shock as _apply_one
    return _apply_one(self, shock)

  def plot_unemployment_rate(self, save_path=None, t_cap=None):
    from .plotting import plot_unemployment_rate
    return plot_unemployment_rate(self, save_path, t_cap)

  def _param_value(self, param, t_idx, t_year):
    """Return the value of a (potentially) time-varying parameter.

    Supported formats for *param*:
      • scalar (int/float) – interpreted as a constant value.
      • callable – called with *t_year* and its return value is used.
      • sequence (list/tuple/np.ndarray) – interpreted as one value per
        simulation step starting from *t_start*.  If the simulation runs
        longer than the provided sequence, the last element is repeated.
      • dict – keys are calendar years and the value for the latest year
        not greater than *t_year* is used (piece-wise constant).
    """
    # Constant scalar
    if np.isscalar(param):
      return param

    # Callable – let the user compute the value on the fly
    if callable(param):
      return param(t_year)

    # Sequence indexed by timestep
    if isinstance(param, (list, tuple, np.ndarray)):
      if t_idx < len(param):
        return param[int(t_idx)]
      # Past the end – keep the last value constant
      return param[-1]

    # Dict keyed by (calendar) year
    if isinstance(param, dict):
      if not param:
        raise ValueError("Time-series parameter dictionary is empty")
      years = sorted(param.keys())
      for y in reversed(years):
        if t_year >= y:
          return param[y]
      # If t_year precedes the earliest key, return the first value
      return param[years[0]]

    raise ValueError(f"Unsupported type for time-series parameter: {type(param)}")

  @staticmethod
  def replicator_step(F_prev, pi, kappa, dt, pi_clip=None):
    from .replicator import replicator_step as _rep
    return _rep(F_prev, pi, kappa, dt, pi_clip)


