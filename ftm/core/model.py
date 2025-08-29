import numpy as np
import inspect
import matplotlib.pyplot as plt
import pandas as pd
import math
import matplotlib.ticker as _mticker
import os
import sys
import plotly.graph_objects as go  # type: ignore  # Added for interactive overlay plots
from .energy import (
  EnergyPriceModel,
  energy_per_flop_joule,
  largest_run_energy_kwh,
  runtime_energy_kwh,
  electricity_cost_real,
)

from . import utils
from .utils import get_option, get_parameter_table, init_cli_arguments, handle_cli_arguments
from .unemployment import (
  VacancyMatchingParams,
  VacancyMatchingLabourMarket,
  compute_freed_labour_by_sector,
  second_pass_reallocate,
)
from .legacy_unemployment import (
  LegacyUnemploymentParams,
  LegacyUnemploymentModel,
)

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
      allocation_rule = 'replicator',  # 'replicator' or 'legacy'
      # --- NEW: cooldown parameters ---
      cooldown_payoff_scale = 0.5,
      cooldown_goods_boost = 0.0,
      
      # --- NEW: replicator dynamics parameters ---
      kappa_hardware = 0.1,
      kappa_labour = 0.1,
      kappa_compute = 0.3,
      # Stability clamp for payoff deltas in replicator step
      pi_clip = 5.0,
      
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
      unemployment_type: str = 'vacancy_matching',  # 'vacancy_matching' or 'legacy'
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
    self.unemployment_type = unemployment_type
    
    if self.unemployment_enabled:
      if unemployment_params is None:
        unemployment_params = {}
      
      if unemployment_type == 'legacy':
        # Use legacy unemployment model
        # Check if legacy-specific parameters are provided
        if hasattr(self, 'unemployment_params_legacy') and self.unemployment_params_legacy is not None:
          legacy_params = LegacyUnemploymentParams(**self.unemployment_params_legacy)
        else:
          # For legacy system, only use parameters that are valid for LegacyUnemploymentParams
          legacy_param_names = {
            'redeployment_rate', 'job_finding_base_rate', 'scarring_lambda',
            'displacement_k', 'displacement_mid', 'second_pass_enabled',
            'lambda_U'
          }
          legacy_params_dict = {k: v for k, v in unemployment_params.items() if k in legacy_param_names}
          legacy_params = LegacyUnemploymentParams(**legacy_params_dict)
        self.labour_market = LegacyUnemploymentModel(legacy_params, self.t_step)
      else:
        # Use vacancy matching model (default)
        vm_params = VacancyMatchingParams(**unemployment_params)
        self.labour_market = VacancyMatchingLabourMarket(vm_params, self.t_step)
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
    """ Initialize data requirements for goods and R&D tasks using Chinchilla scaling laws
    """
    
    # Compute Chinchilla parameters
    # k = (B*β / A*α)^(1/(α+β)) * 6^(-α/(α+β))
    # θ = α/(α+β)
    alpha = self.chinchilla_alpha
    beta = self.chinchilla_beta
    A = self.chinchilla_a
    B = self.chinchilla_b
    C_const = self.chinchilla_compute_const
    
    self.chinchilla_theta = alpha / (alpha + beta)
    self.chinchilla_k = ((B * beta) / (A * alpha)) ** (1.0 / (alpha + beta)) * \
                        (C_const ** (-alpha / (alpha + beta)))
    
    # Data requirements: D_*(τ) = k * τ^θ for each task (total data, no web/synthetic split)
    self.data_requirements_goods = self.chinchilla_k * (self.automation_training_flops_goods ** self.chinchilla_theta)
    self.data_requirements_rnd = self.chinchilla_k * (self.automation_training_flops_rnd ** self.chinchilla_theta)
    
    # Cumulative requirements for total data frontier
    self.cum_data_requirements_goods = np.cumsum(self.data_requirements_goods)
    self.cum_data_requirements_rnd = np.cumsum(self.data_requirements_rnd)
    
    # If enabled, split total requirements σ(p) into web vs synthetic using φ(p)
    if getattr(self, 'extended_data_model', False):
      p_goods = np.linspace(0.0, 1.0, len(self.data_requirements_goods))
      p_rnd   = np.linspace(0.0, 1.0, len(self.data_requirements_rnd))
      mode = getattr(self, 'phi_mode', 'power')
      if mode == 'exp':
        lam = getattr(self, 'phi_lambda', 2.0)
        denom = (1.0 - np.exp(-lam)) if lam != 0 else 1.0
        phi_g = (1.0 - np.exp(-lam * p_goods)) / denom
        phi_r = (1.0 - np.exp(-lam * p_rnd)) / denom
      else:
        xi = max(1e-12, float(getattr(self, 'phi_xi', 1.0)))
        phi_g = p_goods ** xi
        phi_r = p_rnd ** xi
      # Per-task requirements
      self.data_requirements_goods_synth = phi_g * self.data_requirements_goods
      self.data_requirements_goods_web   = (1.0 - phi_g) * self.data_requirements_goods
      self.data_requirements_rnd_synth   = phi_r * self.data_requirements_rnd
      self.data_requirements_rnd_web     = (1.0 - phi_r) * self.data_requirements_rnd
      # Cumulative Σ_S(p), Σ_W(p)
      self.cum_data_requirements_goods_synth = np.cumsum(self.data_requirements_goods_synth)
      self.cum_data_requirements_goods_web   = np.cumsum(self.data_requirements_goods_web)
      self.cum_data_requirements_rnd_synth   = np.cumsum(self.data_requirements_rnd_synth)
      self.cum_data_requirements_rnd_web     = np.cumsum(self.data_requirements_rnd_web)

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
        - self.frac_compute_training[0] - self.frac_compute_data[0]

    # Initialize cool-down state
    self.cooldown[0] = False
    
    # Initialize ROI tracking
    self.roi_ai_yearly[0] = np.inf
    self.roi_below_years[0] = 0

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
    """ Compute the marginal cost in FLOP/token based on current data stock
    """
    if total_data <= self.d_net:
      return self.kappa_0
    else:
      return self.kappa_1 * ((total_data / self.d_net) ** self.gamma_data)

  def _approx_pi_compute_data(self, t_idx):
    """ Approximate the marginal return on data investment using the chain rule
    """
    if t_idx == 0:
      return 0.0
      
    i = t_idx - 1

    # 1) Compute-bound vs data-bound tasks using TOTAL data only
    automatable_from_compute_goods = np.sum(self.automation_training_flops_goods < self.biggest_training_run[i])
    
    if getattr(self, 'extended_data_model', False):
      idx_w = np.searchsorted(self.cum_data_requirements_goods_web,   self.data_web[i],       side='right')
      idx_s = np.searchsorted(self.cum_data_requirements_goods_synth, self.data_synthetic[i], side='right')
      automatable_from_data_goods = min(idx_w, idx_s)
    else:
      automatable_from_data_goods = np.searchsorted(self.cum_data_requirements_goods, self.data_total[i], side='right')
 
    AT_now = min(automatable_from_compute_goods, automatable_from_data_goods)
    if AT_now <= 0:
      return 0.0

    # If compute binds, data has no marginal value
    if automatable_from_compute_goods <= automatable_from_data_goods:
      return 0.0

    # Get the marginal total data requirement for the next task
    if AT_now < len(self.data_requirements_goods):
      sigma_bind = self.data_requirements_goods[min(AT_now, len(self.data_requirements_goods)-1)]
    else:
      return 0.0
      
    if sigma_bind <= 0:
      return 0.0

    # 2) Local finite-difference: output with AT and AT+1 at previous budgets
    L_budget = max(1e-12, self.labour_goods[i])
    C_budget = max(1e-12, self.compute_goods[i])
    eta = self.task_compute_to_labour_ratio_goods[i]
    AT_plus = min(AT_now + 1, len(self.labour_task_weights_goods))

    # Current allocation
    L_in, C_in = SimulateTakeOff.solve_allocation(
      L_budget, C_budget, self.labour_task_weights_goods,
      self.labour_substitution_goods, eta, AT_now)
    task_in = L_in + eta * C_in
    Y = SimulateTakeOff.nested_ces_production_function(
      self.capital_goods[i], task_in,
      self.capital_task_weights_goods, self.labour_task_weights_goods,
      self.capital_substitution_goods, self.labour_substitution_goods,
      self.tfp_goods[i])

    # AT+1 allocation
    L_in2, C_in2 = SimulateTakeOff.solve_allocation(
      L_budget, C_budget, self.labour_task_weights_goods,
      self.labour_substitution_goods, eta, AT_plus)
    task_in2 = L_in2 + eta * C_in2
    Y2 = SimulateTakeOff.nested_ces_production_function(
      self.capital_goods[i], task_in2,
      self.capital_task_weights_goods, self.labour_task_weights_goods,
      self.capital_substitution_goods, self.labour_substitution_goods,
      self.tfp_goods[i])

    dGWP_dAT = (Y2 - Y) * self.output_to_gwp_factor
    if dGWP_dAT <= 0:
      return 0.0

    # 3) Chain rule to per-FLOP payoff
    # If we still have web data capacity, treat marginal token as web (no compute cost)
    if (not getattr(self, 'extended_data_model', False)) and (self.data_web[i] < self.d_net):
      kappa = 0.0
    else:
      # Otherwise, marginal tokens are synthetic; cost depends on synthetic stock
      kappa = self._kappa_tokens(self.data_synthetic[i])
      
    if not np.isfinite(kappa) or kappa < 0:
      return 0.0

    pi_raw = dGWP_dAT * (1.0 / sigma_bind) * (1.0 / kappa) if kappa > 0 else 0.0

    # 4) Dimensionless normalization (elasticity-like)
    G = max(self.gwp[i], 1e-12)
    if getattr(self, 'extended_data_model', False):
      Cused = max(self.compute_data[i], 1e-12)
    else:
      Cused = max(self.compute[i], 1e-12)
    pi_hat = pi_raw * (Cused / G)

    return float(max(pi_hat, 0.0))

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
    self.compute_software_rnd_experiments[t_idx] = self.hardware[t_idx] ** self.compute_software_rnd_experiments_efficiency
    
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
    """Allocate capital, labour and compute shares using replicator dynamics.

    This early-return block completely replaces the historical *ramp-up / cool-down*
    mechanism and the fixed exponential growth-rate heuristics.  The old code
    that follows is now dead-code and will never run – we keep it only to
    minimise the diff size for the moment.
    """

    # ------------------------------------------------------------------
    # Decide which allocation rule to apply
    # ------------------------------------------------------------------
    if self.allocation_rule != 'replicator':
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
      self.compute_share_goods[idx_prev],
      self.compute_share_hardware_rnd[idx_prev],
      pi_compute_sw,
      pi_train,
      pi_data,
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
    self.frac_compute_data[t_idx]         = (F_cmp_new[4] if getattr(self, 'data_addon_enabled', True) else 0.0)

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
      """
      Solve the input allocation problem for
      L = Labour budget
      C = Compute budget
      β = task weights
      ρ = labour / capital substitution parameter
      η = compute / labour substitution ratio
      AT = number of automatable tasks

      See description of solution at the end of the notebook
      We assume that
        * η is monotonically decreasing on its index.
        * task 0 is automatable
      """

      # Check assumptions
      assert np.all(np.diff(η) <= 0.)
      assert AT > 0

      # Preprocessing parameters
      N = len(β)
      σ = 1. / (1.-ρ)

      # Precompute partial sums

      # np.sum(β[I:]**σ)
      sums_β = np.zeros(N + 1)
      sums_β[:-1] = np.cumsum(β[::-1]**σ)[::-1]

      # np.sum(β[:I]**σ * η[:I]**(σ-1))
      sums_β_η = np.zeros(N + 1)
      sums_β_η[1:] = np.cumsum(β[:]**σ * η[:]**(σ-1))

      # Iterate over critical indices
      for I in range(AT):
        # Initialize
        labour_input_task = np.zeros(N)
        compute_input_task = np.zeros(N)

        ## Equation 20
        A = η[I]**σ * sums_β[I]
        B = sums_β_η[I]
        compute_input_task[I] =\
          (C*A - L*B) / (A + η[I]*B)

        ## Equation 18
        labour_input_task[I] =\
          (L + η[I]*compute_input_task[I]) \
          * (β[I]**σ / sums_β[I]) \
          - η[I]*compute_input_task[I]

        if labour_input_task[I] >= 0:
          ## Equation 17
          labour_input_task[I+1:] =\
            (L + η[I]*compute_input_task[I]) \
            * (β[I+1:]**σ / sums_β[I])

          ## Equation 14
          Z = sums_β_η[I+1]
          compute_input_task[:I] =\
            (C + labour_input_task[I]/η[I]) \
            * β[:I]**σ * η[:I]**(σ-1) / Z

          if I > 0 and compute_input_task[I] < 0:
              compute_input_task[I:] = 0
              compute_input_task[:I] =\
            C \
            * β[:I]**σ * η[:I]**(σ-1) / sums_β_η[I]

              labour_input_task[:I] = 0
              labour_input_task[I:] =\
            L \
            * (β[I:]**σ / sums_β[I])

          break
      else:
        # The critical index is the last one
        I = AT-1

        # Initialize
        labour_input_task = np.zeros(N)
        compute_input_task = np.zeros(N)

        ## Equations 14 & 15
        Z = sums_β_η[I+1]
        compute_input_task[:I+1] =\
          C * β[:I+1]**σ * η[:I+1]**(σ-1) / Z

        ## We assume LI = 0
        labour_input_task[I] = 0

        ## Equation 22
        labour_input_task[I+1:] =\
          L * (β[I+1:]**σ / sums_β[I+1])

      # Fix rounding error
      if np.all(labour_input_task==0):
        labour_input_task[-1] = L

      return labour_input_task, compute_input_task

  @staticmethod
  def odds_to_probs(o):
    """ Stable implementation of conversion between odds and probs
    """
    # For small outputs the odds are approx equal to the probs
    if o < 1e-10:
      p = o
      p_not = 1.-p
    # For big outputs the odds can be approx like this
    elif o > 1e10:
      p = 1 - 1/o
      p_not = 1/o
    else:
      p = 1/(1+1/o)
      p_not = 1.-p

    assert 0. <= p <= 1., f"o = {o}, p = {p}"
    assert 0. <= p_not <= 1., f"o = {o}, p_not = {p_not}"
    if o > 0:
      assert np.abs(p/p_not / o - 1.) < 1e-4
    return p, p_not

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
    """ Computes the task weights that would result in a
        target capital_to_labour_share_ratio and compute_to_labour_share_ratio of the economy
    """

    # Compute inner task weights

    task_input = \
      labour_task_input + \
      task_compute_to_labour_ratio*compute_task_input

    labour_share = np.sum(
      labour_task_input * \
      task_input**(labour_substitution-1)
    )

    compute_share = np.sum(
      task_compute_to_labour_ratio * \
      compute_task_input * \
      task_input**(labour_substitution-1)
    )

    assert np.all(compute_task_input[1:] == 0.)
    assert labour_task_input[0] == 0.
    compute_to_labour_task_weight_ratio = \
      compute_to_labour_share_ratio * labour_share / compute_share

    compute_task_weight, labour_task_weight = \
      SimulateTakeOff.odds_to_probs(compute_to_labour_task_weight_ratio)

    n_labour_tasks = len(labour_task_input)-1
    inner_task_weights = \
      np.array([compute_task_weight] +
               [labour_task_weight for i in range(n_labour_tasks)]
               )

    # Compute outer task weights
    cognitive_input = \
      SimulateTakeOff.ces_production_function(
          task_input,
          inner_task_weights,
          labour_substitution
        )

    capital_share = capital**capital_substitution
    cognitive_share = cognitive_input**capital_substitution

    capital_to_cognitive_task_weight_ratio = \
      capital_to_cognitive_share_ratio * cognitive_share / capital_share

    capital_task_weight, cognitive_task_weight = \
      SimulateTakeOff.odds_to_probs(capital_to_cognitive_task_weight_ratio)
    outer_task_weights = np.array([capital_task_weight, cognitive_task_weight])

    return outer_task_weights, inner_task_weights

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

    # Compute inputs
    task_input = \
      labour_task_input + \
      compute_task_input*task_compute_to_labour_ratio

    cognitive_input = \
      SimulateTakeOff.ces_production_function(
          task_input,
          labour_task_weights,
          labour_substitution
        )

    # Compute capital and cognitive shares
    capital_task_weight = capital_task_weights[0]
    cognitive_task_weight = capital_task_weights[1]

    capital_share = capital_task_weight*capital**capital_substitution
    cognitive_share = cognitive_task_weight*cognitive_input**capital_substitution

    sum = capital_share + cognitive_share
    capital_share /= sum
    cognitive_share /=sum

    # Compute labour and compute shares
    labour_share = np.sum(labour_task_weights \
                   * labour_task_input \
                   * task_input**(labour_substitution-1))

    compute_share = np.sum(labour_task_weights \
                    * compute_task_input*task_compute_to_labour_ratio \
                    * task_input**(labour_substitution-1))

    sum = labour_share + compute_share
    labour_share /= sum
    compute_share /= sum

    labour_share *= cognitive_share
    compute_share *= cognitive_share

    return capital_share, cognitive_share, labour_share, compute_share

  def ces_production_function(inputs, alphas, rho, tfp=1):
    return tfp*np.sum(alphas*(inputs**rho) / alphas.sum())**(1./rho)

  def nested_ces_production_function(
    capital, cognitive_inputs,
    outer_weights, inner_weights,
    outer_rho, inner_rho,
    tfp=1):

    cognitive_output = SimulateTakeOff.ces_production_function(
      cognitive_inputs,
      inner_weights,
      inner_rho
    )

    production = tfp*SimulateTakeOff.ces_production_function(
      np.array([capital, cognitive_output]),
      outer_weights,
      outer_rho
    )

    return production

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
    self.takeoff_metrics['sub_agi_to_agi'] = self.agi_year - self.sub_agi_year if (self.agi_year is not None) else np.nan

    # Years from "total cognitive output is 2X human cognitive output" to
    # "total cognitive output is 10X human cognitive output"
    self.takeoff_metrics["cog_output_multiplier"] = \
      self.length_between_thresholds(
          self.automation_multiplier_rnd > 2,
          self.automation_multiplier_rnd > 10,
      )

    # Time from 5% GWP growth to 20% GWP growth
    delta = int(1 / self.t_step)
    self.gwp_growth = np.log(self.gwp[delta:self.t_idx] / self.gwp[:self.t_idx-delta])
    self.takeoff_metrics["gwp_growth"] = \
      self.length_between_thresholds(
          self.gwp_growth > 0.05,
          self.gwp_growth > 0.20,
      )

    # GWP doubling times
    self.compute_doubling_times()

  def compute_doubling_times(self):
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
    """ Plot a metric over time.
        Eg gwp, compute, capital, labour, hardware_efficiency, software, hardware
    """
    x = self.timesteps

    if crop_after_full_automation:
      full_automation_year = self.timeline_metrics['automation_gns_100%']

      idx_end = min(self.time_to_index(full_automation_year+5), self.t_idx) \
                if not np.isnan(full_automation_year) and crop_after_full_automation else self.t_idx
      x = x[:idx_end]
      y = getattr(self, metric)[:idx_end]

    # Apply t_cap if specified
    if t_cap is not None:
      idx_cap = min(self.time_to_index(t_cap), self.t_idx)
      x = x[:idx_cap]
      y = y[:idx_cap]

    if plot_growth:
      # Plot annual growth
      delta = int(1 / self.t_step)
      x = x[delta:]
      y = np.log(y[delta:] / y[:-delta])

    if new_figure:
      plt.figure(figsize=(14, 8), dpi=80)
    #if not plot_growth:
    plt.yscale('log')
    plt.plot(x, y, color = line_color)
    if plot_growth:
      plt.title(f"{metric} growth over time")
    else:
      plt.title(f"{metric} over time")

    self._plot_vlines(line_color = line_color)

    # Shift x-axis labels without moving data
    if year_shift != 0:
      ax = plt.gca()
      ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + year_shift)}"))
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))

  def _plot_vlines(self, line_color = 'black'):
    rampup_start = self.timeline_metrics.get('rampup_start')
    if rampup_start is not None and not np.isnan(rampup_start):
      plt.axvline(rampup_start,
                linestyle='dotted',
                color='red',
                label='Wake up')

    rampup_mid = getattr(self, 'rampup_mid', None)
    if rampup_mid is not None:
      plt.axvline(self.rampup_mid,
                linestyle='-.',
                color=line_color,
                label='20% automation')

    if not np.isnan(self.timeline_metrics['automation_gns_100%']):
      plt.axvline(self.timeline_metrics['automation_gns_100%'],
                linestyle='dashed',
                color=line_color,
                label='100% automation')

    # Cool-down start vertical line
    if getattr(self, 'cooldown_start', None) is not None:
      plt.axvline(self.cooldown_start,
                linestyle='solid',
                color=line_color,
                label='Cool-down')

    # New: always draw 20% automation for Goods using timeline_metrics
    try:
      auto20 = self.timeline_metrics.get('automation_gns_20%')
    except Exception:
      auto20 = None
    if auto20 is not None and not np.isnan(auto20):
      plt.axvline(auto20,
                linestyle='-.',
                color=line_color,
                label='20% automation')

    # Add shock vertical lines
    if hasattr(self, 'shocks') and self.shocks:
      for shock in self.shocks:
        name = str(shock.get('name', '')).strip()
        year = shock.get('year')
        enabled = shock.get('enabled', False)
        
        if enabled and year is not None:
          plt.axvline(year,
                    linestyle=':',
                    color='purple',
                    alpha=0.7,
                    label=f'Shock: {name}')

  def plot_compute_decomposition(self, new_figure = True, crop_after_full_automation = True, crop_at_year = None, t_cap = None):
    """ Show the growth of the factors that drive compute
    """

    if new_figure:
      plt.figure(figsize=(14, 8), dpi=80)

    full_automation_year = self.timeline_metrics['automation_gns_100%']

    start_idx = 0
    reference_idx = self.time_to_index(self.rampup_start) if self.rampup_start is not None else 0
    if crop_at_year is not None:
      end_idx = self.time_to_index(crop_at_year)
    elif t_cap is not None:
      end_idx = min(self.time_to_index(t_cap), self.t_idx)
    else:
      end_idx = min(self.time_to_index(full_automation_year+5), self.t_idx) if not np.isnan(full_automation_year) and crop_after_full_automation else self.t_idx

    plt.plot(self.timesteps[start_idx:end_idx], self.compute_investment[start_idx:end_idx]/self.compute_investment[reference_idx], label='$ on FLOP globally', color = 'blue')
    plt.plot(self.timesteps[start_idx:end_idx], self.hardware_performance[start_idx:end_idx]/self.hardware_performance[reference_idx], label='Hardware (FLOP/$)', color = 'orange')
    plt.plot(self.timesteps[start_idx:end_idx], self.software[start_idx:end_idx]/self.software[reference_idx], label='Software (2020-FLOP per FLOP)', color = 'green')
    plt.plot(self.timesteps[start_idx:end_idx], self.frac_compute_training[start_idx:end_idx]/self.frac_compute_training[reference_idx], label='Fraction global FLOP on training', color = 'red')

    plt.yscale('log')

    self._plot_vlines()

    # Plot horizontal lines showing each order of magnitude
    high = max(
            self.frac_compute_training[end_idx-1]/self.frac_compute_training[reference_idx],
            self.software[end_idx-1]/self.software[reference_idx],
            self.hardware_performance[end_idx-1]/self.hardware_performance[reference_idx],
            self.compute_investment[end_idx-1]/self.compute_investment[reference_idx]
            )
    low = min(
            self.frac_compute_training[start_idx]/self.frac_compute_training[reference_idx],
            self.software[start_idx]/self.software[reference_idx],
            self.hardware_performance[start_idx]/self.hardware_performance[reference_idx],
            self.compute_investment[start_idx]/self.compute_investment[reference_idx]
            )
    for oom in range(math.floor(np.log10(low)), math.ceil(np.log10(high))):
      plt.axhline(10**oom, linestyle='dotted', color='black',)

    if new_figure:
      plt.title(f"Compute increase decomposition")
      plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
      plt.tight_layout()

    # Super hacky
    return {
      'start_idx': start_idx,
      'reference_idx': reference_idx,
      'end_idx': end_idx,
    }

  def plot_compute_decomposition_bioanchors_style(self, new_figure = True):
    """ Show the growth of the factors that drive compute in the style of the Bio Anchors report
    """

    if new_figure:
      plt.figure(figsize=(14, 8), dpi=80)

    reference_idx = 0

    training_investment = self.compute_investment * self.frac_compute_training

    plt.plot(self.timesteps, training_investment/training_investment[reference_idx], label = 'Training compute investment', color = 'purple')
    plt.plot(self.timesteps, self.hardware_performance/self.hardware_performance[reference_idx], label = 'Hardware performance', color = 'orange')
    plt.plot(self.timesteps, self.software/self.software[reference_idx], label = 'Software', color = 'green')

    plt.yscale('log')

    utils.draw_oom_lines()

    if new_figure:
      plt.title(f"Compute increase decomposition")
      plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
      plt.tight_layout()

  def get_summary_table(self):
    summary_table = []

    prerampup = np.mean([self.t_start, self.rampup_start]) if self.rampup_start is not None else None
    raw_metrics = ['biggest_training_run', 'frac_tasks_automated_goods', 'frac_tasks_automated_rnd']
    doubling_time_metrics = ['hardware_performance', 'software', 'compute_investment', 'frac_compute_training', 'gwp', 'capital', 'labour', 'tfp_rnd', "rnd_input_software", "cumulative_rnd_input_software"]

    for period, t in {'prerampup': prerampup,
                      'rampup start': self.rampup_start,
                      'mid rampup': self.rampup_mid,
                      'full economic automation': self.timeline_metrics['automation_gns_100%']}.items() :

      if t is None or np.isnan(t):
        summary_row = {
          'period' : period,
          'year' : np.nan,
        }

        for raw_metric in raw_metrics:
          summary_row[f"{raw_metric}"] = np.nan

        for doubling_time_metric in doubling_time_metrics:
          summary_row[f"{doubling_time_metric} growth rate"] = np.nan
          summary_row[f"{doubling_time_metric} doubling time"] = np.nan

        summary_table.append(summary_row)
        continue

      idx = self.time_to_index(t)
      t = self.index_to_time(idx)
      t_end = t + 1
      idx_end = self.time_to_index(t_end)

      # If the [idx, idx_end] interval falls outside our simulation, move it to the left
      if idx_end >= len(self.timesteps):
        diff = idx_end - (len(self.timesteps) - 1)
        idx -= diff
        idx_end -= diff

      summary_row = {
        'period' : period,
        'year' : t,
      }

      # Auxiliary functions
      dt = lambda s : 1 / np.log2(s[idx_end]/s[idx]) \
                      if np.log2(s[idx_end]/s[idx]) != 0 else np.nan

      gr = lambda s : np.log(s[idx_end] / s[idx])

      for raw_metric in raw_metrics:
        summary_row[f"{raw_metric}"] = getattr(self, raw_metric)[idx]

      for doubling_time_metric in doubling_time_metrics:
        summary_row[f"{doubling_time_metric} growth rate"] = gr(getattr(self, doubling_time_metric))
        summary_row[f"{doubling_time_metric} doubling time"] = dt(getattr(self, doubling_time_metric))

      summary_table.append(summary_row)

    summary_table = pd.DataFrame(summary_table)

    return summary_table

  def display_summary_table(self):
    print(self.get_summary_table())

  def get_takeoff_metrics(self):
    metrics_df = pd.DataFrame(self.takeoff_metrics, index = [0])
    metrics_df["doubling times"] = repr(self.doubling_times[:4])
    return metrics_df

  def display_takeoff_metrics(self):
    print(self.get_takeoff_metrics())

  def plot_fractional_inputs(self):
    fracs = {
      'capital_fracs': {
        'frac_capital_hardware_rnd': self.frac_capital_hardware_rnd,
      },

      'compute_fracs': {
        'frac_compute_hardware_rnd': self.frac_compute_hardware_rnd,
        'frac_compute_software_rnd': self.frac_compute_software_rnd,
        'frac_compute_training': self.frac_compute_training,
      },

      'gwp_fracs': {
        'frac_gwp_compute': self.frac_gwp_compute,
      },

      'labour_fracs': {
        'frac_labour_hardware_rnd': self.frac_labour_hardware_rnd,
        'frac_labour_software_rnd': self.frac_labour_software_rnd,
      },
    }

    agi_idx = self.time_to_index(self.timeline_metrics['automation_gns_100%'] + 5)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_index = 0

    x_vals = self.timesteps.data[:agi_idx]

    for type_index, frac_list in enumerate(fracs.values()):
      plt.subplot(len(fracs.values()), 1, type_index + 1)

      max_frac_val = 0.0
      for name, frac in frac_list.items():
        y_vals = frac.data[:agi_idx]
        plt.plot(x_vals, y_vals, label=name, color=colors[color_index])
        color_index += 1
        if len(y_vals):
          max_frac_val = max(max_frac_val, np.max(y_vals))

      # Cap y-axis slightly above the maximum observed fraction (never above 1)
      y_max = max_frac_val * 1.05 if max_frac_val > 0 else 1.0
      y_max = min(1.0, y_max)
      plt.ylim(0, y_max)

      # Show x-ticks every 5 years for clarity
      ax = plt.gca()
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))

      plt.legend()

    # Set the title for the whole plot
    plt.suptitle('Fractional inputs')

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
    """Runge–Kutta-4 step for the replicator ODE.

    Parameters
    ----------
    F_prev : np.ndarray
        Current allocation shares (must sum to 1).
    pi : np.ndarray
        Marginal-return indices for the same uses (dimension-matched to *F_prev*).
        They are treated as *constant over the interval dt* – a good approximation
        when dt is small (≤0.1 yr in all our default runs).
    kappa : float
        Speed parameter.
    dt : float
        Timestep length.

    Returns
    -------
    np.ndarray
        Updated allocation vector, renormalised to sum exactly to 1 and clipped
        to the [0,1] simplex for numerical safety.
    """
    # Ensure numpy arrays of float64 for downstream stability
    F_prev = np.asarray(F_prev, dtype=float)
    pi     = np.asarray(pi,     dtype=float)

    if pi_clip is not None:
      # Clip payoff deviations to prevent extreme flows
      mean_pi = float(np.dot(F_prev, pi))
      pi = np.clip(pi, mean_pi - pi_clip, mean_pi + pi_clip)

    def _dFdt(F):
      bar_pi = np.dot(F, pi)
      return kappa * (pi - bar_pi) * F

    k1 = _dFdt(F_prev)
    k2 = _dFdt(F_prev + 0.5 * dt * k1)
    k3 = _dFdt(F_prev + 0.5 * dt * k2)
    k4 = _dFdt(F_prev +       dt * k3)

    F_new = F_prev + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)

    # Numerical clean-up: keep inside simplex and avoid exact zeros
    F_new = np.clip(F_new, 0.0, None)
    s = F_new.sum()
    if not np.isfinite(s) or s <= 0:
      # Fallback to previous vector to avoid NaNs
      F_new = np.clip(F_prev, 0.0, None)
      s = F_new.sum()
    eps = 1e-12
    F_new = (F_new + eps) / (s + eps * F_new.size)
    return F_new

  # -------------------------------------------------------------------------
  # Inside allocate_fractional_inputs: replace fixed growth with replicator.
  # -------------------------------------------------------------------------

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

    # Apply effective_t_cap if specified
    if effective_t_cap is not None:
      idx_cap = min(self.time_to_index(effective_t_cap), self.t_idx)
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
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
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
        plt.tight_layout()
        
        # Create filename for individual plot
        filename = label.replace('→', '_to_').replace(' ', '_').lower()
        individual_save_path = os.path.join(folder_path, f'{filename}.png')
        plt.savefig(individual_save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    return

  def save_csv_data(self, save_dir, t_cap=None):
    """Save CSV files with GWP, largest training run, automation levels, and unemployment data.
    
    Creates CSV files with data for all timesteps from beginning to t_cap:
    - gwp_data.csv: Year and GWP values
    - largest_training_run_data.csv: Year and largest training run values  
    - automation_levels_data.csv: Year, goods automation %, and R&D automation %
    - unemployment_data.csv: Year and unemployment rate % (if unemployment enabled)
    """
    import os
    
    # Use t_cap_overlays if available, otherwise use the passed t_cap
    effective_t_cap = getattr(self, 't_cap_overlays', None) if hasattr(self, 't_cap_overlays') and self.t_cap_overlays is not None else t_cap
    
    # Apply effective_t_cap if specified
    if effective_t_cap is not None:
      idx_cap = min(self.time_to_index(effective_t_cap), self.t_idx)
      years = self.timesteps[:idx_cap]
      gwp_data = self.gwp[:idx_cap]
      training_run_data = self.biggest_training_run[:idx_cap]
      goods_automation = self.frac_tasks_automated_goods[:idx_cap] * 100
      rnd_automation = self.frac_tasks_automated_rnd[:idx_cap] * 100
      if self.unemployment_enabled:
        unemployment_rate = self.U[:idx_cap] / (self.labour[:idx_cap] + self.U[:idx_cap]) * 100
    else:
      years = self.timesteps
      gwp_data = self.gwp
      training_run_data = self.biggest_training_run
      goods_automation = self.frac_tasks_automated_goods * 100
      rnd_automation = self.frac_tasks_automated_rnd * 100
      if self.unemployment_enabled:
        unemployment_rate = self.U / (self.labour + self.U) * 100
    
    # Use all timesteps instead of filtering for round years only
    # Shift years by +3
    years_shifted = years + 3
    
    # Round automation percentages to integers
    goods_automation_rounded = np.round(goods_automation).astype(int)
    rnd_automation_rounded = np.round(rnd_automation).astype(int)
    if self.unemployment_enabled:
      unemployment_rate_rounded = np.round(unemployment_rate, 1)  # Round to 1 decimal place
    
    # Format training run values to 3 significant digits in scientific notation
    training_formatted = [f"{val:.2e}" for val in training_run_data]
    
    # Create DataFrames
    gwp_df = pd.DataFrame({
      'Year': years_shifted,
      'GWP': gwp_data
    })
    
    training_run_df = pd.DataFrame({
      'Year': years_shifted,
      'Largest_Training_Run': training_formatted
    })
    
    automation_df = pd.DataFrame({
      'Year': years_shifted,
      'Goods_Automation_Percent': goods_automation_rounded,
      'RND_Automation_Percent': rnd_automation_rounded
    })

    # OPEX CSVs
    opex_df = pd.DataFrame({
      'Year': years_shifted,
      'Electricity_Price_$per_kWh': self.electricity_price_per_kwh[:len(years_shifted)],
      'Energy_per_FLOP_Joule': self.energy_per_flop_joule[:len(years_shifted)],
      'Largest_Training_Energy_kWh': self.largest_training_energy_kwh[:len(years_shifted)],
      'Largest_Training_Electricity_Cost_2024$': self.largest_training_electricity_cost_real[:len(years_shifted)],
      'Runtime_Energy_kWh': self.runtime_energy_kwh[:len(years_shifted)],
      'Runtime_Electricity_Cost_2024$': self.runtime_electricity_cost_real[:len(years_shifted)],
    })
    
    # Save CSV files
    gwp_df.to_csv(os.path.join(save_dir, 'gwp_data.csv'), index=False)
    training_run_df.to_csv(os.path.join(save_dir, 'largest_training_run_data.csv'), index=False)
    automation_df.to_csv(os.path.join(save_dir, 'automation_levels_data.csv'), index=False)
    opex_df.to_csv(os.path.join(save_dir, 'opex_data.csv'), index=False)
    
    # Save unemployment data if enabled
    if self.unemployment_enabled:
      unemployment_df = pd.DataFrame({
        'Year': years_shifted,
        'Unemployment_Rate_Percent': unemployment_rate_rounded
      })
      unemployment_df.to_csv(os.path.join(save_dir, 'unemployment_data.csv'), index=False)
    
    print(f"CSV files saved to: {save_dir}")

  
  def _load_shocks(self, shocks):
    """Normalise the *shocks* argument to a list of dictionaries.

    Accepts:
      • None → return empty list
      • str  → treated as path to a CSV file with columns *name*, *year*, ...
      • list[dict] → returned as-is
    """

    if shocks is None:
      return []

    if isinstance(shocks, str):
      if os.path.isfile(shocks):
        df = pd.read_csv(shocks)
        return df.to_dict(orient='records')
      else:
        raise ValueError(f"Shocks file '{shocks}' not found")

    if isinstance(shocks, list):
      return shocks

    raise TypeError("'shocks' must be None, a CSV path or a list of dictionaries")


  def apply_shocks(self, t_idx):
    """Apply shocks whose scheduled year has been reached.

    Each shock dictionary must contain at least *name*, *year*, and *enabled* keys.
    Only shocks with *enabled*=True are applied. An internal set ensures each
    shock is executed only once.
    """
    if not self.shocks:
      return  # fast-exit when no shocks registered

    if not hasattr(self, '_shocks_applied'):
      self._shocks_applied = set()

    t_year = self.index_to_time(t_idx)

    for shock in self.shocks:
      name = str(shock.get('name', '')).strip()
      year = shock.get('year')
      enabled = shock.get('enabled', False)  # default to False if not specified

      if not enabled:
        continue  # skip disabled shocks

      if name in self._shocks_applied:
        continue  # already triggered

      if year is not None and t_year >= year:
        self._apply_shock(shock)
        self._shocks_applied.add(name)


  def _apply_shock(self, shock):
    """Dispatch shock implementation based on its *name* field."""

    name_lc = str(shock.get('name', '')).lower()
    print("Applying shock: ", name_lc)

    # ---------------------------------------------------------------
    # Algorithmic breakthrough – reduce training FLOP requirements and double software returns
    # ---------------------------------------------------------------
    if 'algorithmic' in name_lc:
      ooms = float(shock.get('ooms'))  # orders of magnitude reduction
      factor = 10 ** (-ooms)

      # -------------------------------------------------------------
      # 1. Snapshot the pre-shock automation curves (training FLOPs per task)
      # -------------------------------------------------------------
      old_training_goods = self.automation_training_flops_goods.copy()
      old_training_rnd   = self.automation_training_flops_rnd.copy()

      # -------------------------------------------------------------
      # 2. Apply breakthrough: rescale headline requirement & rebuild curves
      # -------------------------------------------------------------
      self.full_automation_requirements_training *= factor
      
      # -------------------------------------------------------------
      # 3. Apply software returns multiplier after the shock
      # -------------------------------------------------------------
      software_multiplier = shock.get('software_multiplier', 1.0)  # default to no change if not specified
      self.software_returns *= software_multiplier
      
      self.process_automation_costs()  # regenerates *all* derived arrays

      # -------------------------------------------------------------
      # 3. Save comparison plots (before vs after) to the standard plot folder
      # -------------------------------------------------------------
      try:
        import matplotlib.pyplot as plt
        from ftm.core.utils import get_option  # local import to avoid cycles
        import os, numpy as np

        plot_dir = get_option('plot_dir', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'plots')))
        os.makedirs(plot_dir, exist_ok=True)

        def _plot_curve(old, new, fname, title):
          idx = np.arange(len(old))
          plt.figure(figsize=(10, 6))
          plt.plot(idx, old, label='Before shock')
          plt.plot(idx, new, label='After shock')
          plt.yscale('log')
          plt.xlabel('Task index')
          plt.ylabel('Training FLOPs')
          plt.title(title)
          plt.legend()
          plt.tight_layout()
          plt.savefig(os.path.join(plot_dir, fname), dpi=300, bbox_inches='tight')
          plt.close()

        # Determine destination directory identical to the one used for the
        # usual plots (folder named after *title* when provided).
        import re
        title_attr = getattr(self, 'title', None)
        if title_attr:
          safe_title = re.sub(r'[\W]+', '_', title_attr)
        else:
          safe_title = 'plots'
        plot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', safe_title))
        os.makedirs(plot_dir, exist_ok=True)

        idx = np.arange(len(old_training_goods))

        # --- BEFORE plot (goods) ---
        plt.figure(figsize=(10, 6))
        plt.plot(idx, old_training_goods, color='blue')
        plt.yscale('log'); plt.xlabel('Task index'); plt.ylabel('Training FLOPs')
        plt.title('Automation training FLOPs – GOODS (before shock)')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'automation_thresholds_before.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # --- AFTER plot (goods) ---
        plt.figure(figsize=(10, 6))
        plt.plot(idx, self.automation_training_flops_goods, color='green')
        plt.yscale('log'); plt.xlabel('Task index'); plt.ylabel('Training FLOPs')
        plt.title('Automation training FLOPs – GOODS (after shock)')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, 'automation_thresholds_after.png'), dpi=300, bbox_inches='tight')
        plt.close()
      except Exception as e:
        # Non-fatal: plotting failure shouldn\'t crash the simulation
        print(f"[Shock-plot] Warning: failed to save automation-threshold plot: {e}")

      print(f"[Shock] Algorithmic breakthrough applied in year {shock.get('year')}: "
            f"training requirements ÷10^{ooms}, software returns ×{software_multiplier}. Threshold plots saved to '{plot_dir}'.")

    # ---------------------------------------------------------------
    # Placeholder for other shocks – extend as needed
    # ---------------------------------------------------------------
    else:
      print(f"[Shock] Unrecognised shock '{shock.get('name')}', no action taken.")

  def plot_unemployment_rate(self, save_path=None, t_cap=None):
    """Plot the unemployment rate over time."""
    print("Attempting to plot unemployment rate...")
    print(f"Unemployment enabled: {self.unemployment_enabled}")

    if not self.unemployment_enabled:
      print("Unemployment is disabled, skipping plot.")
      return

    plt.figure(figsize=(14, 8), dpi=80)
    
    # Use t_cap_overlays if available, otherwise use the passed t_cap
    effective_t_cap = getattr(self, 't_cap_overlays', None) if hasattr(self, 't_cap_overlays') and self.t_cap_overlays is not None else t_cap
    
    # Apply effective_t_cap if specified
    if effective_t_cap is not None:
      idx_cap = min(self.time_to_index(effective_t_cap), self.t_idx)
      x = self.timesteps[:idx_cap]
      u_rate = self.U[:idx_cap] / (self.labour[:idx_cap] + self.U[:idx_cap]) * 100
    else:
      x = self.timesteps
      u_rate = self.U / (self.labour + self.U) * 100

    plt.plot(x, u_rate, label='Unemployment Rate (%)')
    plt.ylim(0, 100)
    plt.ylabel('Unemployment Rate (%)')
    plt.title('Unemployment Rate over time')

    # X-axis ticks every 5 years
    ax = plt.gca()
    ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))

    self._plot_vlines()
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.tight_layout()

    if save_path is not None:
      plt.savefig(save_path, dpi=300, bbox_inches='tight')
      plt.close()

  
def save_overlay_csv_data(models, save_dir, t_cap=None):
  """Save CSV files with overlay data for multiple scenarios.

  Creates CSV files with data from all models (all timesteps from beginning to t_cap):
  - gwp_overlay_data.csv: Year and GWP values for each scenario
  - largest_training_run_overlay_data.csv: Year and largest training run values for each scenario
  - automation_levels_overlay_data.csv: Year and automation percentages for each scenario
  - unemployment_overlay_data.csv: Year and unemployment rates for each scenario (if any have unemployment enabled)
  - opex_overlay_data.csv: Year and OPEX series for each scenario
  """
  import os
  
  # Prepare data for all models
  all_data = {}
  has_unemployment_models = False

  # Check if any model has t_cap_overlays specified
  t_cap_overlays = None
  for name, model, color in models:
    if hasattr(model, 't_cap_overlays') and model.t_cap_overlays is not None:
      t_cap_overlays = model.t_cap_overlays
      break

  # Use t_cap_overlays if available, otherwise use the passed t_cap
  effective_t_cap = t_cap_overlays if t_cap_overlays is not None else t_cap

  for name, model, color in models:
    # Apply effective_t_cap if specified
    if effective_t_cap is not None:
      idx_cap = min(model.time_to_index(effective_t_cap), model.t_idx)
      years = model.timesteps[:idx_cap]
      gwp_data = model.gwp[:idx_cap]
      training_run_data = model.biggest_training_run[:idx_cap]
      goods_automation = model.frac_tasks_automated_goods[:idx_cap] * 100
      rnd_automation = model.frac_tasks_automated_rnd[:idx_cap] * 100
      opex_training = model.largest_training_electricity_cost_real[:idx_cap]
      opex_runtime = model.runtime_electricity_cost_real[:idx_cap]
      if model.unemployment_enabled:
        unemployment_rate = model.U[:idx_cap] / (model.labour[:idx_cap] + model.U[:idx_cap]) * 100
        has_unemployment_models = True
    else:
      years = model.timesteps
      gwp_data = model.gwp
      training_run_data = model.biggest_training_run
      goods_automation = model.frac_tasks_automated_goods * 100
      rnd_automation = model.frac_tasks_automated_rnd * 100
      opex_training = model.largest_training_electricity_cost_real
      opex_runtime = model.runtime_electricity_cost_real
      if model.unemployment_enabled:
        unemployment_rate = model.U / (model.labour + model.U) * 100
        has_unemployment_models = True
    
    # Use all timesteps instead of filtering for round years only
    # Shift years by +3
    years_shifted = years + 3
    
    # Round automation percentages to integers
    goods_automation_rounded = np.round(goods_automation).astype(int)
    rnd_automation_rounded = np.round(rnd_automation).astype(int)
    if model.unemployment_enabled:
      unemployment_rate_rounded = np.round(unemployment_rate, 1)  # Round to 1 decimal place
    
    # Format training run values to 3 significant digits in scientific notation
    training_formatted = [f"{val:.2e}" for val in training_run_data]
    
    # Store data with scenario name
    scenario_name = name.replace(' ', '_').replace('-', '_').lower()
    scenario_data = {
      'years': years_shifted,
      'gwp': gwp_data,
      'training_run': training_formatted,
      'goods_automation': goods_automation_rounded,
      'rnd_automation': rnd_automation_rounded,
      'opex_training': opex_training,
      'opex_runtime': opex_runtime,
    }
    if model.unemployment_enabled:
      scenario_data['unemployment_rate'] = unemployment_rate_rounded
    
    all_data[scenario_name] = scenario_data
  
  # Create overlay DataFrames
  # Find the maximum length to pad shorter series
  max_length = max(len(data['years']) for data in all_data.values())
  
  # Prepare GWP overlay data
  gwp_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    gwp_overlay_data[f'GWP_{scenario_name}'] = data['gwp']
  
  # Prepare training run overlay data
  training_run_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    training_run_overlay_data[f'Largest_Training_Run_{scenario_name}'] = data['training_run']
  
  # Prepare automation overlay data
  automation_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    automation_overlay_data[f'Goods_Automation_{scenario_name}'] = data['goods_automation']
    automation_overlay_data[f'RND_Automation_{scenario_name}'] = data['rnd_automation']
  
  # Prepare OPEX overlay data
  opex_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    opex_overlay_data[f'OPEX_Training_{scenario_name}'] = data['opex_training']
    opex_overlay_data[f'OPEX_Runtime_{scenario_name}'] = data['opex_runtime']
  
  # Create DataFrames and save
  gwp_overlay_df = pd.DataFrame(gwp_overlay_data)
  training_run_overlay_df = pd.DataFrame(training_run_overlay_data)
  automation_overlay_df = pd.DataFrame(automation_overlay_data)
  opex_overlay_df = pd.DataFrame(opex_overlay_data)
  
  gwp_overlay_df.to_csv(os.path.join(save_dir, 'gwp_overlay_data.csv'), index=False)
  training_run_overlay_df.to_csv(os.path.join(save_dir, 'largest_training_run_overlay_data.csv'), index=False)
  automation_overlay_df.to_csv(os.path.join(save_dir, 'automation_levels_overlay_data.csv'), index=False)
  opex_overlay_df.to_csv(os.path.join(save_dir, 'opex_overlay_data.csv'), index=False)
  
  # Prepare and save unemployment overlay data if any models have unemployment enabled
  if has_unemployment_models:
    unemployment_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
    for scenario_name, data in all_data.items():
      if 'unemployment_rate' in data:
        unemployment_overlay_data[f'Unemployment_Rate_{scenario_name}'] = data['unemployment_rate']
      else:
        # Fill with zeros for scenarios without unemployment
        unemployment_overlay_data[f'Unemployment_Rate_{scenario_name}'] = [0.0] * len(data['years'])
    
    unemployment_overlay_df = pd.DataFrame(unemployment_overlay_data)
    unemployment_overlay_df.to_csv(os.path.join(save_dir, 'unemployment_overlay_data.csv'), index=False)
  
  print(f"Overlay CSV files saved to: {save_dir}")

# ------------------------------------------------------------------
# Fallback stub methods for shock handling – ensures SimulateTakeOff
# instantiation works even before the full shocks module below is
# encountered. These simple no-op versions are harmless when no shocks
# are specified and are overridden by the complete implementations that
# appear later in the file.
# ------------------------------------------------------------------

if __name__ == "__main__":
  # Handle CLI arguments
  parser = init_cli_arguments()
  args = handle_cli_arguments(parser)

  # ------------------------------------------------------------------
  # Determine parameters source (one or more JSON files vs spreadsheet)
  # ------------------------------------------------------------------

  param_jsons = getattr(args, 'param_json', None)

  if param_jsons:
    # Ensure we always work with a list
    if not isinstance(param_jsons, (list, tuple)):
      param_jsons = [param_jsons]

    # --------------------------------------------------------------
    # MULTI-SCENARIO MODE  –  overlay plots when >1 JSON supplied
    # --------------------------------------------------------------
    if len(param_jsons) > 1:
      import sys, numpy as np

      models = []  # List[(title, SimulateTakeOff, color)]
      for json_path in param_jsons:
        title, json_params, color = utils.load_parameters_from_json(json_path)
        if title is None:
          title = os.path.splitext(os.path.basename(json_path))[0]
        m = SimulateTakeOff(**json_params, title=title)
        m.run_simulation()
        models.append((title, m, color))

      # ----------------- Overlay plotting helpers -----------------
      _BASE_PLOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
      overlay_dir = os.path.join(_BASE_PLOT_DIR, 'overlay_plots')
      os.makedirs(overlay_dir, exist_ok=True)

      colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
      _YEAR_SHIFT = 3  # All x-axes are shifted by +3 in existing figures

      def _shift_x():
        ax = plt.gca()
        ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + _YEAR_SHIFT)}"))
        ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))

      # Check if any model has t_cap_overlays specified
      t_cap_overlays = None
      for name, m, color in models:
        if hasattr(m, 't_cap_overlays') and m.t_cap_overlays is not None:
          t_cap_overlays = m.t_cap_overlays
          break
      
      # Use t_cap_overlays if available, otherwise get t_cap from the first model
      effective_t_cap = t_cap_overlays if t_cap_overlays is not None else getattr(models[0][1], 't_cap', None) if models else None

      # 1) GWP overlay ------------------------------------------------
      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          x = m.timesteps[:idx_cap]
          y = m.gwp[:idx_cap]
        else:
          x = m.timesteps
          y = m.gwp

        # Use color from JSON if available, otherwise fall back to default color cycle
        plot_color = color if color is not None else colors[idx % len(colors)]
        
        # Shift X-axis labels by +3 years to replicate legacy behaviour
        x_shifted = x + _YEAR_SHIFT
        fig.add_trace(go.Scatter(x=x_shifted, y=y, mode='lines', name=name,
                                 line=dict(color=plot_color)))

      fig.update_yaxes(type='log')
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='GWP over time – overlay', template='plotly_white')
      fig.write_image(os.path.join(overlay_dir, 'gwp.png'), width=1400, height=800)

      # 2) Automation percentage overlay -----------------------------
      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        # Use color from JSON if available, otherwise fall back to default color cycle
        plot_color = color if color is not None else colors[idx % len(colors)]
        full_auto_year = m.timeline_metrics['automation_gns_100%']
        idx_end = m.t_idx if np.isnan(full_auto_year) else min(m.time_to_index(full_auto_year + 1), m.t_idx)
        
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          idx_end = min(idx_end, idx_cap)
        
        x_vals = m.timesteps[:idx_end] + _YEAR_SHIFT
        y_vals = m.frac_tasks_automated_goods[:idx_end] * 100
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='lines', name=name, 
                                 line=dict(color=plot_color)))

      # y-axis title updated below via update_layout; remove previous explicit title arg
      # (Plotly raises a warning if both are set.)
      fig.update_yaxes(range=[0, 100], dtick=5)
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='Automation percentage over time – overlay', template='plotly_white',
                        yaxis_title='Percentage of tasks automated',
                        legend=dict(x=0.02, y=0.98, xanchor='left', yanchor='top', 
                                   font=dict(size=16), bgcolor='rgba(255,255,255,0.8)'))
      fig.write_image(os.path.join(overlay_dir, 'automation_percent.png'), width=1400, height=800)

      # 3) Largest training run overlay ------------------------------
      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        # Use color from JSON if available, otherwise fall back to default color cycle
        plot_color = color if color is not None else colors[idx % len(colors)]
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          x = m.timesteps[:idx_cap]
          y = m.biggest_training_run[:idx_cap]
        else:
          x = m.timesteps
          y = m.biggest_training_run

        fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=y, mode='lines', name=name, 
                                 line=dict(color=plot_color)))

      fig.update_yaxes(type='log')
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='Largest training run over time – overlay', template='plotly_white')
      fig.write_image(os.path.join(overlay_dir, 'largest_training_run.png'), width=1400, height=800)

      # 4) OPEX overlay (training and runtime electricity costs)
      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        plot_color = color if color is not None else colors[idx % len(colors)]
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          x = m.timesteps[:idx_cap]
          y_train = m.largest_training_electricity_cost_real[:idx_cap]
          y_run = m.runtime_electricity_cost_real[:idx_cap]
        else:
          x = m.timesteps
          y_train = m.largest_training_electricity_cost_real
          y_run = m.runtime_electricity_cost_real
        fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=y_train, mode='lines', name=f"{name} – training OPEX",
                                 line=dict(color=plot_color, dash='solid')))
        fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=y_run, mode='lines', name=f"{name} – runtime OPEX",
                                 line=dict(color=plot_color, dash='dot')))
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='Electricity OPEX over time – overlay (2024 $)', template='plotly_white')
      fig.write_image(os.path.join(overlay_dir, 'opex.png'), width=1400, height=800)

      # 5) Unemployment rate overlay (if any model has unemployment enabled)
      unemployment_models = [(name, m, color) for name, m, color in models if m.unemployment_enabled]
      if unemployment_models:
        fig = go.Figure()
        for idx, (name, m, color) in enumerate(unemployment_models):
          # Use color from JSON if available, otherwise fall back to default color cycle
          plot_color = color if color is not None else colors[idx % len(colors)]
          if effective_t_cap is not None:
            idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
            x = m.timesteps[:idx_cap]
            u_rate = m.U[:idx_cap] / (m.labour[:idx_cap] + m.U[:idx_cap]) * 100
          else:
            x = m.timesteps
            u_rate = m.U / (m.labour + m.U) * 100

          fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=u_rate, mode='lines', name=name,
                                   line=dict(color=plot_color)))

        fig.update_yaxes(range=[0, 100], title='Unemployment Rate (%)')
        fig.update_xaxes(dtick=5)
        fig.update_layout(title='Unemployment Rate over time – overlay', template='plotly_white',
                          legend=dict(x=1.02, y=1, xanchor='left', yanchor='top'),
                          yaxis_title='Unemployment Rate (%)')
        fig.write_image(os.path.join(overlay_dir, 'unemployment_rate.png'), width=1400, height=800)

      # 6) Save CSV files with overlay data
      save_overlay_csv_data(models, overlay_dir, effective_t_cap)

      # Exit – skip legacy per-scenario plotting
      sys.exit(0)

    # --------------------------------------------------------------
    # SINGLE JSON → create folder and save plots
    # --------------------------------------------------------------
    json_path = param_jsons[0]
    title, json_params, color = utils.load_parameters_from_json(json_path)
    model = SimulateTakeOff(**json_params, title=title)
    
    # Create folder named after the title for saving plots
    if title:
      # Use title as folder name, sanitize for filesystem
      import re
      safe_title = re.sub(r'[^\w\-_.]', '_', title)
      plot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', safe_title))
    else:
      # Fallback to default plots directory
      plot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'plots'))
    
    # Create directory (overwrite if exists)
    os.makedirs(plot_dir, exist_ok=True)
    
    # Run simulation
    model.run_simulation()
    
    # Generate and save all required plots
    _YEAR_SHIFT = 3  # All x-axes are shifted by +3 in existing figures
    
    def _shift_x():
      ax = plt.gca()
      ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + _YEAR_SHIFT)}"))
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
    
    # 1) GWP plot
    plt.figure(figsize=(14, 8), dpi=80)
    # Apply t_cap if specified
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      x = model.timesteps[:idx_cap]
      y = model.gwp[:idx_cap]
    else:
      x = model.timesteps
      y = model.gwp
    # Use color from JSON if available, otherwise use black
    plot_color = color if color is not None else 'black'
    plt.plot(x, y, label='GWP', color=plot_color)
    plt.yscale('log')
    plt.title('GWP over time')
    plt.legend()
    model._plot_vlines()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'gwp.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
    
    # 2) Automation percentage plot
    plt.figure(figsize=(14, 8), dpi=80)
    full_auto_year = model.timeline_metrics['automation_gns_100%']
    idx_end = model.t_idx if np.isnan(full_auto_year) else min(model.time_to_index(full_auto_year + 1), model.t_idx)
    
    # Apply t_cap if specified
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      idx_end = min(idx_end, idx_cap)
    
    x_vals = model.timesteps[:idx_end]
    # Use color from JSON if available, otherwise use default colors
    goods_color = color if color is not None else 'blue'
    rnd_color = color if color is not None else 'orange'
    plt.plot(x_vals, model.frac_tasks_automated_goods[:idx_end] * 100, label='Goods', color=goods_color)
    plt.plot(x_vals, model.frac_tasks_automated_rnd[:idx_end] * 100, label='R&D', color=rnd_color)
    plt.ylabel('Percentage of tasks automated')
    plt.ylim(0, 100)
    plt.title('Automation percentage over time')
    plt.gca().yaxis.set_major_locator(_mticker.MultipleLocator(5))
    plt.legend()
    model._plot_vlines()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'automation_percent.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
    
    # 3) Largest training run plot
    plt.figure(figsize=(14, 8), dpi=80)
    # Apply t_cap if specified
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      x = model.timesteps[:idx_cap]
      y = model.biggest_training_run[:idx_cap]
    else:
      x = model.timesteps
      y = model.biggest_training_run
    # Use color from JSON if available, otherwise use green
    plot_color = color if color is not None else 'green'
    plt.plot(x, y, label='Largest training run', color=plot_color)
    plt.yscale('log')
    plt.title('Largest training run over time')
    plt.legend()
    model._plot_vlines()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'largest_training_run.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
    
    # 4) Largest training run growth plot
    delta_idx = int(1 / model.t_step)
    if model.t_idx > delta_idx:
      # Apply t_cap if specified
      if getattr(model, 't_cap', None) is not None:
        idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
        x_lr_growth = model.timesteps[delta_idx:idx_cap]
        # Ensure both arrays have the same length for broadcasting
        y_lr_growth = np.log(model.biggest_training_run[delta_idx:idx_cap] / model.biggest_training_run[:len(model.biggest_training_run[delta_idx:idx_cap])])
      else:
        x_lr_growth = model.timesteps[delta_idx:]
        # Ensure both arrays have the same length for broadcasting
        y_lr_growth = np.log(model.biggest_training_run[delta_idx:] / model.biggest_training_run[:len(model.biggest_training_run)-delta_idx])
      
      plt.figure(figsize=(14, 8), dpi=80)
      # Use color from JSON if available, otherwise use green
      plot_color = color if color is not None else 'green'
      plt.plot(x_lr_growth, y_lr_growth, color=plot_color, label='Largest training run growth')
      plt.title('Largest training run yearly growth rate')
      plt.ylabel('ln growth per year')
      plt.legend()
      model._plot_vlines()
      _shift_x()
      plt.savefig(os.path.join(plot_dir, 'largest_training_run_growth.png'), dpi=300, bbox_inches='tight')
      plt.close('all')
    
    # 5) GWP growth plot
    if model.t_idx > delta_idx:
      # Apply t_cap if specified
      if getattr(model, 't_cap', None) is not None:
        idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
        x_growth = model.timesteps[delta_idx:idx_cap]
        # Ensure both arrays have the same length for broadcasting
        y_growth = np.log(model.gwp[delta_idx:idx_cap] / model.gwp[:len(model.gwp[delta_idx:idx_cap])])
      else:
        x_growth = model.timesteps[delta_idx:]
        # Ensure both arrays have the same length for broadcasting
        y_growth = np.log(model.gwp[delta_idx:] / model.gwp[:len(model.gwp)-delta_idx])
      
      plt.figure(figsize=(14, 8), dpi=80)
      # Use color from JSON if available, otherwise use black
      plot_color = color if color is not None else 'black'
      plt.plot(x_growth, y_growth, color=plot_color, label='GWP growth')
      plt.title('GWP yearly growth rate')
      plt.ylabel('ln growth per year')
      plt.legend()
      model._plot_vlines()
      _shift_x()
      plt.savefig(os.path.join(plot_dir, 'gwp_growth.png'), dpi=300, bbox_inches='tight')
      plt.close('all')
    
    # 6) Unemployment plot (if enabled)
    if model.unemployment_enabled:
      model.plot_unemployment_rate(save_path=os.path.join(plot_dir, 'unemployment_rate.png'), t_cap=getattr(model, 't_cap', None))
    
    # 7) Fractions overlay plot
    model.plot_fraction_paths_overlay(save_path=os.path.join(plot_dir, 'fraction_paths_overlay.png'), t_cap=getattr(model, 't_cap', None))
    
    # 8) Save CSV files with data
    model.save_csv_data(save_dir=plot_dir, t_cap=getattr(model, 't_cap', None))

    # 9) Runtime OPEX plot (2024 $)
    plt.figure(figsize=(14, 8), dpi=80)
    # Apply t_cap if specified
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      x = model.timesteps[:idx_cap]
      y = model.runtime_electricity_cost_real[:idx_cap]
    else:
      x = model.timesteps
      y = model.runtime_electricity_cost_real
    plt.plot(x, y, color='crimson', label='Runtime OPEX (2024 $)')
    plt.title('Runtime electricity costs over time')
    plt.legend()
    model._plot_vlines()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'runtime_opex.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
    
    print(f"All plots and CSV files saved to: {plot_dir}")
    
    # Exit after saving plots for single JSON
    sys.exit(0)

  else:
    # Retrieve parameter estimates from spreadsheet (legacy path)
    parameter_table = get_parameter_table(tradeoff_enabled="from_spreadsheet")
    best_guess_parameters = {parameter: row['Best guess'] for parameter, row in parameter_table.iterrows()}
    model = SimulateTakeOff(**best_guess_parameters)
    title = getattr(model, 'title', None)

  model.run_simulation()

  # ----------------------------
  # Plot customisation settings
  # ----------------------------
  # If the JSON title corresponds to the "updated_conservative" scenario we want
  # dedicated plot styling: only show every 5 calendar years on the x-axis and
  # truncate all figures at (calendar) year 2050.
  updated_conservative = (title == 'updated_conservative')
  _YEAR_SHIFT = 3  # All existing plots display years shifted by +3
  _PLOT_CAP_YEAR = 2100
  _PLOT_CAP_X = _PLOT_CAP_YEAR - _YEAR_SHIFT  # coordinate after shift

  def _customise_axis(ax, t_cap=None):
    """Apply axis customizations."""
    _PLOT_START_YEAR = 2025
    _PLOT_START_X = _PLOT_START_YEAR - _YEAR_SHIFT # This is 2022

    # Set the left boundary for all cases
    ax.set_xlim(left=_PLOT_START_X)

    # Apply t_cap if specified
    if t_cap is not None:
      _PLOT_CAP_X = t_cap - _YEAR_SHIFT
      _, xmax = ax.get_xlim()
      ax.set_xlim(right=min(xmax, _PLOT_CAP_X))
      
      # Show year labels between 2025 and t_cap
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
    elif updated_conservative:
      # Apply additional customizations for the conservative case
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
      
      # Cap the right boundary
      _, xmax = ax.get_xlim()
      ax.set_xlim(right=min(xmax, _PLOT_CAP_X))

  # -------------------------------------------------------------------------
  # Plot things
  # -------------------------------------------------------------------------
  # Plot things
  model.plot('gwp', year_shift=3, t_cap=getattr(model, 't_cap', None))
  # Label the main GWP curve for the legend
  if plt.gca().lines:
    plt.gca().lines[0].set_label('GWP')
  plt.legend()
  _customise_axis(plt.gca(), t_cap=getattr(model, 't_cap', None))

  # Save the figure (do not display it)
  import os
  # Choose output directory based on scenario title
  if updated_conservative:
    _PLOT_DIR_NAME = 'conservative_plots'
  elif title == 'updated_baseline':
    _PLOT_DIR_NAME = 'baseline_plots'
  else:
    _PLOT_DIR_NAME = 'plots'

  # Ensure plots are stored inside the ftm/ftm package directory (one level above this file)
  _BASE_PLOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
  plot_dir = os.path.join(_BASE_PLOT_DIR, _PLOT_DIR_NAME)
  os.makedirs(plot_dir, exist_ok=True)
  plt.savefig(os.path.join(plot_dir, 'gwp.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  # Automation percentage plot (Goods and R&D)
  plt.figure(figsize=(14,8), dpi=80)
  full_auto_year = model.timeline_metrics['automation_gns_100%']
  if np.isnan(full_auto_year):
    idx_end = model.t_idx
  else:
    idx_end = model.time_to_index(full_auto_year + 1)  # one year after full automation
    idx_end = min(idx_end, model.t_idx)

  # Apply t_cap if specified
  if getattr(model, 't_cap', None) is not None:
    idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
    idx_end = min(idx_end, idx_cap)

  x = model.timesteps[:idx_end]
  plt.plot(x, model.frac_tasks_automated_goods[:idx_end] * 100, label='Goods', color='blue')
  plt.plot(x, model.frac_tasks_automated_rnd[:idx_end] * 100, label='R&D', color='orange')
  plt.ylabel('Percentage of tasks automated')
  plt.ylim(0, 100)
  model._plot_vlines()
  # Shift x-axis labels
  import matplotlib.ticker as _mticker
  ax = plt.gca()
  ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
  # Y-axis: ticks every 5 percentage points
  ax.yaxis.set_major_locator(_mticker.MultipleLocator(5))
  plt.legend()
  plt.title('Automation percentage over time')
  _customise_axis(ax, t_cap=getattr(model, 't_cap', None))

  plt.savefig(os.path.join(plot_dir, 'automation_percent.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  # Unemployment plot (if enabled)
  if model.unemployment_enabled:
    model.plot_unemployment_rate(save_path=os.path.join(plot_dir, 'unemployment_rate.png'), t_cap=getattr(model, 't_cap', None))

  # No additional plots are generated or shown

  # Largest training run plot (FLOP per year)
  plt.figure(figsize=(14,8), dpi=80)
  # Cap the x-axis at t_cap if specified, otherwise use default logic
  if getattr(model, 't_cap', None) is not None:
    cap_year = model.t_cap
  else:
    cap_year = 2100 if updated_conservative else 2035
  idx_end_lr = min(model.time_to_index(cap_year), model.t_idx)
  x = model.timesteps[:idx_end_lr]
  plt.plot(x, model.biggest_training_run[:idx_end_lr], color='green', label='Largest training run')
  # Highlight peak and plateau if the series declines afterwards
  y_lr = model.biggest_training_run[:idx_end_lr]
  if len(y_lr) > 1:
    peak_idx = int(np.argmax(y_lr))
    peak_y = y_lr[peak_idx]
    # Check whether the series declines after the peak
    if peak_idx < len(y_lr) - 1 and y_lr[-1] < peak_y:
      peak_x = x[peak_idx]
      # Peak line and annotation removed as requested
  # Use logarithmic scale so the curve isn't squashed near zero and set a sensible lower bound
  plt.yscale('log')
  if len(model.biggest_training_run) > 0:
    ymin = model.biggest_training_run[0] * 0.8  # start slightly below first value
    ax = plt.gca()
    ymax = ax.get_ylim()[1]
    ax.set_ylim(bottom=ymin, top=ymax)
  ax = plt.gca()
  ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
  if len(x) > 0:
    ax.set_xlim(left=x[0])
  plt.title('Largest training run over time')
  # Add vertical milestone lines (wake-up, 20 % & 100 % automation)
  model._plot_vlines()
  plt.legend()
  _customise_axis(ax, t_cap=getattr(model, 't_cap', None))
  plt.savefig(os.path.join(plot_dir, 'largest_training_run.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  # ----------------------------
  # GWP yearly growth rate plot
  # ----------------------------
  delta_idx = int(1 / model.t_step)
  if getattr(model, 't_cap', None) is not None:
    cap_year_growth = model.t_cap
  else:
    cap_year_growth = 2100 if updated_conservative else 2035
  idx_end_growth = min(model.time_to_index(cap_year_growth), model.t_idx)

  x_growth = model.timesteps[delta_idx:idx_end_growth]
  # Ensure both arrays have the same length for broadcasting
  min_len = min(len(model.gwp[delta_idx:idx_end_growth]), len(model.gwp[:idx_end_growth-delta_idx]))
  y_growth = np.log(model.gwp[delta_idx:delta_idx+min_len] / model.gwp[:min_len])

  plt.figure(figsize=(14, 8), dpi=80)
  plt.plot(x_growth, y_growth, color='black', label='GWP growth')
  model._plot_vlines()

  ax = plt.gca()
  ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
  # Use 2-year ticks to avoid crowded labels
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(2))
  plt.legend()
  plt.title('GWP yearly growth rate')
  plt.ylabel('ln growth per year')
  _customise_axis(ax, t_cap=getattr(model, 't_cap', None))
  plt.savefig(os.path.join(plot_dir, 'gwp_growth.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  # ----------------------------------------
  # Largest training run yearly growth plot
  # ----------------------------------------
  idx_end_lr_growth = idx_end_lr  # same cap year selected above
  if idx_end_lr_growth - delta_idx > 0:
    x_lr_growth = model.timesteps[delta_idx:idx_end_lr_growth]
    # Ensure both arrays have the same length for broadcasting
    min_len = min(len(model.biggest_training_run[delta_idx:idx_end_lr_growth]), len(model.biggest_training_run[:idx_end_lr_growth-delta_idx]))
    y_lr_growth = np.log(model.biggest_training_run[delta_idx:delta_idx+min_len] / model.biggest_training_run[:min_len])

    plt.figure(figsize=(14, 8), dpi=80)
    # Use color from JSON if available, otherwise use green
    plot_color = color if color is not None else 'green'
    plt.plot(x_lr_growth, y_lr_growth, color=plot_color, label='Largest training run growth')
    model._plot_vlines()

    ax = plt.gca()
    ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
    ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
    plt.legend()
    plt.title('Largest training run yearly growth rate')
    plt.ylabel('ln growth per year')
    _customise_axis(ax, t_cap=getattr(model, 't_cap', None))
    plt.savefig(os.path.join(plot_dir, 'largest_training_run_growth.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

  # ----------------------------
  # New overlay fraction plot
  # ----------------------------
  model.plot_fraction_paths_overlay(save_path=os.path.join(plot_dir, 'fraction_paths_overlay.png'), t_cap=getattr(model, 't_cap', None))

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
