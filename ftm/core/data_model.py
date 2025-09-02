import numpy as np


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


def kappa_tokens(self, total_data):
  """ Compute the marginal cost in FLOP/token based on current data stock """
  if total_data <= self.d_net:
    return self.kappa_0
  else:
    return self.kappa_1 * ((total_data / self.d_net) ** self.gamma_data)


def approx_pi_compute_data(self, t_idx):
  """ Approximate the marginal return on data investment using the chain rule """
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
  L_in, C_in = self.solve_allocation(
    L_budget, C_budget, self.labour_task_weights_goods,
    self.labour_substitution_goods, eta, AT_now)
  task_in = L_in + eta * C_in
  Y = self.nested_ces_production_function(
    self.capital_goods[i], task_in,
    self.capital_task_weights_goods, self.labour_task_weights_goods,
    self.capital_substitution_goods, self.labour_substitution_goods,
    self.tfp_goods[i])

  # AT+1 allocation
  L_in2, C_in2 = self.solve_allocation(
    L_budget, C_budget, self.labour_task_weights_goods,
    self.labour_substitution_goods, eta, AT_plus)
  task_in2 = L_in2 + eta * C_in2
  Y2 = self.nested_ces_production_function(
    self.capital_goods[i], task_in2,
    self.capital_task_weights_goods, self.labour_task_weights_goods,
    self.capital_substitution_goods, self.labour_substitution_goods,
    self.tfp_goods[i])

  dGWP_dAT = (Y2 - Y) * self.output_to_gwp_factor
  if dGWP_dAT <= 0:
    return 0.0

  # 3) Chain rule to per-FLOP payoff
  if (not getattr(self, 'extended_data_model', False)) and (self.data_web[i] < self.d_net):
    kappa = 0.0
  else:
    kappa = kappa_tokens(self, self.data_synthetic[i])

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