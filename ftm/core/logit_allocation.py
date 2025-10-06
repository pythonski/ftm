"""
Logit-based allocation mechanism with growth rates.

This module implements the allocation system where:
1. We evolve growth rates of allocation shares (not shares directly)
2. Base growth rates come from exogenous trends
3. Returns are computed via perturbation of an objective function
4. Shares are derived from logits via softmax
5. Unemployment is tracked and affects the objective
"""


from __future__ import annotations

from typing import Dict, Any
import math

# Small constant to avoid log(0)
_EPS = 1e-15


def _softmax(values: Dict[str, float]) -> Dict[str, float]:
  # Stable softmax over dict values
  if not values:
    return {}
  m = max(values.values())
  exps = {k: math.exp(v - m) for k, v in values.items()}
  s = sum(exps.values()) or _EPS
  return {k: exps[k] / s for k in values}


def initialize_logits_from_fractions(initial_fractions: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
  """Create per-family logits from initial fractions.

  We store logits only for the non-goods buckets. Goods entries are treated
  residually via accounting constraints and are not assigned logits.
  """
  logits: Dict[str, Dict[str, float]] = {}

  # Capital family: {'hardware_rnd'}; goods is residual
  cap_fracs = initial_fractions.get('capital', {})
  logits['capital'] = {}
  for z in ['hardware_rnd']:
    if z in cap_fracs:
      logits['capital'][z] = math.log(max(cap_fracs[z], _EPS))

  # Labour family: {'hardware_rnd','software_rnd'}; goods is residual
  lab_fracs = initial_fractions.get('labour', {})
  logits['labour'] = {}
  for z in ['hardware_rnd', 'software_rnd']:
    if z in lab_fracs:
      logits['labour'][z] = math.log(max(lab_fracs[z], _EPS))

  # Compute family: {'hardware_rnd','software_rnd','training','experiments',('data' optional)}; goods residual
  cmp_fracs = initial_fractions.get('compute', {})
  logits['compute'] = {}
  for z in ['hardware_rnd', 'software_rnd', 'training', 'experiments']:
    if z in cmp_fracs:
      logits['compute'][z] = math.log(max(cmp_fracs[z], _EPS))
  if 'data' in cmp_fracs:
    logits['compute']['data'] = math.log(max(cmp_fracs['data'], _EPS))

  return logits


def logits_to_fractions(logits: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
  """Convert logits into fractions per family applying residual-goods constraints.

  - For each family, we compute softmax only over the non-goods buckets.
  - The goods share is then set to 1 minus the sum of those buckets.
  """
  fractions: Dict[str, Dict[str, float]] = {'capital': {}, 'labour': {}, 'compute': {}}

  # Capital: non-goods = {'hardware_rnd'}
  cap_logits = logits.get('capital', {})
  cap_non_goods = {k: v for k, v in cap_logits.items() if k in {'hardware_rnd'}}
  cap_soft = _softmax(cap_non_goods)
  cap_sum = sum(cap_soft.values())
  fractions['capital']['hardware_rnd'] = cap_soft.get('hardware_rnd', 0.0)
  fractions['capital']['goods'] = max(0.0, 1.0 - cap_sum)

  # Labour: non-goods = {'hardware_rnd','software_rnd'}
  lab_logits = logits.get('labour', {})
  lab_non_goods = {k: v for k, v in lab_logits.items() if k in {'hardware_rnd', 'software_rnd'}}
  lab_soft = _softmax(lab_non_goods)
  lab_sum = sum(lab_soft.values())
  fractions['labour']['hardware_rnd'] = lab_soft.get('hardware_rnd', 0.0)
  fractions['labour']['software_rnd'] = lab_soft.get('software_rnd', 0.0)
  fractions['labour']['goods'] = max(0.0, 1.0 - lab_sum)

  # Compute: non-goods = {'hardware_rnd','software_rnd','training','experiments',('data' optional)}
  cmp_logits = logits.get('compute', {})
  valid_cmp = {'hardware_rnd', 'software_rnd', 'training', 'experiments'}
  if 'data' in cmp_logits:
    valid_cmp.add('data')
  cmp_non_goods = {k: v for k, v in cmp_logits.items() if k in valid_cmp}
  cmp_soft = _softmax(cmp_non_goods)
  cmp_sum = sum(cmp_soft.values())
  for z in valid_cmp:
    fractions['compute'][z] = cmp_soft.get(z, 0.0)
  fractions['compute']['goods'] = max(0.0, 1.0 - cmp_sum)

  return fractions


def _yearly_limit_ratio(ratio: float, dt: float) -> float:
  # Map a yearly ratio R to per-dt ratio: R_dt = R**dt
  return float(max(_EPS, ratio) ** max(dt, 0.0))


def apply_growth_rates_and_nudges(
  model: Any,
  t_idx: int,
  logits: Dict[str, Dict[str, float]],
  base_growth_rates: Dict[str, Dict[str, float]],
  marginal_returns: Dict[str, Dict[str, float]],
  kappa_dict: Dict[str, float],
  max_yearly_changes: Dict[str, Dict[str, Dict[str, float]]],
  ceilings: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
  """Update logits using base drift and return-driven nudges; apply caps and change limits.

  Goods shares are computed residually and are not assigned logits.
  After enforcing ceilings and per-year change limits, logits are re-derived
  from the limited fractions so that a subsequent softmax reproduces them.
  """

  dt = float(getattr(model, 't_step', 1.0))
  idx_prev = t_idx - 1

  # Helper to fetch previous fractions per family
  def _prev_fracs_family(fam: str) -> Dict[str, float]:
    if fam == 'capital':
      return {
        'hardware_rnd': float(model.frac_capital_hardware_rnd[idx_prev]),
      }
    if fam == 'labour':
      return {
        'hardware_rnd': float(model.frac_labour_hardware_rnd[idx_prev]),
        'software_rnd': float(model.frac_labour_software_rnd[idx_prev]),
      }
    if fam == 'compute':
      fracs = {
        'hardware_rnd': float(model.frac_compute_hardware_rnd[idx_prev]),
        'software_rnd': float(model.frac_compute_software_rnd[idx_prev]),
        'training': float(model.frac_compute_training[idx_prev]),
      }
      # Experiments optional at model level
      try:
        fracs['experiments'] = float(model.frac_compute_experiments[idx_prev])
      except Exception:
        fracs['experiments'] = 0.0
      if getattr(model, 'data_addon_enabled', True):
        fracs['data'] = float(model.frac_compute_data[idx_prev])
      return fracs
    return {}

  # 1) Continuous-time drift of logits for non-goods buckets
  new_logits = {fam: dict(vals) for fam, vals in logits.items()}
  for fam in ['capital', 'labour', 'compute']:
    prev_fracs = _prev_fracs_family(fam)
    fam_logits = new_logits.get(fam, {})
    fam_base = base_growth_rates.get(fam, {})
    fam_pi = marginal_returns.get(fam, {})
    kappa = float(kappa_dict.get(fam, 0.0))

    # Average return over the non-goods buckets (normalised weights)
    w_sum = sum(max(v, 0.0) for v in prev_fracs.values()) or 1.0
    pi_avg = sum(prev_fracs.get(z, 0.0) * fam_pi.get(z, 0.0) for z in prev_fracs) / w_sum

    for z in prev_fracs:
      g0 = math.log(max(1.0, float(fam_base.get(z, 1.0))))
      fam_logits[z] = fam_logits.get(z, 0.0) + dt * (g0 + kappa * (fam_pi.get(z, 0.0) - pi_avg))
    new_logits[fam] = fam_logits

  # 2) Convert to fractions with residual goods
  raw_fracs = logits_to_fractions(new_logits)

  # 3) Apply ceilings and per-year change limits on NON-GOODS buckets
  limited_fracs: Dict[str, Dict[str, float]] = {'capital': {}, 'labour': {}, 'compute': {}}
  for fam in ['capital', 'labour', 'compute']:
    prev_fracs = _prev_fracs_family(fam)
    fam_caps = ceilings.get(fam, {})
    fam_limits = max_yearly_changes.get(fam, {})

    fam_fr = raw_fracs[fam]
    # Identify non-goods keys present in previous fractions (the ones we control)
    control_keys = list(prev_fracs.keys())
    # Start from proposed values
    proposed = {k: float(fam_fr.get(k, 0.0)) for k in control_keys}

    # Apply ceilings
    for k in control_keys:
      if k in fam_caps:
        proposed[k] = min(proposed[k], float(fam_caps[k]))

    # Apply per-year change limits around last value
    for k in control_keys:
      prev_v = max(_EPS, prev_fracs.get(k, 0.0))
      now_v = max(_EPS, proposed.get(k, 0.0))
      ratio = now_v / prev_v
      lims = fam_limits.get(k)
      if isinstance(lims, dict) and 'pos' in lims and 'neg' in lims:
        up = _yearly_limit_ratio(float(lims['pos']), dt)
        dn = _yearly_limit_ratio(float(lims['neg']), dt)
        ratio = min(max(ratio, dn), up)
        proposed[k] = prev_v * ratio

    # Recompute goods residually and ensure non-negative
    s = sum(proposed.values())
    goods_val = max(0.0, 1.0 - s)

    # Commit limited fractions for family
    for k in control_keys:
      limited_fracs[fam][k] = proposed[k]
    limited_fracs[fam]['goods'] = goods_val

  # 4) Re-derive logits from limited fractions for next step update
  final_logits: Dict[str, Dict[str, float]] = {'capital': {}, 'labour': {}, 'compute': {}}
  for fam in ['capital', 'labour', 'compute']:
    for k, v in limited_fracs[fam].items():
      if k == 'goods':
        continue  # No logits for goods (residual)
      final_logits[fam][k] = math.log(max(v, _EPS))

  # 5) Update F_C (GWP→compute) via its own growth, ceiling, and change limits
  try:
    prev_fc = float(model.frac_gwp_compute[idx_prev])
    base_fc = float(base_growth_rates.get('gwp_compute', {}).get('gwp_compute', getattr(model, 'base_growth_frac_gwp_compute', 1.0)))
    maxchg = max_yearly_changes.get('gwp_compute', {}).get('gwp_compute', getattr(model, 'max_change_frac_gwp_compute', {'pos': 1.0, 'neg': 1.0}))
    ceil_fc = float(getattr(model, 'frac_gwp_compute_ceiling', math.inf))
    candidate = prev_fc * (base_fc ** dt)
    # clamp change
    up = _yearly_limit_ratio(float(maxchg.get('pos', 1.0)), dt)
    dn = _yearly_limit_ratio(float(maxchg.get('neg', 1.0)), dt)
    ratio = candidate / max(prev_fc, _EPS)
    ratio = min(max(ratio, dn), up)
    candidate = max(_EPS, min(prev_fc * ratio, ceil_fc))
    # Store on the model for this t_idx
    model.frac_gwp_compute[t_idx] = candidate
  except Exception:
    # If anything goes wrong, leave F_C unchanged
    try:
      model.frac_gwp_compute[t_idx] = model.frac_gwp_compute[idx_prev]
    except Exception:
      pass

  return final_logits


def compute_marginal_returns(model: Any, t_idx: int, use_perturbation: bool = False) -> Dict[str, Dict[str, float]]:
  """Compute marginal returns π_{X,Z} via one-step perturbations when requested.

  When *use_perturbation* is True, we:
    1) Build baseline fractions at t_idx from previous-step fractions
    2) Evaluate S^0(t) by advancing a single step using those fractions
    3) For each family X and bucket Z (non-goods), bump the corresponding logit
       by ε and recompute that family's fractions via softmax (goods residual),
       keeping other families at baseline; evaluate S^+(t)
    4) Set π_{X,Z} = (S^+(t) - S^0(t)) / ε

  Otherwise, fall back to a proxy based on current economy shares.
  """

  idx_prev = t_idx - 1

  # Fast path: proxy returns when perturbation disabled
  if not use_perturbation:
    # Compute family proxies
    pi_compute_sw = float(model.compute_share_software_rnd[idx_prev]) + float(getattr(model, 'experiment_share_software_rnd', [0])[idx_prev])

    if idx_prev >= 1:
      gwp_now = float(model.gwp[idx_prev])
      gwp_prev2 = float(model.gwp[idx_prev - 1])
      growth = (gwp_now - gwp_prev2) / max(gwp_prev2, _EPS)
      train_prev_share = float(model.frac_compute_training[idx_prev - 1])
      pi_train = growth / max(train_prev_share, _EPS)
    else:
      pi_train = pi_compute_sw

    # Data payoff proxy (0 if data add-on disabled)
    try:
      pi_data = float(model._approx_pi_compute_data(t_idx)) if getattr(model, 'data_addon_enabled', True) else 0.0
    except Exception:
      pi_data = 0.0

    pi = {
      'capital': {
        'hardware_rnd': float(model.capital_share_hardware_rnd[idx_prev]),
      },
      'labour': {
        'hardware_rnd': float(model.labour_share_hardware_rnd[idx_prev]),
        'software_rnd': float(model.labour_share_software_rnd[idx_prev]),
      },
      'compute': {
        'hardware_rnd': float(model.compute_share_hardware_rnd[idx_prev]),
        'software_rnd': float(model.compute_share_software_rnd[idx_prev]),
        'training': pi_train,
        'experiments': float(getattr(model, 'compute_share_software_rnd', [0])[idx_prev]),
      },
    }
    if getattr(model, 'data_addon_enabled', True):
      pi['compute']['data'] = pi_data

    # Unemployment penalty (legacy)
    try:
      if getattr(model, 'unemployment_enabled', False) and getattr(model, 'unemployment_type', 'legacy') == 'legacy':
        U_prev = float(model.U[idx_prev])
        L_prev = float(model.labour[idx_prev])
        denom = max(U_prev + L_prev, _EPS)
        u_rate = 0.0 if denom <= 0 else max(0.0, min(1.0, U_prev / denom))
        lamU = 0.0
        lm = getattr(model, 'labour_market', None)
        if lm is not None and hasattr(lm, 'params') and hasattr(lm.params, 'lambda_U'):
          lamU = float(lm.params.lambda_U)
        penalty = lamU * (u_rate ** 2)
        if penalty > 0:
          pi['capital']['hardware_rnd'] -= penalty
          pi['labour']['hardware_rnd'] -= penalty
          pi['labour']['software_rnd'] -= penalty
          pi['compute']['hardware_rnd'] -= penalty
          pi['compute']['software_rnd'] -= penalty
          pi['compute']['training'] -= penalty
          if 'experiments' in pi['compute']:
            pi['compute']['experiments'] -= penalty
          if 'data' in pi['compute']:
            pi['compute']['data'] -= penalty
    except Exception:
      pass

    return pi

  # ---------------- Perturbation path ----------------
  
  # IMPORTANT: We compute perturbations based on the PREVIOUS step (idx_prev)
  # because we're called during allocate_fractional_inputs(t_idx) BEFORE
  # calculate_total_inputs and production have run for t_idx. So we evaluate
  # what would have happened at idx_prev with perturbed allocations.

  # Helper: list non-goods keys for a family present at idx_prev
  def _family_keys(fam: str) -> Dict[str, float]:
    if fam == 'capital':
      return {'hardware_rnd': float(model.frac_capital_hardware_rnd[idx_prev])}
    if fam == 'labour':
      return {
        'hardware_rnd': float(model.frac_labour_hardware_rnd[idx_prev]),
        'software_rnd': float(model.frac_labour_software_rnd[idx_prev]),
      }
    if fam == 'compute':
      keys = {
        'hardware_rnd': float(model.frac_compute_hardware_rnd[idx_prev]),
        'software_rnd': float(model.frac_compute_software_rnd[idx_prev]),
        'training': float(model.frac_compute_training[idx_prev]),
      }
      try:
        keys['experiments'] = float(getattr(model, 'frac_compute_experiments', [0])[idx_prev])
      except Exception:
        keys['experiments'] = 0.0
      if getattr(model, 'data_addon_enabled', True):
        keys['data'] = float(model.frac_compute_data[idx_prev])
      return keys
    return {}

  # Build baseline fractions for all families at idx_prev (the last completed step)
  baseline_fracs = {
    'capital': {
      'hardware_rnd': float(model.frac_capital_hardware_rnd[idx_prev]),
      'goods': 1.0 - float(model.frac_capital_hardware_rnd[idx_prev]),
    },
    'labour': {
      'hardware_rnd': float(model.frac_labour_hardware_rnd[idx_prev]),
      'software_rnd': float(model.frac_labour_software_rnd[idx_prev]),
    },
    'compute': {
      'hardware_rnd': float(model.frac_compute_hardware_rnd[idx_prev]),
      'software_rnd': float(model.frac_compute_software_rnd[idx_prev]),
      'training': float(model.frac_compute_training[idx_prev]),
    },
  }
  # Residual goods for labour and compute
  baseline_fracs['labour']['goods'] = max(0.0, 1.0 - (baseline_fracs['labour']['hardware_rnd'] + baseline_fracs['labour']['software_rnd']))
  # experiments and data optional
  try:
    baseline_fracs['compute']['experiments'] = float(getattr(model, 'frac_compute_experiments', [0])[idx_prev])
  except Exception:
    baseline_fracs['compute']['experiments'] = 0.0
  if getattr(model, 'data_addon_enabled', True):
    baseline_fracs['compute']['data'] = float(model.frac_compute_data[idx_prev])
  s_cmp = sum(v for k, v in baseline_fracs['compute'].items() if k != 'goods')
  baseline_fracs['compute']['goods'] = max(0.0, 1.0 - s_cmp)

  # Utility: re-evaluate S for idx_prev with provided fractions (counterfactual)
  def _eval_S_one_step(fracs: Dict[str, Dict[str, float]]) -> float:
    # Snapshot idx_prev state for all arrays declared in state_def
    saved = {}
    try:
      for name in model.state_def.__dict__.keys():
        arr = getattr(model, name, None)
        try:
          if arr is not None:
            saved[name] = (arr[idx_prev].copy() if hasattr(arr[idx_prev], 'copy') else arr[idx_prev])
        except Exception:
          pass

      # Apply perturbed fractions at idx_prev (counterfactual allocation)
      if hasattr(model, 'frac_capital_goods') and model.frac_capital_goods is not None:
        model.frac_capital_goods[idx_prev] = float(fracs['capital'].get('goods', 0.0))
      if hasattr(model, 'frac_capital_hardware_rnd') and model.frac_capital_hardware_rnd is not None:
        model.frac_capital_hardware_rnd[idx_prev] = float(fracs['capital'].get('hardware_rnd', 0.0))

      model.frac_labour_goods[idx_prev] = float(fracs['labour'].get('goods', 0.0))
      model.frac_labour_hardware_rnd[idx_prev] = float(fracs['labour'].get('hardware_rnd', 0.0))
      model.frac_labour_software_rnd[idx_prev] = float(fracs['labour'].get('software_rnd', 0.0))

      model.frac_compute_goods[idx_prev] = float(fracs['compute'].get('goods', 0.0))
      model.frac_compute_hardware_rnd[idx_prev] = float(fracs['compute'].get('hardware_rnd', 0.0))
      model.frac_compute_software_rnd[idx_prev] = float(fracs['compute'].get('software_rnd', 0.0))
      model.frac_compute_training[idx_prev] = float(fracs['compute'].get('training', 0.0))
      try:
        model.frac_compute_experiments[idx_prev] = float(fracs['compute'].get('experiments', 0.0))
      except Exception:
        pass
      if getattr(model, 'data_addon_enabled', True):
        model.frac_compute_data[idx_prev] = float(fracs['compute'].get('data', 0.0))

      # Re-run production at idx_prev with perturbed allocations
      # (total inputs capital/labour/compute at idx_prev are already set)
      model.automate_tasks(idx_prev)
      model.production(idx_prev)

      # Compute S from idx_prev data (no unemployment component for simplicity)
      # S = log(gwp[idx_prev]/gwp[idx_prev-1]) - lambda*du
      if idx_prev > 0:
        y_now = float(model.gwp[idx_prev])
        y_prev = float(model.gwp[idx_prev - 1])
        if y_now > 0 and y_prev > 0:
          dg = math.log(y_now) - math.log(y_prev)
        else:
          dg = 0.0
      else:
        dg = 0.0

      # For now, skip unemployment component in perturbations (too complex to re-evaluate)
      # TODO: could add unemployment perturbation if needed
      du = 0.0

      lam = float(getattr(model, 'lambda_unemployment_objective', 1.0))
      return dg - lam * du

    finally:
      # Restore saved slot values at idx_prev
      for name, val in saved.items():
        try:
          arr = getattr(model, name, None)
          if arr is not None:
            arr[idx_prev] = val
        except Exception:
          pass

  # Baseline S^0 (with actual idx_prev fractions)
  S0 = _eval_S_one_step(baseline_fracs)

  # Prepare result container for perturbation-based returns
  pi_perturb: Dict[str, Dict[str, float]] = {'capital': {}, 'labour': {}, 'compute': {}}

  # Build baseline logits from baseline fractions (non-goods only)
  init_logits = initialize_logits_from_fractions({
    'capital': {'hardware_rnd': baseline_fracs['capital']['hardware_rnd']},
    'labour': {'hardware_rnd': baseline_fracs['labour']['hardware_rnd'], 'software_rnd': baseline_fracs['labour']['software_rnd']},
    'compute': {k: baseline_fracs['compute'][k] for k in baseline_fracs['compute'] if k != 'goods'}
  })

  eps = 1e-3

  # For each family and bucket, bump logit and evaluate
  for fam in ['capital', 'labour', 'compute']:
    keys = list(_family_keys(fam).keys())
    if not keys:
      continue
    for z in keys:
      logits_p = {f: dict(v) for f, v in init_logits.items()}
      logits_p.setdefault(fam, {})
      logits_p[fam][z] = logits_p[fam].get(z, 0.0) + eps
      fracs_p = logits_to_fractions(logits_p)

      # Apply floor to prevent numerical issues in production
      min_frac = 1e-12
      for f in fracs_p:
        for k in fracs_p[f]:
          fracs_p[f][k] = max(min_frac, fracs_p[f][k])
        # Renormalize
        s = sum(fracs_p[f].values())
        if s > 0:
          for k in fracs_p[f]:
            fracs_p[f][k] /= s

      # Evaluate S+ with exception handling
      try:
        Sp = _eval_S_one_step(fracs_p)
        pi_perturb[fam][z] = (Sp - S0) / eps
      except Exception:
        # If perturbation fails, use zero marginal return (no nudge)
        pi_perturb[fam][z] = 0.0

  return pi_perturb


def objective_function(model: Any, t_idx: int, lam_unemp: float = 1.0) -> float:
  """Compute S(t) = Δlog Y - λ Δu over the last step, if available.

  If not enough history is available, returns 0.0.
  """
  if t_idx <= 0:
    return 0.0
  y_now = float(model.gwp[t_idx])
  y_prev = float(model.gwp[t_idx - 1])
  if y_now <= 0 or y_prev <= 0:
    dg = 0.0
  else:
    dg = math.log(y_now) - math.log(y_prev)

  try:
    U_now = float(model.U[t_idx])
    L_now = float(model.labour[t_idx])
    U_prev = float(model.U[t_idx - 1])
    L_prev = float(model.labour[t_idx - 1])
    u_now = 0.0 if (U_now + L_now) <= 0 else U_now / max(U_now + L_now, _EPS)
    u_prev = 0.0 if (U_prev + L_prev) <= 0 else U_prev / max(U_prev + L_prev, _EPS)
    du = u_now - u_prev
  except Exception:
    du = 0.0

  return dg - float(lam_unemp) * du

