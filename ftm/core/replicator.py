import numpy as np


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
  F_prev = np.asarray(F_prev, dtype=float)
  pi     = np.asarray(pi,     dtype=float)

  if pi_clip is not None:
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

  F_new = np.clip(F_new, 0.0, None)
  s = F_new.sum()
  if not np.isfinite(s) or s <= 0:
    F_new = np.clip(F_prev, 0.0, None)
    s = F_new.sum()
  eps = 1e-12
  F_new = (F_new + eps) / (s + eps * F_new.size)
  return F_new 