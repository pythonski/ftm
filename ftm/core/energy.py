import os
import math
import numpy as np
import pandas as pd


class EnergyPriceModel:
  def __init__(self,
               csv_path: str,
               sector: str = 'commercial',
               units: str = 'real_2024',
               extrapolate: str = 'flat'):
    """Load AEO electricity prices and expose $/kWh by (possibly fractional) year.

    Args:
      csv_path: Path to the Table_3._Energy_Prices_by_Sector_and_Source.csv
      sector: 'commercial'|'industrial'|'average'
      units: 'real_2024'|'nominal'
      extrapolate: 'flat' (clamp ends)
    """
    self.csv_path = csv_path
    self.sector = sector.lower().strip()
    self.units = units.lower().strip()
    self.extrapolate = extrapolate

    if not os.path.isfile(self.csv_path):
      raise FileNotFoundError(f"Energy price CSV not found: {self.csv_path}")

    # The file has a preamble; the header row is the 5th line (0-index skiprows=4)
    df = pd.read_csv(self.csv_path, skiprows=4)

    # Normalize column names
    df.columns = [str(c).strip().strip('"') for c in df.columns]

    # Select series by sector/units via API key substring
    api_sub = self._api_key_substring(self.sector, self.units)
    row = None
    for i in range(len(df)):
      api_key = str(df.loc[i, 'api key']) if 'api key' in df.columns else ''
      full_name = str(df.loc[i, 'full name']) if 'full name' in df.columns else ''
      if api_sub in api_key or api_sub in full_name:
        row = df.iloc[i]
        break

    if row is None:
      raise ValueError(f"Couldn't locate electricity price row for sector={self.sector}, units={self.units}")

    # Extract year columns as numeric values
    series = {}
    for col in df.columns:
      try:
        year = int(col)
      except Exception:
        continue
      try:
        val = float(str(row[col]).replace(',', ''))
      except Exception:
        val = np.nan
      if np.isfinite(val):
        series[year] = val

    if not series:
      raise ValueError("No year columns parsed from energy price CSV")

    # Convert $/MMBtu to $/kWh (1 MMBtu = 293.071 kWh)
    self.years = np.array(sorted(series.keys()), dtype=float)
    vals_per_mmbtu = np.array([series[int(y)] for y in self.years], dtype=float)
    self.values_per_kwh = vals_per_mmbtu / 293.071

  def _api_key_substring(self, sector: str, units: str) -> str:
    # Units mapping in API key
    units_token = 'PRCE_REAL_' if units == 'real_2024' else 'PRCE_NOM_'
    # Sector mapping
    if sector == 'commercial':
      sec_token = 'COMM'
    elif sector == 'industrial':
      sec_token = 'IDAL'
    elif sector == 'average':
      sec_token = 'TEN'
    else:
      raise ValueError(f"Unsupported sector: {sector}")
    # Electricity token
    return f"{units_token}{sec_token}_NA_ELC"

  def price_per_kwh(self, year: float) -> float:
    """Return $/kWh at (possibly fractional) calendar year.
    Uses linear interpolation and clamps to ends when outside range.
    """
    if year <= self.years[0]:
      return float(self.values_per_kwh[0]) if self.extrapolate == 'flat' else float(self.values_per_kwh[0])
    if year >= self.years[-1]:
      return float(self.values_per_kwh[-1]) if self.extrapolate == 'flat' else float(self.values_per_kwh[-1])
    return float(np.interp(year, self.years, self.values_per_kwh))


def landauer_floor_joule_per_flop(T_K: float = 273.0, bits_lost: int = 1, multiplier: float = 100.0) -> float:
  """Compute a conservative Landauer-based floor for J/FLOP.

  k_B T ln 2 per bit at temperature T, scaled by (bits_lost * multiplier).
  """
  k_B = 1.380649e-23  # J/K
  floor_per_bit = k_B * T_K * math.log(2.0)
  return float(multiplier * bits_lost * floor_per_bit)


def energy_per_flop_joule(model,
                           t_idx: int,
                           E0_2024: float = 3.0e-12,
                           alpha: float = 1.0,
                           floor_mult: float = 100.0,
                           bits_lost: int = 1,
                           T_K: float = 273.0) -> float:
  """Map hardware performance to delivered energy-per-FLOP.

  E_f(t) = max(E_floor, E0_2024 * (H0/H(t))^alpha)
  where H0 is hardware performance at (or nearest to) year 2024, or initial fallback.
  """
  # Determine baseline index near calendar 2024 if within simulation window
  try:
    idx_2024 = model.time_to_index(2024)
    idx_2024 = max(0, min(idx_2024, model.t_idx))
    H0 = float(model.hardware_performance[idx_2024]) if idx_2024 < len(model.hardware_performance) and model.t_idx > 0 else None
  except Exception:
    H0 = None

  if H0 is None or not np.isfinite(H0) or H0 <= 0:
    # Fallback to first available
    try:
      H0 = float(model.hardware_performance[0])
    except Exception:
      H0 = 1.0

  # Current hardware performance
  try:
    Ht = float(model.hardware_performance[t_idx])
  except Exception:
    Ht = H0
  if not np.isfinite(Ht) or Ht <= 0:
    Ht = H0

  # Landauer floor
  E_floor = landauer_floor_joule_per_flop(T_K=T_K, bits_lost=bits_lost, multiplier=floor_mult)

  # Scale by performance improvements
  ratio = max(1e-12, H0 / max(1e-12, Ht))
  E_scaled = E0_2024 * (ratio ** max(0.0, float(alpha)))
  return float(max(E_floor, E_scaled))


def largest_run_energy_kwh(model, t_idx: int, E_per_flop: float) -> float:
  """Energy in kWh for the largest training run at timestep t_idx."""
  try:
    F = float(model.biggest_training_run[t_idx])
  except Exception:
    F = 0.0
  return float((F * E_per_flop) / 3.6e6)


def runtime_energy_kwh(model, t_idx: int, E_per_flop: float) -> float:
  """Energy in kWh for runtime compute executed during the timestep.

  Approximates per-step FLOPs as the sum of compute allocations times dt.
  """
  dt = float(model.t_step)
  try:
    Cg = float(model.compute_goods[t_idx])
  except Exception:
    Cg = 0.0
  try:
    Ch = float(model.compute_hardware_rnd[t_idx])
  except Exception:
    Ch = 0.0
  try:
    Cs = float(model.compute_software_rnd[t_idx])
  except Exception:
    Cs = 0.0
  F_runtime = (Cg + Ch + Cs) * dt
  return float((F_runtime * E_per_flop) / 3.6e6)


def electricity_cost_real(price_per_kwh: float, energy_kwh: float) -> float:
  """Simple $ cost for given energy in kWh at the provided price."""
  return float(price_per_kwh * energy_kwh) 