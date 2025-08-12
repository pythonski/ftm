# Data Add-on Implementation Summary

## Overview
This implementation adds a comprehensive data bottleneck system to the FTM (Forecast Takeoff Model) that incorporates data scarcity as a constraint on AI automation, based on Chinchilla scaling laws.

## Key Features Implemented

### 1. Chinchilla Scaling Laws Integration
- **Parameters**: `chinchilla_a`, `chinchilla_b`, `chinchilla_alpha`, `chinchilla_beta`, `chinchilla_compute_const`
- **Optimal data requirements**: `D_*(τ) = k * τ^θ` where:
  - `θ = α/(α+β)` 
  - `k = (B*β / A*α)^(1/(α+β)) * 6^(-α/(α+β))`

### 2. Dual Data Sources
- **Web-scrapable data**: Limited by `d_net` (5.1e14 tokens) with bandwidth `lambda_net` (1.2e14 tokens/year)
- **Synthetic data**: Unlimited but costly, produced using compute with cost curve:
  ```
  κ(D) = κ₀ if D ≤ D_net
  κ(D) = κ₁ * (D/D_net)^γ if D > D_net
  ```

### 3. Task-Specific Data Requirements
- **Web vs Synthetic split**: Uses function φ(p) = p^ξ where p is task percentile
- **σ_S(p) = φ(p) * σ(p)** (synthetic data requirement)
- **σ_W(p) = [1 - φ(p)] * σ(p)** (web data requirement)

### 4. Extended Automation Frontier
The automation frontier now considers both compute and data constraints:
```
A(t) = max{i : τ_G(i) ≤ C_T(t) AND Σ_W(p) ≤ D_W(t) AND Σ_S(p) ≤ D_S(t)}
```

### 5. Replicator Dynamics Extension
- **New compute allocation**: `F_{C,D}(t)` for data production
- **Updated normalization**: `F_{C,G} = 1 - F_{C,S} - F_{C,HL} - F_{C,T} - F_{C,D}`
- **Marginal return computation**: Uses chain rule to estimate `π_{C,D}(t)`

### 6. Data Stock Dynamics
```
dD_W/dt = λ_net * 1[D_W < D_net]
dD_S/dt = C_D(t) / κ(D_S(t))
```

## New Parameters in aggro.json

### Chinchilla Parameters
- `chinchilla_alpha`: 0.34 (loss exponent for model size)
- `chinchilla_beta`: 0.28 (loss exponent for data size)
- `chinchilla_a`, `chinchilla_b`: 1.0 (loss coefficients)
- `chinchilla_compute_const`: 6.0 (C = 6ND scaling)

### Data Source Parameters
- `d_net`: 5.1e14 (total web-scrapable tokens)
- `initial_data_stock`: 3.0e13 (initial curated data)
- `lambda_net`: 1.2e14 (web scraping bandwidth tokens/year)

### Cost Parameters
- `kappa_0`: 1e-9 (base FLOP/token cost)
- `kappa_1`: 1e-6 (synthetic data cost multiplier)
- `gamma_data`: 0.5 (cost scaling exponent)

### Task Difficulty Parameters
- `xi`: 1.4 (synthetic data fraction exponent)

### Allocation Parameters
- `initial_frac_compute_data`: 0.001 (initial compute fraction for data)
- `frac_compute_data_ceiling`: 0.1 (maximum compute fraction for data)

## Key Methods Added

1. **`process_data_requirements()`**: Computes Chinchilla-based data requirements for all tasks
2. **`_kappa_tokens(total_data)`**: Computes marginal FLOP/token cost
3. **`_approx_pi_compute_data(t_idx)`**: Estimates marginal return on data investment
4. **Extended `automate_tasks()`**: Includes data constraints in automation frontier
5. **Extended `calculate_total_inputs()`**: Updates data stocks each timestep

## Usage
The implementation is fully integrated into the existing replicator dynamics framework. Simply use the updated `aggro.json` parameters and the model will automatically include data constraints in its automation dynamics.

## Testing
Run `python test_data_addon.py` to verify the implementation works correctly. 