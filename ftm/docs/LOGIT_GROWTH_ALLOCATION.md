# Logit-Growth Allocation Mechanism

## Overview

The `logit_growth` allocation rule implements a new approach to resource allocation in the FTM model. Instead of directly evolving allocation shares (as in replicator dynamics), this mechanism:

1. **Evolves growth rates** of allocation shares
2. **Starts from baseline trends** (exogenous growth rates from empirical data)
3. **Nudges based on returns** computed from an objective function
4. **Maps logits to shares** via softmax transformation
5. **Enforces constraints** on both share ceilings and maximum yearly changes

## Key Differences from Replicator Dynamics

| Aspect | Replicator Dynamics | Logit-Growth |
|--------|-------------------|--------------|
| **What evolves** | Shares directly | Logits (which map to shares) |
| **Growth mechanism** | Return differentials | Base growth + return nudges |
| **Base trends** | None (pure optimization) | Exogenous baseline growth rates |
| **Constraints** | Ceilings only | Ceilings + max yearly changes |
| **Unemployment** | Penalty in returns | Direct objective term |

## Mathematical Formulation

### Objective Function

The system maximizes:

```
S(t) = Δ log Y / Δt - Δu / Δt
```

Where:
- `Y` is GWP (output)
- `u` is the unemployment rate
- This captures both economic growth and employment objectives

### Logit Evolution

For each resource `X` (capital, labour, compute) and use `Z` (goods, R&D, training, etc.):

```
b_{X,Z}(t+dt) = b_{X,Z}(t) + [g⁰_{X,Z} + κ_X(π_{X,Z} - π̄_X)] dt
```

Where:
- `b_{X,Z}` is the logit for allocating resource X to use Z
- `g⁰_{X,Z}` is the base (exogenous) growth rate
- `κ_X` is the adjustment speed for resource X
- `π_{X,Z}` is the marginal return for that allocation
- `π̄_X = Σ_Z F_{X,Z} π_{X,Z}` is the average return across uses

### Share Computation

Shares are derived from logits via softmax:

```
F_{X,Z}(t) = exp(b_{X,Z}(t)) / Σ_{Z'} exp(b_{X,Z'}(t))
```

This ensures:
- All shares are non-negative
- Shares sum to 1 for each resource
- Smooth transitions between allocations

## Parameters

### Base Growth Rates (yearly multipliers)

From the empirical table:

| Allocation | Base Growth | Current Share | Ceiling | Max Yearly Change |
|-----------|-------------|---------------|---------|-------------------|
| F_C (compute investment) | 1.5× | 0.1% of GWP | 2% | ±30% |
| F_C,T (training) | 4.5× | 5% of C | 10% | +30%/-20% |
| F_C,S (software R&D) | 3.0× | 3% of C | 50% | +200%/-30% |
| F_C,H (hardware R&D) | 1.2× | 0.5% of C | 10% | +20%/-10% |
| F_L,S (labour→software R&D) | 2.5× | 0.001% of L | 1% | ±30% |
| F_L,H (labour→hardware R&D) | 1.3× | 0.0001% of L | 0.3% | ±25% |
| F_K,H (capital→hardware R&D) | 1.3× | 1% of K | 10% | +50%/-30% |

### Speed Parameters (κ)

- `kappa_hardware = 0.1` (capital adjustment speed)
- `kappa_labour = 0.1` (labour adjustment speed)
- `kappa_compute = 0.3` (compute adjustment speed, faster than others)

## Constraints

### 1. Share Ceilings

Hard maximum limits on allocation fractions (e.g., training cannot exceed 10% of compute).

### 2. Maximum Yearly Changes

Limits on how fast allocations can grow or shrink:
- Prevents unrealistic jumps in resource allocation
- Asymmetric: typically allow faster growth than decline
- Example: training can grow by 30%/year but only decline by 20%/year

## Integration with Unemployment

The mechanism fully integrates with the existing unemployment tracking:

1. **First pass**: Compute production with current allocations
2. **Track freed labour**: Workers displaced by automation
3. **Labour market step**: Update unemployment based on:
   - Displacement from automation
   - Redeployment to new tasks
   - Job finding rates
4. **Second pass**: Recompute production with adjusted labour supply
5. **Objective computation**: Include unemployment change in S(t)

### Labour Pool Rules

When unemployment is enabled (`unemployment_enabled=True`):

- **Displacement**: Workers in automated tasks become unemployed
- **Redeployment**: Unemployed workers gradually find new jobs
- **Exclusion**: Workers cannot be rehired into >99% automated sectors
- **Full automation cap**: At full automation, labour force growth caps at employed level

## Usage

### Basic Example

```python
from core.model import SimulateTakeOff

model = SimulateTakeOff(
    # Set allocation rule to logit_growth
    allocation_rule='logit_growth',
    
    # Base growth rates (yearly multipliers)
    base_growth_frac_compute_training=4.5,
    base_growth_frac_compute_software_rnd=3.0,
    base_growth_frac_labour_software_rnd=2.5,
    # ... other growth rates ...
    
    # Max yearly changes
    max_change_frac_compute_training={'pos': 1.30, 'neg': 0.80},
    # ... other max changes ...
    
    # Speed parameters
    kappa_compute=0.3,
    kappa_labour=0.1,
    kappa_hardware=0.1,
    
    # Enable unemployment tracking
    unemployment_enabled=True,
    unemployment_params_legacy={
        'redeployment_rate': 0.5,
        'job_finding_base_rate': 0.5,
        # ... other unemployment params ...
    },
    
    # Other standard parameters
    # ...
)

model.run_simulation()
```

### Switching Between Allocation Rules

You can compare different allocation mechanisms by changing the `allocation_rule` parameter:

```python
# Replicator dynamics (original)
model_replicator = SimulateTakeOff(allocation_rule='replicator', ...)

# New logit-growth mechanism
model_logit = SimulateTakeOff(allocation_rule='logit_growth', ...)

# Run both and compare
model_replicator.run_simulation()
model_logit.run_simulation()
```

## Implementation Details

### File Structure

- `ftm/core/logit_allocation.py`: Core allocation logic
  - `objective_function()`: Computes S(t) from output growth and unemployment
  - `compute_marginal_returns()`: Estimates π_{X,Z} via perturbation or proxy
  - `apply_growth_rates_and_nudges()`: Updates logits
  - `logits_to_fractions()`: Softmax transformation
  - `apply_constraints()`: Enforces ceilings and max changes

- `ftm/core/model.py`: Integration
  - `_allocate_logit_growth()`: Main allocation method
  - Called from `allocate_fractional_inputs()` when `allocation_rule='logit_growth'`

### Marginal Return Estimation

Currently uses a **proxy method** based on production shares:
- Capital returns: `capital_share_goods`, `capital_share_hardware_rnd`
- Labour returns: `labour_share_goods`, etc.
- Training returns: Recent growth rate / training share

**Future enhancement**: Full perturbation method:
1. Save current state
2. Perturb each allocation's logit by ε
3. Recompute production for one step
4. Measure change in objective: π = (S^1 - S^0) / ε
5. Restore state

This would be more accurate but computationally expensive.

## Advantages

1. **Empirically grounded**: Base growth rates come from real-world trends
2. **Smooth transitions**: Softmax ensures gradual changes
3. **Realistic constraints**: Max yearly changes prevent unrealistic jumps
4. **Unemployment integration**: Objective directly accounts for employment
5. **Flexible**: Easy to adjust base trends or constraints

## Tuning Recommendations

### If allocations change too slowly:
- Increase κ parameters (e.g., `kappa_compute=0.5`)
- Relax max yearly change constraints

### If allocations are too volatile:
- Decrease κ parameters
- Tighten max yearly change constraints
- Lower base growth rates

### If automation is too slow:
- Increase `base_growth_frac_compute_training`
- Raise `frac_compute_training_ceiling`

### If unemployment is too high:
- Increase `redeployment_rate`
- Increase `job_finding_base_rate`
- Add unemployment penalty to objective (not currently implemented)

## Future Extensions

1. **Full perturbation-based returns**: More accurate marginal return estimation
2. **Time-varying base rates**: Allow base growth rates to change over time
3. **Sector-specific objectives**: Different objectives for goods vs R&D
4. **Learning from history**: Adapt κ and base rates based on past performance
5. **Multi-step lookahead**: Consider future consequences of current allocations 