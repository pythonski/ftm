# Plateau Scenario Implementation

This directory contains implementations of the "Plateau" scenario from the AAIPF final scenarios. The Plateau scenario is characterized by:

- **Data wall**: Diminishing returns from scaling due to data exhaustion
- **Investment slowdown**: Recession and trade tensions reduce AI investment
- **Agent verification problems**: Reward hacking and verifier limitations cap agent capabilities
- **Final training run**: FrontierAI's massive 2027 training run with two possible outcomes

## Files Overview

### Core Implementation
- `plateau_scenario.py`: Main implementation with time-varying parameter functions
- `plateau_bright_winter.json`: JSON configuration for "Bright Winter" ending
- `plateau_decentralized_mayhem.json`: JSON configuration for "Decentralized Mayhem" ending

### Examples
- `../examples/plateau_scenario_example.py`: Example script demonstrating both scenarios

## Key Features

### Time-Varying Parameters
The implementation uses the model's `_param_value` method to create time-varying parameters:

```python
# Software returns degrade due to data wall
def data_wall_software_returns(t_year):
    if t_year <= 2025:
        return 1.25  # baseline
    elif t_year <= 2026:
        return 1.25 * (1 - 0.3 * (t_year - 2025))  # 30% reduction
    else:
        return 1.25 * 0.7 * (1 - 0.5 * (t_year - 2026))  # further reduction
```

### Economic Shocks
The scenarios model several economic shocks:

1. **Recession Shock (2025-2027)**: Reduces investment in compute infrastructure
2. **Data Wall (2025+)**: Diminishing returns from algorithmic improvements
3. **Verification Crisis (2025+)**: Increasing difficulty of automation due to agent limitations
4. **Final Training Run (2027)**: Massive investment spike with different outcomes

### Two Endings

**Bright Winter**: Final training run fails → AI winter but steady progress
- Software returns continue to degrade
- Investment remains low
- Gradual but sustainable progress

**Decentralized Mayhem**: Final training run succeeds → Breakthrough but security chaos
- Software returns partially recover after 2027
- Automation requirements temporarily decrease
- Security issues create additional investment headwinds

## Usage

### Method 1: Using the Python Module

```python
from ftm.scenarios.plateau_scenario import (
    create_bright_winter_scenario,
    create_decentralized_mayhem_scenario,
    run_plateau_scenarios
)

# Run both scenarios
bright_winter, decentralized_mayhem = run_plateau_scenarios()

# Or run individually
bright_winter = create_bright_winter_scenario()
bright_winter.run_simulation()
```

### Method 2: Using JSON Configuration Files

```bash
# Run Bright Winter scenario
python ftm/core/model.py --param_json ftm/scenarios/plateau_bright_winter.json

# Run Decentralized Mayhem scenario
python ftm/core/model.py --param_json ftm/scenarios/plateau_decentralized_mayhem.json
```

### Method 3: Using the Example Script

```bash
cd ftm/examples
python plateau_scenario_example.py
```

## Key Timeline Events

- **2025**: Data wall becomes apparent, investment starts to slow
- **2026**: 30% reduction in software returns, recession deepens
- **2027**: FrontierAI's final training run (5x previous scale)
  - **Bright Winter**: Run fails, AI winter begins
  - **Decentralized Mayhem**: Run succeeds, breakthrough achieved
- **2028**: Security chaos (Mayhem) or AI winter settles (Winter)
- **2029+**: Slow recovery in both scenarios

## Parameter Modifications

The scenarios modify several key parameters from the baseline:

### Software Returns
- **Baseline**: Constant 1.25
- **Plateau**: Degrades from 1.25 → 0.44 due to data wall
- **Mayhem**: Partially recovers to 0.66 after 2027 breakthrough

### Investment Growth
- **GWP → Compute**: 0.1 → -0.09 (recession) → 0.02 (recovery)
- **Training Compute**: 0.15 → -0.15 (drought) → 0.45 (final run) → 0.03 (recovery)

### Automation Requirements
- **Training**: 1e36 → 4e36 (verification problems)
- **Runtime**: 1e17 → 1e17 * (1 + 0.8 * years_since_2025)

## Expected Outcomes

### Bright Winter
- Slower automation progress
- Lower peak training runs
- More gradual economic transformation
- Eventual stabilization at lower growth rates

### Decentralized Mayhem  
- Temporary acceleration after 2027
- Higher peak capabilities
- More chaotic trajectory
- Security-driven investment reductions

## Customization

You can modify the scenarios by:

1. **Editing time-varying functions** in `plateau_scenario.py`
2. **Adjusting shock parameters** (magnitude, timing, recovery rates)
3. **Creating new JSON configs** with different parameter values
4. **Combining shock types** for alternative scenario variants

## Validation

The scenarios reproduce key characteristics from the AAIPF narrative:
- ✅ Data wall limiting returns to scale
- ✅ Investment slowdown due to recession
- ✅ Agent verification problems
- ✅ Massive final training run in 2027
- ✅ Two distinct outcome paths
- ✅ Eventual stabilization at different equilibria

## See Also

- [AAIPF Final Scenarios](https://example.com/aaipf-scenarios) - Original scenario descriptions
- [Model Documentation](../core/README.md) - Core model documentation
- [Time-Varying Parameters](../docs/time-varying-parameters.md) - Guide to dynamic parameters 