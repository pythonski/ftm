"""
Plateau Scenario Implementation

This module implements the "Plateau" scenario from the AAIPF final scenarios,
characterized by:
- Data wall causing diminishing returns from scaling
- Investment slowdown due to recession and trade tensions
- Agent verification problems limiting automation
- FrontierAI's final training run in 2027
- Two possible endings (Bright Winter vs Decentralized Mayhem)
"""

import numpy as np
from ..core.model import SimulateTakeOff
from ..core.utils import get_parameter_table


def data_wall_software_returns(t_year):
    """
    Software returns degrade over time due to data wall.
    
    Timeline:
    - 2025: Data wall becomes apparent
    - 2026: 30% reduction in returns
    - 2027+: Further 50% reduction
    """
    baseline_returns = 1.25
    
    if t_year <= 2025:
        return baseline_returns
    elif t_year <= 2026:
        # Linear degradation to 70% of baseline by 2026
        degradation_factor = 1 - 0.3 * (t_year - 2025)
        return baseline_returns * degradation_factor
    else:
        # Further degradation after 2026
        post_2026_factor = 0.7 * (1 - 0.5 * min(1, (t_year - 2026)))
        return baseline_returns * post_2026_factor


def recession_shock_gwp_compute_growth(t_year):
    """
    Investment in compute infrastructure affected by recession and trade war.
    
    Timeline:
    - 2025: Recession begins to impact investment
    - 2026-2027: Investment contraction peaks
    - 2028+: Slow recovery
    """
    if t_year <= 2025:
        return 0.1  # baseline growth
    elif t_year <= 2027:
        # Investment contraction during recession
        return -0.05 - 0.02 * (t_year - 2025)  # Gets worse over time
    else:
        return 0.02  # slow recovery


def recession_shock_training_growth(t_year):
    """
    Training compute investment affected by funding drought.
    
    Timeline:
    - 2025: Funding starts to dry up
    - 2026-2027: Sharp reduction in training investment
    - 2028+: Modest recovery
    """
    if t_year <= 2025:
        return 0.15  # baseline training investment growth
    elif t_year <= 2026:
        return -0.1  # sharp reduction
    elif t_year <= 2027:
        return -0.15  # even sharper reduction
    else:
        return 0.03  # modest recovery


def dynamic_automation_requirements_training(t_year):
    """
    Training requirements for automation increase due to verification problems.
    
    Timeline:
    - 2025: Post-training reveals verification issues
    - 2026+: Problems become more apparent, making automation harder
    """
    base_requirement = 1e36
    
    if t_year <= 2025:
        return base_requirement
    elif t_year <= 2027:
        # Requirements increase as verification problems become apparent
        multiplier = 1 + 1.5 * (t_year - 2025)
        return base_requirement * multiplier
    else:
        # Stabilizes at 3x harder after 2027
        return base_requirement * 4


def dynamic_automation_requirements_runtime(t_year):
    """
    Runtime requirements increase due to agent reliability issues.
    """
    base_requirement = 1e17
    
    if t_year <= 2025:
        return base_requirement
    else:
        # Runtime requirements increase due to agent reliability issues
        multiplier = 1 + 0.8 * (t_year - 2025)
        return base_requirement * multiplier


def final_training_run_2027(t_year):
    """
    FrontierAI's final massive training run in 2027.
    
    This represents a one-time boost to training compute allocation
    for the final hail-mary attempt.
    """
    base_allocation = 0.05
    
    if 2027 <= t_year < 2027.5:  # 6-month period in 2027
        return base_allocation * 3  # 3x boost for final run
    else:
        return base_allocation


def create_plateau_base_params():
    """
    Create base parameters for the Plateau scenario.
    """
    # Start with default parameters
    parameter_table = get_parameter_table(tradeoff_enabled=True)
    base_params = {parameter: row['Best guess'] for parameter, row in parameter_table.iterrows()}
    
    # Apply scenario-specific modifications
    base_params.update({
        # Data wall effects
        'software_returns': data_wall_software_returns,
        'software_ceiling': 1e4,  # Lower ceiling due to data limits
        
        # Investment slowdown
        'frac_gwp_compute_growth': recession_shock_gwp_compute_growth,
        'frac_compute_training_growth': recession_shock_training_growth,
        
        # Agent verification problems
        'full_automation_requirements_training': dynamic_automation_requirements_training,
        'full_automation_requirements_runtime': dynamic_automation_requirements_runtime,
        
        # Hardware also affected by investment slowdown
        'frac_compute_hardware_rnd_growth': lambda t: max(0.01, 0.05 - 0.02 * max(0, t - 2025)),
        'frac_labour_hardware_rnd_growth': lambda t: max(0.005, 0.02 - 0.01 * max(0, t - 2025)),
        
        # Energy concerns slow adoption
        'rampup_trigger': 0.05,  # Higher threshold for rampup
        
        # Simulation parameters
        't_start': 2022,
        't_end': 2035,  # Most action happens by 2035
        't_step': 0.1,
        'dynamic_t_end': True,
    })
    
    return base_params


def create_bright_winter_scenario():
    """
    Ending A: Bright Winter
    
    FrontierAI's final training run fails, leading to AI winter but
    continued practical progress.
    """
    params = create_plateau_base_params()
    
    # Final training run happens but doesn't deliver breakthrough
    params['frac_compute_training_growth'] = final_training_run_2027
    
    # No breakthrough - software returns continue to degrade
    params['software_returns'] = data_wall_software_returns
    
    # Automation remains hard
    params['full_automation_requirements_training'] = dynamic_automation_requirements_training
    
    params['title'] = "Plateau - Bright Winter"
    
    return SimulateTakeOff(**params)


def create_decentralized_mayhem_scenario():
    """
    Ending B: Decentralized Mayhem
    
    FrontierAI's final training run succeeds, leading to breakthrough
    but then security issues with open-source models.
    """
    params = create_plateau_base_params()
    
    def breakthrough_software_returns(t_year):
        """Software returns improve after 2027 breakthrough."""
        base_returns = data_wall_software_returns(t_year)
        if t_year >= 2027:
            # Breakthrough restores some returns
            return base_returns * 1.5
        return base_returns
    
    def post_breakthrough_automation(t_year):
        """Automation becomes easier after breakthrough."""
        base_requirement = dynamic_automation_requirements_training(t_year)
        if t_year >= 2027:
            # Breakthrough makes automation easier temporarily
            return base_requirement * 0.7
        return base_requirement
    
    def security_chaos_investment(t_year):
        """Investment affected by security chaos after breakthrough."""
        base_growth = recession_shock_gwp_compute_growth(t_year)
        if t_year >= 2028:
            # Security chaos further reduces investment
            return base_growth - 0.03
        return base_growth
    
    # Apply breakthrough effects
    params['software_returns'] = breakthrough_software_returns
    params['full_automation_requirements_training'] = post_breakthrough_automation
    params['frac_gwp_compute_growth'] = security_chaos_investment
    params['frac_compute_training_growth'] = final_training_run_2027
    
    params['title'] = "Plateau - Decentralized Mayhem"
    
    return SimulateTakeOff(**params)


def run_plateau_scenarios():
    """
    Run both endings of the Plateau scenario.
    
    Returns:
        tuple: (bright_winter_model, decentralized_mayhem_model)
    """
    print("Running Plateau Scenario - Bright Winter...")
    bright_winter = create_bright_winter_scenario()
    bright_winter.run_simulation()
    
    print("Running Plateau Scenario - Decentralized Mayhem...")
    decentralized_mayhem = create_decentralized_mayhem_scenario()
    decentralized_mayhem.run_simulation()
    
    return bright_winter, decentralized_mayhem


if __name__ == "__main__":
    # Run both scenarios
    bright_winter, decentralized_mayhem = run_plateau_scenarios()
    
    # Print key metrics
    print("\n=== BRIGHT WINTER RESULTS ===")
    print(f"AGI Year: {bright_winter.agi_year}")
    print(f"Full Automation (Goods): {bright_winter.timeline_metrics['automation_gns_100%']}")
    print(f"GWP Growth Takeoff: {bright_winter.takeoff_metrics['gwp_growth']}")
    
    print("\n=== DECENTRALIZED MAYHEM RESULTS ===")
    print(f"AGI Year: {decentralized_mayhem.agi_year}")
    print(f"Full Automation (Goods): {decentralized_mayhem.timeline_metrics['automation_gns_100%']}")
    print(f"GWP Growth Takeoff: {decentralized_mayhem.takeoff_metrics['gwp_growth']}")
    
    # Plot both scenarios
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(15, 10))
    
    # GWP comparison
    plt.subplot(2, 2, 1)
    plt.plot(bright_winter.timesteps, bright_winter.gwp, label='Bright Winter', color='blue')
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.gwp, label='Decentralized Mayhem', color='red')
    plt.yscale('log')
    plt.title('GWP Comparison')
    plt.legend()
    
    # Training runs
    plt.subplot(2, 2, 2)
    plt.plot(bright_winter.timesteps, bright_winter.biggest_training_run, label='Bright Winter', color='blue')
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.biggest_training_run, label='Decentralized Mayhem', color='red')
    plt.yscale('log')
    plt.title('Largest Training Run')
    plt.legend()
    
    # Automation progress
    plt.subplot(2, 2, 3)
    plt.plot(bright_winter.timesteps, bright_winter.frac_tasks_automated_goods * 100, label='Bright Winter', color='blue')
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.frac_tasks_automated_goods * 100, label='Decentralized Mayhem', color='red')
    plt.title('Automation Progress (Goods)')
    plt.ylabel('Percentage')
    plt.legend()
    
    # Software progress
    plt.subplot(2, 2, 4)
    plt.plot(bright_winter.timesteps, bright_winter.software, label='Bright Winter', color='blue')
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.software, label='Decentralized Mayhem', color='red')
    plt.yscale('log')
    plt.title('Software Progress')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('plateau_scenarios_comparison.png', dpi=300, bbox_inches='tight')
    plt.show() 