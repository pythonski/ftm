"""
Example script demonstrating the new logit_growth allocation mechanism.

This shows how to use the growth-rate-based allocation system with:
- Base growth rates from exogenous trends
- Return-driven nudges based on objective function (output growth - unemployment change)
- Constraints on share ceilings and max yearly changes
- Unemployment tracking with labour pool rules
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.model import SimulateTakeOff
import matplotlib.pyplot as plt


def create_logit_growth_model():
    """Create a model instance using the logit_growth allocation rule."""
    
    # Base parameters (you can adjust these)
    params = {
        # Use the new allocation rule
        'allocation_rule': 'logit_growth',
        
        # Automation thresholds (standard values)
        'full_automation_requirements_training': 1e35,
        'flop_gap_training': 1e8,
        'goods_vs_rnd_requirements_training': 1.0,
        'full_automation_requirements_runtime': 1e15,
        'flop_gap_runtime': 1e8,
        'goods_vs_rnd_requirements_runtime': 1.0,
        'runtime_training_tradeoff': 0.5,
        'runtime_training_max_tradeoff': 100,
        
        # Production parameters
        'labour_substitution_goods': 0.8,
        'labour_substitution_rnd': 0.8,
        'capital_substitution_goods': 0.5,
        'capital_substitution_rnd': 0.5,
        'research_experiments_substitution_software': 0.5,
        'compute_software_rnd_experiments_efficiency': 0.1,
        
        # R&D parameters
        'hardware_returns': 0.1,
        'software_returns': 0.1,
        'hardware_performance_ceiling': float('inf'),
        'software_ceiling': float('inf'),
        'rnd_parallelization_penalty': 0.7,
        'hardware_delay': 2.0,
        
        # Ceilings
        'frac_capital_hardware_rnd_ceiling': 0.10,
        'frac_labour_hardware_rnd_ceiling': 0.003,
        'frac_compute_hardware_rnd_ceiling': 0.10,
        'frac_labour_software_rnd_ceiling': 0.01,
        'frac_compute_software_rnd_ceiling': 0.50,
        'frac_gwp_compute_ceiling': 0.02,
        'frac_compute_training_ceiling': 0.10,
        
        # Initial values
        'initial_frac_capital_hardware_rnd': 0.01,
        'initial_frac_labour_hardware_rnd': 0.000001,
        'initial_frac_compute_hardware_rnd': 0.005,
        'initial_frac_labour_software_rnd': 0.00001,
        'initial_frac_compute_software_rnd': 0.03,
        'initial_biggest_training_run': 1e24,
        'ratio_initial_to_cumulative_input_hardware_rnd': 100,
        'ratio_initial_to_cumulative_input_software_rnd': 100,
        'initial_hardware_production': 1e21,
        'ratio_hardware_to_initial_hardware_production': 10,
        'initial_buyable_hardware_performance': 1e17,
        'initial_gwp': 100e12,
        'initial_population': 8e9,
        'initial_cognitive_share_goods': 0.5,
        'initial_cognitive_share_hardware_rnd': 0.5,
        'initial_experiment_share_software_rnd': 0.5,
        'initial_compute_share_goods': 0.001,
        'initial_compute_share_rnd': 0.01,
        
        # Other
        'initial_capital_growth': 0.03,
        'labour_growth': 0.01,
        'tfp_growth': 0.01,
        'compute_depreciation': 0.2,
        'money_cap_training_before_wakeup': float('inf'),
        
        # Simulation parameters
        't_start': 2024,
        't_end': 2050,
        't_step': 0.1,
        
        # Base growth rates (yearly multipliers from the table)
        'base_growth_frac_gwp_compute': 1.5,
        'base_growth_frac_compute_training': 4.5,
        'base_growth_frac_compute_software_rnd': 3.0,
        'base_growth_frac_compute_hardware_rnd': 1.2,
        'base_growth_frac_labour_software_rnd': 2.5,
        'base_growth_frac_labour_hardware_rnd': 1.3,
        'base_growth_frac_capital_hardware_rnd': 1.3,
        
        # Max yearly changes (as multipliers)
        'max_change_frac_gwp_compute': {'pos': 1.30, 'neg': 0.70},
        'max_change_frac_compute_training': {'pos': 1.30, 'neg': 0.80},
        'max_change_frac_compute_software_rnd': {'pos': 3.00, 'neg': 0.70},
        'max_change_frac_compute_hardware_rnd': {'pos': 1.20, 'neg': 0.90},
        'max_change_frac_labour_software_rnd': {'pos': 1.30, 'neg': 0.70},
        'max_change_frac_labour_hardware_rnd': {'pos': 1.25, 'neg': 0.75},
        'max_change_frac_capital_hardware_rnd': {'pos': 1.50, 'neg': 0.70},
        
        # Kappa parameters (speed of adjustment)
        'kappa_hardware': 0.1,
        'kappa_labour': 0.1,
        'kappa_compute': 0.3,
        
        # Unemployment tracking
        'unemployment_enabled': True,
        'unemployment_params_legacy': {
            'redeployment_rate': 0.5,
            'job_finding_base_rate': 0.5,
            'scarring_lambda': 0.1,
            'displacement_k': 10.0,
            'displacement_mid': 0.5,
            'second_pass_enabled': True,
            'lambda_U': 0.0,  # No unemployment penalty in objective
        },
    }
    
    return SimulateTakeOff(**params)


def run_and_plot():
    """Run the model and plot key results."""
    
    print("Creating model with logit_growth allocation...")
    model = create_logit_growth_model()
    
    print("Running simulation...")
    model.run_simulation()
    
    print(f"Simulation complete. Final year: {model.t_end:.1f}")
    
    # Plot results
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    
    # GWP
    axes[0, 0].semilogy(model.timesteps, model.gwp)
    axes[0, 0].set_ylabel('GWP ($)')
    axes[0, 0].set_title('World GDP')
    axes[0, 0].grid(True)
    
    # Automation
    axes[0, 1].plot(model.timesteps, model.frac_automatable_tasks, label='Automatable')
    axes[0, 1].plot(model.timesteps, model.frac_tasks_automated_goods, label='Automated (goods)')
    axes[0, 1].plot(model.timesteps, model.frac_tasks_automated_rnd, label='Automated (R&D)')
    axes[0, 1].set_ylabel('Fraction')
    axes[0, 1].set_title('Task Automation')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Labour allocations
    axes[1, 0].plot(model.timesteps, model.frac_labour_goods, label='Goods')
    axes[1, 0].plot(model.timesteps, model.frac_labour_hardware_rnd, label='Hardware R&D')
    axes[1, 0].plot(model.timesteps, model.frac_labour_software_rnd, label='Software R&D')
    axes[1, 0].set_ylabel('Fraction of labour')
    axes[1, 0].set_title('Labour Allocation')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Compute allocations
    axes[1, 1].plot(model.timesteps, model.frac_compute_goods, label='Goods')
    axes[1, 1].plot(model.timesteps, model.frac_compute_hardware_rnd, label='Hardware R&D')
    axes[1, 1].plot(model.timesteps, model.frac_compute_software_rnd, label='Software R&D')
    axes[1, 1].plot(model.timesteps, model.frac_compute_training, label='Training')
    axes[1, 1].set_ylabel('Fraction of compute')
    axes[1, 1].set_title('Compute Allocation')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Unemployment
    if model.unemployment_enabled:
        total_workforce = model.labour + model.U
        unemployment_rate = model.U / total_workforce
        axes[2, 0].plot(model.timesteps, unemployment_rate * 100)
        axes[2, 0].set_ylabel('Unemployment rate (%)')
        axes[2, 0].set_title('Unemployment Rate')
        axes[2, 0].grid(True)
    
    # Software progress
    axes[2, 1].semilogy(model.timesteps, model.software)
    axes[2, 1].set_ylabel('Software level')
    axes[2, 1].set_title('Software Progress')
    axes[2, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('logit_growth_results.png', dpi=150)
    print("Plot saved to logit_growth_results.png")
    plt.show()


if __name__ == '__main__':
    run_and_plot() 