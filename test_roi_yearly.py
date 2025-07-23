#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'ftm'))

from ftm.core.model import SimulateTakeOff

def test_yearly_roi():
    """Test the year-on-year ROI calculation"""
    
    # Create a simple model with cooldown enabled
    model = SimulateTakeOff(
        # Basic parameters
        full_automation_requirements_training=1e20,
        flop_gap_training=1e6,
        goods_vs_rnd_requirements_training=1,
        full_automation_requirements_runtime=1e15,
        flop_gap_runtime=1e6,
        goods_vs_rnd_requirements_runtime=1,
        runtime_training_tradeoff=1,
        runtime_training_max_tradeoff=1,
        
        # Production parameters
        labour_substitution_goods=0.5,
        labour_substitution_rnd=0.5,
        capital_substitution_goods=0.5,
        capital_substitution_rnd=0.5,
        research_experiments_substitution_software=0.5,
        compute_software_rnd_experiments_efficiency=1,
        
        # R&D parameters
        hardware_returns=0.1,
        software_returns=0.1,
        hardware_performance_ceiling=1e20,
        software_ceiling=1e20,
        rnd_parallelization_penalty=1,
        hardware_delay=0,
        
        # Fractional inputs
        frac_capital_hardware_rnd_growth=0.1,
        frac_labour_hardware_rnd_growth=0.1,
        frac_compute_hardware_rnd_growth=0.1,
        frac_labour_software_rnd_growth=0.1,
        frac_compute_software_rnd_growth=0.1,
        frac_gwp_compute_growth=0.1,
        frac_compute_training_growth=0.1,
        
        # Ceilings
        frac_capital_hardware_rnd_ceiling=0.5,
        frac_labour_hardware_rnd_ceiling=0.5,
        frac_compute_hardware_rnd_ceiling=0.5,
        frac_labour_software_rnd_ceiling=0.5,
        frac_compute_software_rnd_ceiling=0.5,
        frac_gwp_compute_ceiling=0.5,
        frac_compute_training_ceiling=0.5,
        
        # Initial values
        initial_frac_capital_hardware_rnd=0.1,
        initial_frac_labour_hardware_rnd=0.1,
        initial_frac_compute_hardware_rnd=0.1,
        initial_frac_labour_software_rnd=0.1,
        initial_frac_compute_software_rnd=0.1,
        initial_biggest_training_run=1e10,
        ratio_initial_to_cumulative_input_hardware_rnd=1,
        ratio_initial_to_cumulative_input_software_rnd=1,
        initial_hardware_production=1e10,
        ratio_hardware_to_initial_hardware_production=1,
        initial_buyable_hardware_performance=1e10,
        initial_gwp=1e12,
        initial_population=1e9,
        initial_cognitive_share_goods=0.7,
        initial_cognitive_share_hardware_rnd=0.7,
        initial_experiment_share_software_rnd=0.3,
        initial_compute_share_goods=0.1,
        initial_compute_share_rnd=0.1,
        
        # Other parameters
        rampup_trigger=0.1,
        initial_capital_growth=0.02,
        labour_growth=0.01,
        tfp_growth=0.01,
        compute_depreciation=0.1,
        money_cap_training_before_wakeup=1e12,
        
        # Simulation parameters
        t_start=2022,
        t_end=2025,  # Short simulation to see yearly ROI
        t_step=0.1,
        
        # Cooldown parameters
        cooldown_enabled=True,
        cooldown_threshold=0.8,  # Lower threshold to trigger more easily
        cooldown_window=1,       # Trigger after 1 year
        cooldown_payoff_scale=0.5,
        cooldown_goods_boost=0.0,
        
        # Use replicator dynamics
        allocation_rule='replicator'
    )
    
    print("Running simulation with year-on-year ROI calculation...")
    print("=" * 60)
    
    # Run the simulation
    model.run_simulation()
    
    print("\n" + "=" * 60)
    print("Simulation complete!")
    print(f"Final ROI values: {model.roi_ai_yearly[-10:]}")  # Last 10 values
    print(f"Final cooldown years: {model.roi_below_years[-10:]}")
    print(f"Cooldown active at end: {model.cooldown[-1]}")

if __name__ == "__main__":
    test_yearly_roi() 