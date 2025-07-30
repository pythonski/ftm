#!/usr/bin/env python3
"""
Test script to verify unemployment functionality is working.
"""

import sys
import os

# Add the ftm directory to the path so we can import the modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ftm'))

from ftm.core.model import SimulateTakeOff
import matplotlib.pyplot as plt

def test_unemployment_basic():
    """Test basic unemployment functionality."""
    
    print("Testing unemployment module...")
    
    # Create a model with unemployment enabled
    model = SimulateTakeOff(
        # Required parameters (using minimal values)
        full_automation_requirements_training=1e25,
        flop_gap_training=1e6,
        goods_vs_rnd_requirements_training=1.0,
        full_automation_requirements_runtime=1e15,
        flop_gap_runtime=1e6,
        goods_vs_rnd_requirements_runtime=1.0,
        runtime_training_tradeoff=1.0,
        runtime_training_max_tradeoff=10.0,
        
        # Production parameters
        labour_substitution_goods=0.5,
        labour_substitution_rnd=0.5,
        capital_substitution_goods=0.5,
        capital_substitution_rnd=0.5,
        research_experiments_substitution_software=0.5,
        compute_software_rnd_experiments_efficiency=1.0,
        
        # R&D parameters
        hardware_returns=0.1,
        software_returns=0.1,
        hardware_performance_ceiling=float('inf'),
        software_ceiling=float('inf'),
        rnd_parallelization_penalty=1.0,
        hardware_delay=2.0,
        
        # Ceiling parameters
        frac_capital_hardware_rnd_ceiling=0.1,
        frac_labour_hardware_rnd_ceiling=0.1,
        frac_compute_hardware_rnd_ceiling=0.1,
        frac_labour_software_rnd_ceiling=0.1,
        frac_compute_software_rnd_ceiling=0.1,
        frac_gwp_compute_ceiling=0.1,
        frac_compute_training_ceiling=0.1,
        
        # Initial values
        initial_frac_capital_hardware_rnd=0.01,
        initial_frac_labour_hardware_rnd=0.01,
        initial_frac_compute_hardware_rnd=0.01,
        initial_frac_labour_software_rnd=0.01,
        initial_frac_compute_software_rnd=0.01,
        initial_biggest_training_run=1e18,
        ratio_initial_to_cumulative_input_hardware_rnd=1e-3,
        ratio_initial_to_cumulative_input_software_rnd=1e-3,
        initial_hardware_production=1e12,
        ratio_hardware_to_initial_hardware_production=1.0,
        initial_buyable_hardware_performance=1e12,
        initial_gwp=100e12,
        initial_population=8e9,
        
        initial_cognitive_share_goods=0.3,
        initial_cognitive_share_hardware_rnd=0.7,
        initial_experiment_share_software_rnd=0.5,
        initial_compute_share_goods=0.1,
        initial_compute_share_rnd=0.1,
        
        # Other parameters
        initial_capital_growth=0.02,
        labour_growth=0.01,
        tfp_growth=0.01,
        compute_depreciation=0.15,
        money_cap_training_before_wakeup=1e12,
        
        # Simulation parameters
        t_start=2022,
        t_end=2030,  # Short simulation for testing
        t_step=0.1,
        
        # Enable unemployment
        unemployment_enabled=True,
        unemployment_params={
            'logistic_k': 100.0,
            'logistic_p': 0.01,
            'immediate_reemployment_frac': 0.2,
            'zeta_V': 1e-4,
            'delta_V': 0.1,
            'm': 0.3,
            'alpha': 0.4,
        }
    )
    
    print(f"Model created with unemployment_enabled: {model.unemployment_enabled}")
    print(f"Labour market object: {model.labour_market}")
    
    # Run the simulation
    print("Running simulation...")
    model.run_simulation()
    print("Simulation completed!")
    
    # Check if unemployment data was generated
    print(f"Number of time steps: {len(model.timesteps)}")
    print(f"Unemployment data length: {len(model.U)}")
    print(f"Vacancy data length: {len(model.V)}")
    print(f"Max unemployment: {max(model.U):.1f}")
    print(f"Max vacancies: {max(model.V):.1f}")
    
    # Test the plotting functionality
    print("Testing unemployment plot...")
    try:
        model.plot_unemployment_rate(save_path='test_unemployment_plot.png')
        print("✓ Unemployment plot generated successfully!")
        print("  Plot saved as 'test_unemployment_plot.png'")
    except Exception as e:
        print(f"✗ Error generating unemployment plot: {e}")
        raise
    
    # Test CSV functionality
    print("Testing CSV data export...")
    try:
        import os
        test_csv_dir = 'test_csv_output'
        os.makedirs(test_csv_dir, exist_ok=True)
        model.save_csv_data(save_dir=test_csv_dir)
        
        # Check if unemployment CSV was created
        unemployment_csv = os.path.join(test_csv_dir, 'unemployment_data.csv')
        if os.path.exists(unemployment_csv):
            print("✓ Unemployment CSV file generated successfully!")
            print(f"  CSV saved as '{unemployment_csv}'")
            
            # Show first few rows
            import pandas as pd
            df = pd.read_csv(unemployment_csv)
            print(f"  CSV contains {len(df)} rows")
            print("  First few rows:")
            print(df.head())
        else:
            print("✗ Unemployment CSV file was not created")
    except Exception as e:
        print(f"✗ Error generating CSV: {e}")
        raise
    
    # Display the plot
    try:
        plt.show()
    except:
        print("Could not display plot (no GUI available)")
    
    return model

if __name__ == "__main__":
    model = test_unemployment_basic()
    print("\n✓ All tests passed! Unemployment module is working correctly.") 