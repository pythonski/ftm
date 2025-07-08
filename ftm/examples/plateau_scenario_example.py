#!/usr/bin/env python3
"""
Example script demonstrating the Plateau scenario implementation.

This script shows how to run the Plateau scenario with its two different endings
and compare the results.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from scenarios.plateau_scenario import (
    create_bright_winter_scenario,
    create_decentralized_mayhem_scenario,
    run_plateau_scenarios
)
import matplotlib.pyplot as plt
import numpy as np


def main():
    """Run the Plateau scenario example."""
    
    print("=== PLATEAU SCENARIO EXAMPLE ===")
    print("This script demonstrates the Plateau scenario with two endings:")
    print("1. Bright Winter: Final training run fails, AI winter but continued progress")
    print("2. Decentralized Mayhem: Final training run succeeds, breakthrough but security chaos")
    print()
    
    # Run both scenarios
    print("Running simulations...")
    bright_winter, decentralized_mayhem = run_plateau_scenarios()
    
    # Print key results
    print("\n=== RESULTS COMPARISON ===")
    
    print(f"\nBright Winter:")
    print(f"  AGI Year: {bright_winter.agi_year}")
    print(f"  Full Automation (Goods): {bright_winter.timeline_metrics['automation_gns_100%']}")
    print(f"  Rampup Start: {bright_winter.rampup_start}")
    print(f"  Final GWP: {bright_winter.gwp[-1]:.2e}")
    print(f"  Final Training Run: {bright_winter.biggest_training_run[-1]:.2e}")
    
    print(f"\nDecentralized Mayhem:")
    print(f"  AGI Year: {decentralized_mayhem.agi_year}")
    print(f"  Full Automation (Goods): {decentralized_mayhem.timeline_metrics['automation_gns_100%']}")
    print(f"  Rampup Start: {decentralized_mayhem.rampup_start}")
    print(f"  Final GWP: {decentralized_mayhem.gwp[-1]:.2e}")
    print(f"  Final Training Run: {decentralized_mayhem.biggest_training_run[-1]:.2e}")
    
    # Create comparison plots
    create_comparison_plots(bright_winter, decentralized_mayhem)
    
    print("\n=== ANALYSIS ===")
    analyze_scenarios(bright_winter, decentralized_mayhem)


def create_comparison_plots(bright_winter, decentralized_mayhem):
    """Create comparison plots for both scenarios."""
    
    plt.figure(figsize=(16, 12))
    
    # Plot 1: GWP comparison
    plt.subplot(3, 2, 1)
    plt.plot(bright_winter.timesteps, bright_winter.gwp, 
             label='Bright Winter', color='blue', linewidth=2)
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.gwp, 
             label='Decentralized Mayhem', color='red', linewidth=2)
    plt.yscale('log')
    plt.title('GWP Comparison')
    plt.xlabel('Year')
    plt.ylabel('GWP (log scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Training runs
    plt.subplot(3, 2, 2)
    plt.plot(bright_winter.timesteps, bright_winter.biggest_training_run, 
             label='Bright Winter', color='blue', linewidth=2)
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.biggest_training_run, 
             label='Decentralized Mayhem', color='red', linewidth=2)
    plt.yscale('log')
    plt.title('Largest Training Run')
    plt.xlabel('Year')
    plt.ylabel('FLOP (log scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Automation progress (goods)
    plt.subplot(3, 2, 3)
    plt.plot(bright_winter.timesteps, bright_winter.frac_tasks_automated_goods * 100, 
             label='Bright Winter', color='blue', linewidth=2)
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.frac_tasks_automated_goods * 100, 
             label='Decentralized Mayhem', color='red', linewidth=2)
    plt.title('Automation Progress (Goods)')
    plt.xlabel('Year')
    plt.ylabel('Percentage of Tasks Automated')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Software progress
    plt.subplot(3, 2, 4)
    plt.plot(bright_winter.timesteps, bright_winter.software, 
             label='Bright Winter', color='blue', linewidth=2)
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.software, 
             label='Decentralized Mayhem', color='red', linewidth=2)
    plt.yscale('log')
    plt.title('Software Progress')
    plt.xlabel('Year')
    plt.ylabel('Software Performance (log scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Compute investment fraction
    plt.subplot(3, 2, 5)
    plt.plot(bright_winter.timesteps, bright_winter.frac_gwp_compute * 100, 
             label='Bright Winter', color='blue', linewidth=2)
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.frac_gwp_compute * 100, 
             label='Decentralized Mayhem', color='red', linewidth=2)
    plt.title('Compute Investment (% of GWP)')
    plt.xlabel('Year')
    plt.ylabel('Percentage')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Training compute fraction
    plt.subplot(3, 2, 6)
    plt.plot(bright_winter.timesteps, bright_winter.frac_compute_training * 100, 
             label='Bright Winter', color='blue', linewidth=2)
    plt.plot(decentralized_mayhem.timesteps, decentralized_mayhem.frac_compute_training * 100, 
             label='Decentralized Mayhem', color='red', linewidth=2)
    plt.title('Training Compute (% of Total Compute)')
    plt.xlabel('Year')
    plt.ylabel('Percentage')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plateau_scenarios_comparison.png', dpi=300, bbox_inches='tight')
    print("\nPlots saved as 'plateau_scenarios_comparison.png'")
    plt.show()


def analyze_scenarios(bright_winter, decentralized_mayhem):
    """Analyze the key differences between scenarios."""
    
    print("Key Differences:")
    
    # Timeline differences
    bw_agi = bright_winter.agi_year
    dm_agi = decentralized_mayhem.agi_year
    
    if bw_agi is not None and dm_agi is not None:
        print(f"  AGI timing difference: {abs(bw_agi - dm_agi):.1f} years")
    
    # Economic impact
    bw_final_gwp = bright_winter.gwp[-1]
    dm_final_gwp = decentralized_mayhem.gwp[-1]
    gwp_ratio = dm_final_gwp / bw_final_gwp
    
    print(f"  Final GWP ratio (Mayhem/Winter): {gwp_ratio:.2f}x")
    
    # Training compute peaks
    bw_peak_training = np.max(bright_winter.biggest_training_run)
    dm_peak_training = np.max(decentralized_mayhem.biggest_training_run)
    training_ratio = dm_peak_training / bw_peak_training
    
    print(f"  Peak training run ratio (Mayhem/Winter): {training_ratio:.2f}x")
    
    # Automation rates
    bw_final_automation = bright_winter.frac_tasks_automated_goods[-1]
    dm_final_automation = decentralized_mayhem.frac_tasks_automated_goods[-1]
    
    print(f"  Final automation rate (Bright Winter): {bw_final_automation:.1%}")
    print(f"  Final automation rate (Decentralized Mayhem): {dm_final_automation:.1%}")
    
    # Software progress
    bw_software_improvement = bright_winter.software[-1] / bright_winter.software[0]
    dm_software_improvement = decentralized_mayhem.software[-1] / decentralized_mayhem.software[0]
    
    print(f"  Software improvement (Bright Winter): {bw_software_improvement:.1f}x")
    print(f"  Software improvement (Decentralized Mayhem): {dm_software_improvement:.1f}x")


def show_scenario_timeline():
    """Show the timeline of events in the Plateau scenario."""
    
    print("\n=== PLATEAU SCENARIO TIMELINE ===")
    print("2025: Data wall becomes apparent, investment starts to slow")
    print("2026: 30% reduction in software returns, recession deepens")
    print("2027: FrontierAI's final training run (5x previous scale)")
    print("      - Bright Winter: Run fails, AI winter begins")
    print("      - Decentralized Mayhem: Run succeeds, breakthrough achieved")
    print("2028: Security chaos (Mayhem) or AI winter settles (Winter)")
    print("2029: Slow recovery in both scenarios")


if __name__ == "__main__":
    show_scenario_timeline()
    main() 