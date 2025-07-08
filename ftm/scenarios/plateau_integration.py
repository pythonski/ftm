"""
Integration of Plateau Scenarios with Existing Framework

This module shows how to integrate the Plateau scenarios into the existing
scenario framework used by the model.
"""

from ..core.scenarios import ScenarioRunner, ScenarioGroup, Scenario, MetricDescription, Metric
from ..core.utils import log
from .plateau_scenario import create_bright_winter_scenario, create_decentralized_mayhem_scenario
import numpy as np


class PlateauScenarioRunner(ScenarioRunner):
    """Extended scenario runner that includes Plateau scenarios."""
    
    def simulate_all_scenarios(self):
        """Run all scenarios including Plateau variants."""
        
        # Run the original scenarios
        groups = super().simulate_all_scenarios()
        
        # Add Plateau scenarios
        log.info('Running Plateau scenarios...')
        plateau_group = self.simulate_plateau_scenarios()
        groups.append(plateau_group)
        
        self.groups = groups
        return groups
    
    def simulate_plateau_scenarios(self):
        """Simulate both Plateau scenario endings."""
        
        log.info('  Bright Winter scenario...')
        bright_winter_model = create_bright_winter_scenario()
        bright_winter_model.run_simulation()
        
        log.info('  Decentralized Mayhem scenario...')
        decentralized_mayhem_model = create_decentralized_mayhem_scenario()
        decentralized_mayhem_model.run_simulation()
        
        # Create scenario objects
        scenarios = [
            PlateauScenario('Bright Winter', bright_winter_model, {}),
            PlateauScenario('Decentralized Mayhem', decentralized_mayhem_model, {}),
        ]
        
        # Create a fake parameter table for consistency
        fake_parameter_table = create_fake_plateau_parameter_table()
        
        return ScenarioGroup('Plateau', scenarios, fake_parameter_table)


class PlateauScenario(Scenario):
    """Plateau-specific scenario that includes additional metrics."""
    
    def __init__(self, name, model, params):
        super().__init__(name, model, params)
        
        # Add plateau-specific metrics
        plateau_metrics = self.compute_plateau_metrics(model)
        self.metrics.extend(plateau_metrics)
    
    def compute_plateau_metrics(self, model):
        """Compute metrics specific to the Plateau scenario."""
        
        metrics = []
        
        # Data wall impact
        if hasattr(model, 'software') and len(model.software) > 0:
            software_degradation = 1 - (model.software[-1] / model.software[0])
            metrics.append(Metric('software_degradation', software_degradation))
        
        # Investment shock impact
        if hasattr(model, 'frac_gwp_compute') and len(model.frac_gwp_compute) > 0:
            compute_investment_peak = np.max(model.frac_gwp_compute)
            compute_investment_trough = np.min(model.frac_gwp_compute)
            investment_volatility = compute_investment_peak - compute_investment_trough
            metrics.append(Metric('investment_volatility', investment_volatility))
        
        # Training run characteristics
        if hasattr(model, 'biggest_training_run') and len(model.biggest_training_run) > 0:
            peak_training_run = np.max(model.biggest_training_run)
            final_training_run = model.biggest_training_run[-1]
            training_run_decline = 1 - (final_training_run / peak_training_run)
            metrics.append(Metric('training_run_decline', training_run_decline))
        
        # Economic resilience
        if hasattr(model, 'gwp') and len(model.gwp) > 0:
            gwp_growth_rates = np.diff(np.log(model.gwp)) / model.t_step
            if len(gwp_growth_rates) > 0:
                growth_volatility = np.std(gwp_growth_rates)
                metrics.append(Metric('gwp_growth_volatility', growth_volatility))
        
        # Recovery metrics
        if hasattr(model, 'timesteps') and hasattr(model, 'gwp'):
            recovery_year = self.find_recovery_year(model)
            if recovery_year is not None:
                metrics.append(Metric('recovery_year', recovery_year))
        
        return metrics
    
    def find_recovery_year(self, model):
        """Find the year when the economy starts recovering (if any)."""
        
        if not (hasattr(model, 'gwp') and len(model.gwp) > 10):
            return None
        
        # Look for sustained growth after a period of decline
        growth_rates = np.diff(np.log(model.gwp)) / model.t_step
        
        # Find periods of decline (negative growth)
        decline_periods = growth_rates < -0.01  # 1% decline threshold
        
        if not np.any(decline_periods):
            return None  # No significant decline
        
        # Find the last period of decline
        last_decline_idx = np.where(decline_periods)[0][-1]
        
        # Look for sustained recovery (3+ periods of positive growth)
        for i in range(last_decline_idx + 1, len(growth_rates) - 2):
            if np.all(growth_rates[i:i+3] > 0.01):  # 3 periods of 1%+ growth
                return model.timesteps[i + 1]  # Convert index to year
        
        return None  # No sustained recovery found


def create_fake_plateau_parameter_table():
    """Create a fake parameter table for plateau scenarios to maintain consistency."""
    
    import pandas as pd
    
    # Create a minimal parameter table structure
    plateau_params = {
        'Parameter': ['data_wall_severity', 'recession_depth', 'final_run_scale'],
        'Conservative': [0.3, 0.05, 2.0],
        'Best guess': [0.5, 0.1, 3.0], 
        'Aggressive': [0.7, 0.15, 5.0],
        'Compare?': ['Y', 'Y', 'Y']
    }
    
    df = pd.DataFrame(plateau_params)
    return df.set_index('Parameter')


def run_plateau_comparison():
    """Run a comparison of both Plateau scenarios."""
    
    log.info('=== PLATEAU SCENARIO COMPARISON ===')
    
    runner = PlateauScenarioRunner()
    
    # Just run the plateau scenarios
    plateau_group = runner.simulate_plateau_scenarios()
    
    log.info(f"\nPlateau scenario group contains {len(plateau_group)} scenarios:")
    
    for scenario in plateau_group:
        log.info(f"\n{scenario.name}:")
        log.indent()
        
        # Print standard metrics
        for metric in scenario.metrics:
            if metric.name in ['full_automation_gns', 'agi_year', 'gwp_growth']:
                log.info(f"  {metric.name}: {metric.value:.2f}")
        
        # Print plateau-specific metrics
        plateau_metric_names = ['software_degradation', 'investment_volatility', 
                              'training_run_decline', 'recovery_year']
        for metric in scenario.metrics:
            if metric.name in plateau_metric_names:
                if metric.name == 'recovery_year':
                    log.info(f"  {metric.name}: {metric.value}")
                else:
                    log.info(f"  {metric.name}: {metric.value:.3f}")
        
        log.deindent()
    
    return plateau_group


def compare_plateau_to_baseline():
    """Compare Plateau scenarios to baseline scenarios."""
    
    log.info('=== PLATEAU VS BASELINE COMPARISON ===')
    
    # Run full scenario suite
    runner = PlateauScenarioRunner()
    groups = runner.simulate_all_scenarios()
    
    # Find baseline and plateau groups
    baseline_group = None
    plateau_group = None
    
    for group in groups:
        if group.name == 'normal':
            baseline_group = group
        elif group.name == 'Plateau':
            plateau_group = group
    
    if baseline_group is None or plateau_group is None:
        log.error("Could not find baseline or plateau scenarios")
        return
    
    # Compare key metrics
    baseline_best_guess = baseline_group[1]  # Index 1 is usually "Best guess"
    
    log.info("\nComparison vs Baseline Best Guess:")
    
    for plateau_scenario in plateau_group:
        log.info(f"\n{plateau_scenario.name}:")
        log.indent()
        
        for metric_name in ['full_automation_gns', 'agi_year', 'gwp_growth']:
            baseline_metric = next((m for m in baseline_best_guess.metrics if m.name == metric_name), None)
            plateau_metric = next((m for m in plateau_scenario.metrics if m.name == metric_name), None)
            
            if baseline_metric and plateau_metric:
                if not np.isnan(baseline_metric.value) and not np.isnan(plateau_metric.value):
                    difference = plateau_metric.value - baseline_metric.value
                    log.info(f"  {metric_name}: {plateau_metric.value:.2f} (Δ{difference:+.2f})")
                else:
                    log.info(f"  {metric_name}: {plateau_metric.value} (baseline: {baseline_metric.value})")
        
        log.deindent()


if __name__ == "__main__":
    # Run the plateau comparison
    run_plateau_comparison()
    
    # Run comparison with baseline
    # compare_plateau_to_baseline()  # Uncomment to run full comparison 