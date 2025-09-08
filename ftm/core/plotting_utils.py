import os
import numpy as np
import pandas as pd  # type: ignore


def save_overlay_csv_data(models, save_dir, t_cap=None):
  """Save CSV files with overlay data for multiple scenarios.

  Creates CSV files with data from all models (all timesteps from beginning to t_cap):
  - gwp_overlay_data.csv: Year and GWP values for each scenario
  - largest_training_run_overlay_data.csv: Year and largest training run values for each scenario
  - automation_levels_overlay_data.csv: Year and automation percentages for each scenario
  - unemployment_overlay_data.csv: Year and unemployment rates for each scenario (if any have unemployment enabled)
  - opex_overlay_data.csv: Year and OPEX series for each scenario
  """

  all_data = {}
  has_unemployment_models = False

  t_cap_overlays = None
  for name, model, color in models:
    if hasattr(model, 't_cap_overlays') and model.t_cap_overlays is not None:
      t_cap_overlays = model.t_cap_overlays
      break

  effective_t_cap = t_cap_overlays if t_cap_overlays is not None else t_cap

  for name, model, color in models:
    if effective_t_cap is not None:
      idx_cap = min(model.time_to_index(effective_t_cap), model.t_idx)
      years = model.timesteps[:idx_cap]
      gwp_data = model.gwp[:idx_cap]
      training_run_data = model.biggest_training_run[:idx_cap]
      goods_automation = model.frac_tasks_automated_goods[:idx_cap] * 100
      rnd_automation = model.frac_tasks_automated_rnd[:idx_cap] * 100
      opex_training = model.largest_training_electricity_cost_real[:idx_cap]
      opex_runtime = model.runtime_electricity_cost_real[:idx_cap]
      if model.unemployment_enabled:
        unemployment_rate = model.U[:idx_cap] / (model.labour[:idx_cap] + model.U[:idx_cap]) * 100
        has_unemployment_models = True
    else:
      years = model.timesteps
      gwp_data = model.gwp
      training_run_data = model.biggest_training_run
      goods_automation = model.frac_tasks_automated_goods * 100
      rnd_automation = model.frac_tasks_automated_rnd * 100
      opex_training = model.largest_training_electricity_cost_real
      opex_runtime = model.runtime_electricity_cost_real
      if model.unemployment_enabled:
        unemployment_rate = model.U / (model.labour + model.U) * 100
        has_unemployment_models = True

    years_shifted = years + 3

    goods_automation_rounded = np.round(goods_automation).astype(int)
    rnd_automation_rounded = np.round(rnd_automation).astype(int)
    if model.unemployment_enabled:
      unemployment_rate_rounded = np.round(unemployment_rate, 1)

    training_formatted = [f"{val:.2e}" for val in training_run_data]

    scenario_name = name.replace(' ', '_').replace('-', '_').lower()
    scenario_data = {
      'years': years_shifted,
      'gwp': gwp_data,
      'training_run': training_formatted,
      'goods_automation': goods_automation_rounded,
      'rnd_automation': rnd_automation_rounded,
      'opex_training': opex_training,
      'opex_runtime': opex_runtime,
    }
    if model.unemployment_enabled:
      scenario_data['unemployment_rate'] = unemployment_rate_rounded

    all_data[scenario_name] = scenario_data

  max_length = max(len(data['years']) for data in all_data.values())

  gwp_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    gwp_overlay_data[f'GWP_{scenario_name}'] = data['gwp']

  training_run_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    training_run_overlay_data[f'Largest_Training_Run_{scenario_name}'] = data['training_run']

  automation_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    automation_overlay_data[f'Goods_Automation_{scenario_name}'] = data['goods_automation']
    automation_overlay_data[f'RND_Automation_{scenario_name}'] = data['rnd_automation']

  opex_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
  for scenario_name, data in all_data.items():
    opex_overlay_data[f'OPEX_Training_{scenario_name}'] = data['opex_training']
    opex_overlay_data[f'OPEX_Runtime_{scenario_name}'] = data['opex_runtime']

  gwp_overlay_df = pd.DataFrame(gwp_overlay_data)
  training_run_overlay_df = pd.DataFrame(training_run_overlay_data)
  automation_overlay_df = pd.DataFrame(automation_overlay_data)
  opex_overlay_df = pd.DataFrame(opex_overlay_data)

  os.makedirs(save_dir, exist_ok=True)
  gwp_overlay_df.to_csv(os.path.join(save_dir, 'gwp_overlay_data.csv'), index=False)
  training_run_overlay_df.to_csv(os.path.join(save_dir, 'largest_training_run_overlay_data.csv'), index=False)
  automation_overlay_df.to_csv(os.path.join(save_dir, 'automation_levels_overlay_data.csv'), index=False)
  opex_overlay_df.to_csv(os.path.join(save_dir, 'opex_overlay_data.csv'), index=False)

  if has_unemployment_models:
    unemployment_overlay_data = {'Year': all_data[list(all_data.keys())[0]]['years']}
    for scenario_name, data in all_data.items():
      if 'unemployment_rate' in data:
        unemployment_overlay_data[f'Unemployment_Rate_{scenario_name}'] = data['unemployment_rate']
      else:
        unemployment_overlay_data[f'Unemployment_Rate_{scenario_name}'] = [0.0] * len(data['years'])

    unemployment_overlay_df = pd.DataFrame(unemployment_overlay_data)
    unemployment_overlay_df.to_csv(os.path.join(save_dir, 'unemployment_overlay_data.csv'), index=False)

  # Write a combined overlay CSV containing all series in one file
  combined_overlay_df = gwp_overlay_df.merge(training_run_overlay_df, on='Year') \
    .merge(automation_overlay_df, on='Year') \
    .merge(opex_overlay_df, on='Year')
  if has_unemployment_models:
    combined_overlay_df = combined_overlay_df.merge(unemployment_overlay_df, on='Year')
  combined_overlay_df.to_csv(os.path.join(save_dir, 'combined_overlay_data.csv'), index=False)

  print(f"Overlay CSV files saved to: {save_dir}") 