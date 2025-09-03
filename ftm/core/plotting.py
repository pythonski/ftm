import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as _mticker


def _ensure_unique_legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0):
  ax = plt.gca()
  handles, labels = ax.get_legend_handles_labels()
  if not labels:
    return
  unique = {}
  for h, l in zip(handles, labels):
    if not l or l.startswith('_'):
      continue
    if l not in unique:
      unique[l] = h
  if not unique:
    return
  ax.legend(unique.values(), unique.keys(), bbox_to_anchor=bbox_to_anchor, loc=loc, borderaxespad=borderaxespad)


def plot_vlines(model, line_color='black'):
  has_labeled = False
  rampup_start = model.timeline_metrics.get('rampup_start')
  if rampup_start is not None and not np.isnan(rampup_start):
    plt.axvline(rampup_start, linestyle='dotted', color='red', label='Wake up')
    has_labeled = True

  # Use the consistent automation_gns_20% metric for the 20% automation line
  try:
    auto20 = model.timeline_metrics.get('automation_gns_20%')
  except Exception:
    auto20 = None
  if auto20 is not None and not np.isnan(auto20):
    plt.axvline(auto20, linestyle='-.', color=line_color, label='20% automation')
    has_labeled = True

  if not np.isnan(model.timeline_metrics['automation_gns_100%']):
    plt.axvline(model.timeline_metrics['automation_gns_100%'], linestyle='dashed', color=line_color, label='100% automation')
    has_labeled = True

  if getattr(model, 'cooldown_start', None) is not None:
    plt.axvline(model.cooldown_start, linestyle='solid', color=line_color, label='Cool-down')
    has_labeled = True

  if hasattr(model, 'shocks') and model.shocks:
    for shock in model.shocks:
      name = str(shock.get('name', '')).strip()
      year = shock.get('year')
      enabled = shock.get('enabled', False)
      if enabled and year is not None:
        plt.axvline(year, linestyle=':', color='purple', alpha=0.7, label=f'Shock: {name}')
        has_labeled = True

  return has_labeled


def plot_model_metric(model, metric, plot_growth=False, new_figure=True, line_color='black', crop_after_full_automation=True, year_shift=0, t_cap=None):
  x = model.timesteps

  # Enforce x-axis cap at t_cap + 3
  cap_year = getattr(model, 't_cap', None)
  if cap_year is not None:
    cap_year = cap_year + 3
    idx_cap_year = min(model.time_to_index(cap_year), model.t_idx)
    x = x[:idx_cap_year]
  
  if crop_after_full_automation:
    full_automation_year = model.timeline_metrics['automation_gns_100%']
    idx_end = min(model.time_to_index(full_automation_year+5), model.t_idx) \
              if not np.isnan(full_automation_year) and crop_after_full_automation else model.t_idx
    # Also respect cap_year
    if cap_year is not None:
      idx_end = min(idx_end, idx_cap_year)
    x = x[:idx_end]
    y = getattr(model, metric)[:idx_end]
  else:
    y = getattr(model, metric)
    if cap_year is not None:
      y = y[:idx_cap_year]

  if t_cap is not None:
    idx_cap = min(model.time_to_index(t_cap), model.t_idx)
    if cap_year is not None:
      idx_cap = min(idx_cap, idx_cap_year)
    x = x[:idx_cap]
    y = y[:idx_cap]

  if plot_growth:
    delta = int(1 / model.t_step)
    x = x[delta:]
    y = np.log(y[delta:] / y[:-delta])

  if new_figure:
    plt.figure(figsize=(14, 8), dpi=80)
  plt.yscale('log')
  plt.plot(x, y, color=line_color)
  plt.title(f"{metric} growth over time" if plot_growth else f"{metric} over time")

  has_v = plot_vlines(model, line_color=line_color)
  if has_v:
    _ensure_unique_legend()

  if year_shift != 0:
    ax = plt.gca()
    ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + year_shift)}"))
    ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))


def plot_compute_decomposition(model, new_figure=True, crop_after_full_automation=True, crop_at_year=None, t_cap=None):
  if new_figure:
    plt.figure(figsize=(14, 8), dpi=80)

  full_automation_year = model.timeline_metrics['automation_gns_100%']

  start_idx = 0
  reference_idx = model.time_to_index(model.rampup_start) if model.rampup_start is not None else 0
  if crop_at_year is not None:
    end_idx = model.time_to_index(crop_at_year)
  elif t_cap is not None:
    end_idx = min(model.time_to_index(t_cap), model.t_idx)
  else:
    end_idx = min(model.time_to_index(full_automation_year+5), model.t_idx) if not np.isnan(full_automation_year) and crop_after_full_automation else model.t_idx

  # Enforce x-axis cap at t_cap + 3
  cap_year = getattr(model, 't_cap', None)
  if cap_year is not None:
    cap_year = cap_year + 3
    end_idx = min(end_idx, model.time_to_index(cap_year))

  plt.plot(model.timesteps[start_idx:end_idx], model.compute_investment[start_idx:end_idx]/model.compute_investment[reference_idx], label='$ on FLOP globally', color='blue')
  plt.plot(model.timesteps[start_idx:end_idx], model.hardware_performance[start_idx:end_idx]/model.hardware_performance[reference_idx], label='Hardware (FLOP/$)', color='orange')
  plt.plot(model.timesteps[start_idx:end_idx], model.software[start_idx:end_idx]/model.software[reference_idx], label='Software (2020-FLOP per FLOP)', color='green')
  plt.plot(model.timesteps[start_idx:end_idx], model.frac_compute_training[start_idx:end_idx]/model.frac_compute_training[reference_idx], label='Fraction global FLOP on training', color='red')

  plt.yscale('log')
  has_v = plot_vlines(model)

  high = max(
    model.frac_compute_training[end_idx-1]/model.frac_compute_training[reference_idx],
    model.software[end_idx-1]/model.software[reference_idx],
    model.hardware_performance[end_idx-1]/model.hardware_performance[reference_idx],
    model.compute_investment[end_idx-1]/model.compute_investment[reference_idx]
  )
  low = min(
    model.frac_compute_training[start_idx]/model.frac_compute_training[reference_idx],
    model.software[start_idx]/model.software[reference_idx],
    model.hardware_performance[start_idx]/model.hardware_performance[reference_idx],
    model.compute_investment[start_idx]/model.compute_investment[reference_idx]
  )
  for oom in range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high)))):
    plt.axhline(10**oom, linestyle='dotted', color='black')

  if has_v:
    _ensure_unique_legend()
  if new_figure:
    plt.title("Compute increase decomposition")
    plt.tight_layout()

  return {
    'start_idx': start_idx,
    'reference_idx': reference_idx,
    'end_idx': end_idx,
  }


def plot_compute_decomposition_bioanchors_style(model, new_figure=True):
  if new_figure:
    plt.figure(figsize=(14, 8), dpi=80)

  reference_idx = 0
  training_investment = model.compute_investment * model.frac_compute_training

  # Enforce x-axis cap at t_cap + 3
  cap_year = getattr(model, 't_cap', None)
  if cap_year is not None:
    cap_year = cap_year + 3
    idx_cap = min(model.time_to_index(cap_year), model.t_idx)
  else:
    idx_cap = model.t_idx

  plt.plot(model.timesteps[:idx_cap], training_investment[:idx_cap]/training_investment[reference_idx], label='Training compute investment', color='purple')
  plt.plot(model.timesteps[:idx_cap], model.hardware_performance[:idx_cap]/model.hardware_performance[reference_idx], label='Hardware performance', color='orange')
  plt.plot(model.timesteps[:idx_cap], model.software[:idx_cap]/model.software[reference_idx], label='Software', color='green')

  plt.yscale('log')
  if hasattr(model, 'utils'):
    model.utils.draw_oom_lines()
  has_v = plot_vlines(model)
  if has_v:
    _ensure_unique_legend()
  if new_figure:
    plt.title("Compute increase decomposition")
    plt.tight_layout()


def get_summary_table(model):
  summary_table = []

  prerampup = np.mean([model.t_start, model.rampup_start]) if model.rampup_start is not None else None
  raw_metrics = ['biggest_training_run', 'frac_tasks_automated_goods', 'frac_tasks_automated_rnd']
  doubling_time_metrics = ['hardware_performance', 'software', 'compute_investment', 'frac_compute_training', 'gwp', 'capital', 'labour', 'tfp_rnd', "rnd_input_software", "cumulative_rnd_input_software"]

  for period, t in {'prerampup': prerampup,
                    'rampup start': model.rampup_start,
                    'mid rampup': model.rampup_mid,
                    'full economic automation': model.timeline_metrics['automation_gns_100%']}.items():

    if t is None or np.isnan(t):
      summary_row = {
        'period' : period,
        'year' : np.nan,
      }

      for raw_metric in raw_metrics:
        summary_row[f"{raw_metric}"] = np.nan

      for doubling_time_metric in doubling_time_metrics:
        summary_row[f"{doubling_time_metric} growth rate"] = np.nan
        summary_row[f"{doubling_time_metric} doubling time"] = np.nan

      summary_table.append(summary_row)
      continue

    idx = model.time_to_index(t)
    t = model.index_to_time(idx)
    t_end = t + 1
    idx_end = model.time_to_index(t_end)

    # Enforce cap in summary slicing as well
    cap_year = getattr(model, 't_cap', None)
    if cap_year is not None:
      cap_year = cap_year + 3
      idx_end = min(idx_end, model.time_to_index(cap_year))

    if idx_end >= len(model.timesteps):
      diff = idx_end - (len(model.timesteps) - 1)
      idx -= diff
      idx_end -= diff

    summary_row = {
      'period' : period,
      'year' : t,
    }

    dt = lambda s : 1 / np.log2(s[idx_end]/s[idx]) if np.log2(s[idx_end]/s[idx]) != 0 else np.nan
    gr = lambda s : np.log(s[idx_end] / s[idx])

    for raw_metric in raw_metrics:
      summary_row[f"{raw_metric}"] = getattr(model, raw_metric)[idx]

    for doubling_time_metric in doubling_time_metrics:
      summary_row[f"{doubling_time_metric} growth rate"] = gr(getattr(model, doubling_time_metric))
      summary_row[f"{doubling_time_metric} doubling time"] = dt(getattr(model, doubling_time_metric))

    summary_table.append(summary_row)

  summary_table = pd.DataFrame(summary_table)
  return summary_table


def display_summary_table(model):
  print(get_summary_table(model))


def get_takeoff_metrics(model):
  metrics_df = pd.DataFrame(model.takeoff_metrics, index=[0])
  metrics_df["doubling times"] = repr(model.doubling_times[:4])
  return metrics_df


def display_takeoff_metrics(model):
  print(get_takeoff_metrics(model))


def plot_fractional_inputs(model):
  fracs = {
    'capital_fracs': {
      'frac_capital_hardware_rnd': model.frac_capital_hardware_rnd,
    },
    'compute_fracs': {
      'frac_compute_hardware_rnd': model.frac_compute_hardware_rnd,
      'frac_compute_software_rnd': model.frac_compute_software_rnd,
      'frac_compute_training': model.frac_compute_training,
    },
    'gwp_fracs': {
      'frac_gwp_compute': model.frac_gwp_compute,
    },
    'labour_fracs': {
      'frac_labour_hardware_rnd': model.frac_labour_hardware_rnd,
      'frac_labour_software_rnd': model.frac_labour_software_rnd,
    },
  }

  # Cap at t_cap + 3
  cap_year = getattr(model, 't_cap', None)
  if cap_year is not None:
    cap_year = cap_year + 3
    agi_idx = min(model.time_to_index(model.timeline_metrics['automation_gns_100%'] + 5), model.time_to_index(cap_year), model.t_idx)
  else:
    agi_idx = model.time_to_index(model.timeline_metrics['automation_gns_100%'] + 5)

  colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
  color_index = 0

  x_vals = model.timesteps.data[:agi_idx]

  for type_index, frac_list in enumerate(fracs.values()):
    plt.subplot(len(fracs.values()), 1, type_index + 1)

    max_frac_val = 0.0
    for name, frac in frac_list.items():
      y_vals = frac.data[:agi_idx]
      plt.plot(x_vals, y_vals, label=name, color=colors[color_index])
      color_index += 1
      if len(y_vals):
        max_frac_val = max(max_frac_val, np.max(y_vals))

    y_max = max_frac_val * 1.05 if max_frac_val > 0 else 1.0
    y_max = min(1.0, y_max)
    plt.ylim(0, y_max)

    ax = plt.gca()
    ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
    has_v = plot_vlines(model)
    if has_v:
      _ensure_unique_legend(bbox_to_anchor=None, loc='best')

  plt.suptitle('Fractional inputs')


def plot_fraction_paths_overlay(model, save_path=None, t_cap=None):
  series = {
    'K→Hardware R&D'   : model.frac_capital_hardware_rnd,
    'L→Hardware R&D'   : model.frac_labour_hardware_rnd,
    'L→Software R&D'   : model.frac_labour_software_rnd,
    'C→Hardware R&D'   : model.frac_compute_hardware_rnd,
    'C→Software R&D'   : model.frac_compute_software_rnd,
    'C→Training'       : model.frac_compute_training,
  }

  # Always cap at t_cap + 3 when available
  cap_year = getattr(model, 't_cap', None)
  if cap_year is not None:
    cap_year = cap_year + 3
    idx_cap = min(model.time_to_index(cap_year), model.t_idx)
    x = model.timesteps[:idx_cap]
    series = {label: arr[:idx_cap] for label, arr in series.items()}
  else:
    x = model.timesteps

  plt.figure(figsize=(14,8), dpi=80)
  for label, arr in series.items():
    plt.plot(x, arr, label=label)

  plt.ylim(0, 1)
  plt.ylabel('Fraction of resource')
  plt.title('Allocation fractions (replicator dynamics)')

  ax = plt.gca()
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))

  has_v = plot_vlines(model)
  if has_v:
    _ensure_unique_legend()
  plt.tight_layout()

  if save_path is not None:
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    import os
    folder_path = os.path.dirname(save_path)
    colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown']
    for i, (label, arr) in enumerate(series.items()):
      plt.figure(figsize=(14,8), dpi=80)
      plt.plot(x, arr, color=colors[i % len(colors)], linewidth=2)
      max_val = np.max(arr)
      plt.ylim(0, max_val * 1.05)
      plt.ylabel('Fraction of resource')
      plt.title(f'{label} over time')
      ax = plt.gca()
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
      has_v = plot_vlines(model)
      if has_v:
        _ensure_unique_legend()
      plt.tight_layout()
      filename = label.replace('→', '_to_').replace(' ', '_').lower()
      individual_save_path = os.path.join(folder_path, f'{filename}.png')
      plt.savefig(individual_save_path, dpi=300, bbox_inches='tight')
      plt.close()


def plot_unemployment_rate(model, save_path=None, t_cap=None):
  if not model.unemployment_enabled:
    print("Unemployment is disabled, skipping plot.")
    return

  plt.figure(figsize=(14, 8), dpi=80)

  # Respect the passed t_cap argument; fallback to model.t_cap
  cap = t_cap if t_cap is not None else getattr(model, 't_cap', None)
  if cap is not None:
    idx_cap = min(model.time_to_index(cap), model.t_idx)
    x = model.timesteps[:idx_cap]
    u_rate = model.U[:idx_cap] / (model.labour[:idx_cap] + model.U[:idx_cap]) * 100
  else:
    x = model.timesteps
    u_rate = model.U / (model.labour + model.U) * 100

  plt.plot(x, u_rate, label='Unemployment Rate (%)')
  plt.ylim(0, 100)
  plt.ylabel('Unemployment Rate (%)')
  plt.title('Unemployment Rate over time')

  ax = plt.gca()
  # Match the year label shift used elsewhere (+3 years)
  ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))

  # Enforce x-axis cap so vlines beyond the cap do not extend the range
  if cap is not None and len(x) > 0:
    ax.set_xlim(left=x[0], right=x[-1])

  has_v = plot_vlines(model)
  if has_v:
    _ensure_unique_legend()
  plt.tight_layout()

  if save_path is not None:
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() 