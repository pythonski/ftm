import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as _mticker
import matplotlib.cm as cm

from .utils import load_parameters_from_json
from .model import SimulateTakeOff


def _effective_cap_year(model, explicit_cap=None):
  """Resolve a cap year to use for slicing plots.
  Priority: explicit_cap (CLI) > model.t_cap_overlays > model.t_cap > None.
  """
  if explicit_cap is not None:
    return explicit_cap
  if hasattr(model, 't_cap_overlays') and model.t_cap_overlays is not None:
    return model.t_cap_overlays
  if hasattr(model, 't_cap') and model.t_cap is not None:
    return model.t_cap
  return None


def _slice_for_plot(model, t_cap=None, use_full_auto_cut=True):
  """Return (x, idx_end) where x are timesteps possibly capped and x-shifted by +3.
  If use_full_auto_cut, end 1 year after 100% automation of goods when reached.
  """
  cap_year = _effective_cap_year(model, t_cap)
  if cap_year is not None:
    idx_cap = min(model.time_to_index(cap_year), model.t_idx)
  else:
    idx_cap = model.t_idx

  if use_full_auto_cut:
    full_auto_year = model.timeline_metrics.get('automation_gns_100%', np.nan) if hasattr(model, 'timeline_metrics') else np.nan
    idx_end = model.t_idx if np.isnan(full_auto_year) else min(model.time_to_index(full_auto_year + 1), model.t_idx)
  else:
    idx_end = model.t_idx

  idx_end = min(idx_end, idx_cap)
  x = model.timesteps[:idx_end] + 3  # +3 year display shift used elsewhere in plots
  return x, idx_end


def _first_year_at_or_above(model, series: np.ndarray, threshold: float) -> float:
  """Return first calendar year when series >= threshold, else np.nan."""
  idxs = np.where(series >= threshold)[0]
  if len(idxs) == 0:
    return float('nan')
  return float(model.index_to_time(int(idxs[0])))


def _build_common_length(runs, t_cap=None) -> int:
  """Return minimal common length across runs for rectangular plots under a cap."""
  min_len = None
  for _label, m, _c in runs:
    cap_year = _effective_cap_year(m, t_cap)
    idx_cap = min(m.time_to_index(cap_year), m.t_idx) if cap_year is not None else m.t_idx
    if min_len is None:
      min_len = idx_cap
    else:
      min_len = min(min_len, idx_cap)
  return int(min_len or 0)


def run_bottlenecks_sweep(json_path: str, gamma_values: list[float], t_cap: int | None):
  title, base_params, _color = load_parameters_from_json(json_path)

  # Results container: list of tuples (label, model, rgba_color)
  runs = []

  # 1) No bottlenecks: disable data add-on entirely
  params_nb = dict(base_params)
  params_nb['data_addon_enabled'] = False
  label_nb = 'no bottlenecks'
  m_nb = SimulateTakeOff(**params_nb, title=(title or 'scenario') + ' – no_bottlenecks')
  m_nb.run_simulation()
  runs.append((label_nb, m_nb, (0.10, 0.60, 0.20, 1.0)))  # green

  # 2) With bottlenecks: sweep over gamma_data using shades of red
  num_g = max(1, len(gamma_values))
  reds = cm.get_cmap('Reds')

  for i, gamma in enumerate(gamma_values):
    params_g = dict(base_params)
    params_g['data_addon_enabled'] = True
    params_g['gamma_data'] = float(gamma)
    label_g = f'gamma={gamma:g}'
    m_g = SimulateTakeOff(**params_g, title=(title or 'scenario') + f' – gamma_{gamma:g}')
    m_g.run_simulation()
    # pick a reasonably saturated red; avoid very light tones
    pos = 0.7 if num_g == 1 else float(0.45 + 0.5 * (i / (num_g - 1)))
    color = reds(pos)
    runs.append((label_g, m_g, color))

  # Color map for lookups by label
  color_map = {label: color for (label, _m, color) in runs}

  # Output directory: ftm/data_visualization
  base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
  viz_dir = os.path.join(base_dir, 'data_visualization')
  os.makedirs(viz_dir, exist_ok=True)

  # ------------------------------------------------------------
  # Overlay plot: automation levels (goods)
  # ------------------------------------------------------------
  plt.figure(figsize=(14, 8), dpi=80)

  for label, model, color in runs:
    x, idx_end = _slice_for_plot(model, t_cap=t_cap, use_full_auto_cut=True)
    y_goods = model.frac_tasks_automated_goods[:idx_end] * 100.0
    plt.plot(x, y_goods, label=label, color=color, linewidth=2)

  plt.ylabel('Percentage of tasks automated (goods)')
  plt.ylim(0, 100)
  plt.title('Automation percentage over time (goods) – data bottlenecks sweep')

  ax = plt.gca()
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
  ax.yaxis.set_major_locator(_mticker.MultipleLocator(5))
  plt.legend(loc='best')
  plt.tight_layout()

  out_path = os.path.join(viz_dir, 'automation_bottlenecks_overlay.png')
  plt.savefig(out_path, dpi=300, bbox_inches='tight')
  plt.close('all')

  print(f"Saved overlay to: {out_path}")

  # ------------------------------------------------------------
  # (Heatmap removed per request; using color-coded overlays instead)
  # ------------------------------------------------------------

  # ------------------------------------------------------------
  # Lollipop: years from 20% to 100% automation (goods)
  # ------------------------------------------------------------
  durations_finite = []   # (label, years)
  censored = []           # labels
  for label, m, _c in runs:
    try:
      full100 = m.timeline_metrics.get('automation_gns_100%') if hasattr(m, 'timeline_metrics') else np.nan
      auto20  = m.timeline_metrics.get('automation_gns_20%') if hasattr(m, 'timeline_metrics') else np.nan
    except Exception:
      full100, auto20 = np.nan, np.nan
    if (full100 is None) or (isinstance(full100, float) and np.isnan(full100)) or (auto20 is None) or (isinstance(auto20, float) and np.isnan(auto20)):
      censored.append(label)
    else:
      durations_finite.append((label, float(full100 - auto20)))

  if durations_finite or censored:
    durations_finite.sort(key=lambda x: x[1])
    names_finite = [n for n, _ in durations_finite]
    vals_finite = [v for _, v in durations_finite]
    names_all = names_finite + censored

    x_max = max(vals_finite) if vals_finite else 10.0
    tail_start = 0.9 * x_max

    plt.figure(figsize=(12, 0.6 * max(6, len(names_all))), dpi=80)
    # Stems for finite durations
    for n, v in durations_finite:
      plt.plot([0, v], [n, n], color=color_map.get(n, 'tab:blue'), linewidth=4)
    if durations_finite:
      plt.scatter(vals_finite, names_finite, s=80, color=[color_map.get(n, 'tab:blue') for n in names_finite], edgecolor='white', linewidth=1.0, zorder=3)
    # Censored with dotted tails
    for n in censored:
      c = color_map.get(n, 'tab:gray')
      plt.plot([0, tail_start], [n, n], color=c, linewidth=4)
      plt.plot([tail_start, x_max], [n, n], color=c, linewidth=4, linestyle=':')

    plt.xlabel('Years from 20% to 100% automation (goods)')
    plt.title('Automation sprint duration – lollipop')
    plt.tight_layout()
    out_lollipop = os.path.join(viz_dir, 'automation_20_to_100_lollipop.png')
    plt.savefig(out_lollipop, dpi=300, bbox_inches='tight')
    plt.close('all')
    print(f"Saved lollipop to: {out_lollipop}")

  # ------------------------------------------------------------
  # Milestone dot plot: 20%, 50%, 100% crossing years (goods)
  # ------------------------------------------------------------
  thresholds = [(0.2, '20'), (0.5, '50'), (1.0, '100')]
  plt.figure(figsize=(16, 0.8 * max(6, len(runs))), dpi=80)
  y_ticks = []
  y_pos = []
  for i, (label, m, _c) in enumerate(runs):
    series = m.frac_tasks_automated_goods
    # Compute crossing years for selected thresholds
    years = [ _first_year_at_or_above(m, series, th) for th, _txt in thresholds ]
    # Big colored circles with inside text
    for (th, txt), yr in zip(thresholds, years):
      if np.isfinite(yr):
        x_pt = yr + 3
        plt.scatter(x_pt, i, s=900, color=color_map.get(label, 'k'), edgecolor='white', linewidth=1.5, zorder=3)
        plt.text(x_pt, i, txt, ha='center', va='center', color='white', fontsize=12, fontweight='bold', zorder=4)
    # Y tick label: show only gamma value (no prefix) or 'no bottlenecks'
    if label.lower().strip() == 'no bottlenecks':
      disp = 'no bottlenecks'
    elif label.startswith('gamma='):
      disp = label.split('=', 1)[1]
    else:
      disp = label
    y_ticks.append(disp)
    y_pos.append(i)

  plt.yticks(y_pos, y_ticks)
  plt.ylabel('gamma')
  ax = plt.gca()
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
  plt.title('Automation milestones by scenario (goods)')
  plt.tight_layout()
  out_dots = os.path.join(viz_dir, 'automation_milestones_dotplot.png')
  plt.savefig(out_dots, dpi=300, bbox_inches='tight')
  plt.close('all')
  print(f"Saved milestones dot plot to: {out_dots}")

  # ------------------------------------------------------------
  # Grouped bars: time-to-thresholds from t_start (goods)
  # ------------------------------------------------------------
  # Compute durations
  thresh_bars = [0.2, 0.5, 1.0]
  durations = []  # list of lists aligned to thresholds
  labels = []
  for label, m, _c in runs:
    series = m.frac_tasks_automated_goods
    t0 = m.t_start
    per_label = []
    for th in thresh_bars:
      yr = _first_year_at_or_above(m, series, th)
      per_label.append(yr - t0 if np.isfinite(yr) else np.nan)
    durations.append(per_label)
    labels.append(label)

  durations = np.array(durations, dtype=float)  # shape (S, len(thresh_bars))
  x = np.arange(len(labels))
  width = 0.22
  plt.figure(figsize=(16, 8), dpi=80)
  for j in range(len(thresh_bars)):
    vals = durations[:, j]
    plt.bar(x + (j - (len(thresh_bars)-1)/2) * width, vals, width=width, label=f"{int(100*thresh_bars[j])}%")
  plt.xticks(x, labels, rotation=15, ha='right')
  plt.ylabel('Years from start')
  plt.title('Time-to-thresholds (goods)')
  plt.legend(title='Automation level')
  plt.tight_layout()
  out_bars = os.path.join(viz_dir, 'automation_time_to_thresholds_bars.png')
  plt.savefig(out_bars, dpi=300, bbox_inches='tight')
  plt.close('all')
  print(f"Saved grouped bars to: {out_bars}")

  # ------------------------------------------------------------
  # Snapshot at cap year: box, violin, and bars of automation% (goods)
  # ------------------------------------------------------------
  eval_year = t_cap if t_cap is not None else 2035
  values = []
  labels = []
  for label, m, _c in runs:
    idx = min(m.time_to_index(eval_year), max(0, m.t_idx - 1))
    val = float(m.frac_tasks_automated_goods[idx] * 100.0) if m.t_idx > 0 else float('nan')
    values.append(val)
    labels.append(label)

  # Box plot
  plt.figure(figsize=(10, 6), dpi=80)
  plt.boxplot([v for v in values if np.isfinite(v)], vert=True, labels=['scenarios'])
  plt.ylabel(f'Automation % at {eval_year}')
  plt.title('Automation snapshot (goods) – box plot')
  plt.tight_layout()
  out_box = os.path.join(viz_dir, 'automation_at_cap_box.png')
  plt.savefig(out_box, dpi=300, bbox_inches='tight')
  plt.close('all')
  print(f"Saved box plot to: {out_box}")

  # Violin plot
  plt.figure(figsize=(10, 6), dpi=80)
  plt.violinplot([v for v in values if np.isfinite(v)], vert=True, showmedians=True)
  plt.ylabel(f'Automation % at {eval_year}')
  plt.title('Automation snapshot (goods) – violin plot')
  plt.tight_layout()
  out_violin = os.path.join(viz_dir, 'automation_at_cap_violin.png')
  plt.savefig(out_violin, dpi=300, bbox_inches='tight')
  plt.close('all')
  print(f"Saved violin plot to: {out_violin}")

  # Bars by scenario
  plt.figure(figsize=(16, 8), dpi=80)
  plt.bar(np.arange(len(labels)), values, color=[color_map.get(l, 'tab:blue') for l in labels])
  plt.xticks(np.arange(len(labels)), labels, rotation=15, ha='right')
  plt.ylabel(f'Automation % at {eval_year}')
  plt.title('Automation snapshot (goods) – per scenario')
  plt.tight_layout()
  out_cap_bars = os.path.join(viz_dir, 'automation_at_cap_bars.png')
  plt.savefig(out_cap_bars, dpi=300, bbox_inches='tight')
  plt.close('all')
  print(f"Saved snapshot bars to: {out_cap_bars}")


def parse_args(argv=None):
  parser = argparse.ArgumentParser(description='Run bottlenecks sweep over gamma_data and plot overlay of goods automation.')
  parser.add_argument('--param-json', '-j', dest='param_json', required=True, help='Path to a single parameters JSON file')
  parser.add_argument('--bottlenecks', action='store_true', help='Enable bottlenecks sweep mode (required for this script)')
  parser.add_argument('--gamma-data', dest='gamma_values', type=float, nargs='+', default=[0.2, 0.5, 0.8],
                      help='List of gamma_data values to sweep when data add-on is enabled (e.g., --gamma-data 0.2 0.5 0.8)')
  parser.add_argument('--t-cap', dest='t_cap', type=int, default=None, help='Optional calendar year cap for plots')
  return parser.parse_args(argv)


if __name__ == '__main__':
  args = parse_args()

  if not args.bottlenecks:
    print('Please pass --bottlenecks to run the data bottlenecks sweep.')
    sys.exit(2)

  run_bottlenecks_sweep(args.param_json, args.gamma_values, args.t_cap) 