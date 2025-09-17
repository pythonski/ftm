import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as _mticker
import plotly.graph_objects as go  # type: ignore

from .utils import get_option, get_parameter_table, init_cli_arguments, handle_cli_arguments
from .model import SimulateTakeOff
from .plotting_utils import save_overlay_csv_data
from .plotting import (
  plot_model_metric,
  plot_vlines,
  plot_fraction_paths_overlay,
  plot_unemployment_rate,
  _ensure_unique_legend,
)

NO_IMG = os.environ.get('FTM_NO_IMAGE_EXPORT', '').strip().lower() in ('1', 'true', 'yes', 'on')

def maybe_write_image(fig, path, **kwargs):
  if NO_IMG:
    return
  try:
    fig.write_image(path, **kwargs)
  except Exception as e:
    print(f"[cli] Skipping image export {path}: {e}")


if __name__ == "__main__":
  parser = init_cli_arguments()
  args = handle_cli_arguments(parser)

  param_jsons = getattr(args, 'param_json', None)

  if param_jsons:
    if not isinstance(param_jsons, (list, tuple)):
      param_jsons = [param_jsons]

    if len(param_jsons) > 1:
      models = []
      for json_path in param_jsons:
        title, json_params, color = __import__('ftm.core.utils', fromlist=['load_parameters_from_json']).load_parameters_from_json(json_path)
        if title is None:
          title = os.path.splitext(os.path.basename(json_path))[0]
        m = SimulateTakeOff(**json_params, title=title)
        m.run_simulation()
        models.append((title, m, color))

      _BASE_PLOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
      overlay_dir = os.environ.get('FTM_OVERLAY_DIR', os.path.join(_BASE_PLOT_DIR, 'overlay_plots'))
      os.makedirs(overlay_dir, exist_ok=True)

      colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
      _YEAR_SHIFT = 3

      t_cap_overlays = None
      for name, m, color in models:
        if hasattr(m, 't_cap_overlays') and m.t_cap_overlays is not None:
          t_cap_overlays = m.t_cap_overlays
          break

      effective_t_cap = t_cap_overlays if t_cap_overlays is not None else getattr(models[0][1], 't_cap', None) if models else None

      # Build a consistent color map for scenarios (used across all overlay charts)
      scenario_color_map = {}
      for idx, (name, _m, color) in enumerate(models):
        scenario_color_map[name] = color if color is not None else colors[idx % len(colors)]

      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          x = m.timesteps[:idx_cap]
          y = m.gwp[:idx_cap]
        else:
          x = m.timesteps
          y = m.gwp
        plot_color = scenario_color_map[name]
        x_shifted = x + _YEAR_SHIFT
        fig.add_trace(go.Scatter(x=x_shifted, y=y, mode='lines', name=name,
                                 line=dict(color=plot_color)))
      fig.update_yaxes(type='log')
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='GWP over time – overlay', template='plotly_white')
      maybe_write_image(fig, os.path.join(overlay_dir, 'gwp.png'), width=1400, height=800)

      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        plot_color = scenario_color_map[name]
        full_auto_year = m.timeline_metrics['automation_gns_100%']
        idx_end = m.t_idx if np.isnan(full_auto_year) else min(m.time_to_index(full_auto_year + 1), m.t_idx)
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          idx_end = min(idx_end, idx_cap)
        x_vals = m.timesteps[:idx_end] + _YEAR_SHIFT
        y_vals = m.frac_tasks_automated_goods[:idx_end] * 100
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='lines', name=name, 
                                 line=dict(color=plot_color)))
      fig.update_yaxes(range=[0, 100], dtick=5)
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='Automation percentage over time – overlay', template='plotly_white',
                        yaxis_title='Percentage of tasks automated',
                        legend=dict(x=0.02, y=0.98, xanchor='left', yanchor='top', 
                                   font=dict(size=16), bgcolor='rgba(255,255,255,0.8)'))
      maybe_write_image(fig, os.path.join(overlay_dir, 'automation_percent.png'), width=1400, height=800)

      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        plot_color = scenario_color_map[name]
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          x = m.timesteps[:idx_cap]
          y = m.biggest_training_run[:idx_cap]
        else:
          x = m.timesteps
          y = m.biggest_training_run
        fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=y, mode='lines', name=name, 
                                 line=dict(color=plot_color)))
      fig.update_yaxes(type='log')
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='Largest training run over time – overlay', template='plotly_white')
      maybe_write_image(fig, os.path.join(overlay_dir, 'largest_training_run.png'), width=1400, height=800)

      fig = go.Figure()
      for idx, (name, m, color) in enumerate(models):
        plot_color = scenario_color_map[name]
        if effective_t_cap is not None:
          idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
          x = m.timesteps[:idx_cap]
          y_train = m.largest_training_electricity_cost_real[:idx_cap]
          y_run = m.runtime_electricity_cost_real[:idx_cap]
        else:
          x = m.timesteps
          y_train = m.largest_training_electricity_cost_real
          y_run = m.runtime_electricity_cost_real
        fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=y_train, mode='lines', name=f"{name} – training OPEX",
                                 line=dict(color=plot_color, dash='solid')))
        fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=y_run, mode='lines', name=f"{name} – runtime OPEX",
                                 line=dict(color=plot_color, dash='dot')))
      fig.update_xaxes(dtick=5)
      fig.update_layout(title='Electricity OPEX over time – overlay (2024 $)', template='plotly_white')
      maybe_write_image(fig, os.path.join(overlay_dir, 'opex.png'), width=1400, height=800)

      unemployment_models = [(name, m, color) for name, m, color in models if m.unemployment_enabled]
      if unemployment_models:
        fig = go.Figure()
        for idx, (name, m, color) in enumerate(unemployment_models):
          plot_color = scenario_color_map[name]
          if effective_t_cap is not None:
            idx_cap = min(m.time_to_index(effective_t_cap), m.t_idx)
            x = m.timesteps[:idx_cap]
            u_rate = m.U[:idx_cap] / (m.labour[:idx_cap] + m.U[:idx_cap]) * 100
          else:
            x = m.timesteps
            u_rate = m.U / (m.labour + m.U) * 100
          fig.add_trace(go.Scatter(x=x + _YEAR_SHIFT, y=u_rate, mode='lines', name=name,
                                   line=dict(color=plot_color)))
        fig.update_yaxes(range=[0, 100], title='Unemployment Rate (%)')
        fig.update_xaxes(dtick=5)
        fig.update_layout(title='Unemployment Rate over time – overlay', template='plotly_white',
                          legend=dict(x=1.02, y=1, xanchor='left', yanchor='top'),
                          yaxis_title='Unemployment Rate (%)')
        maybe_write_image(fig, os.path.join(overlay_dir, 'unemployment_rate.png'), width=1400, height=800)

      # -------------------- NEW: Lollipop chart for 20% -> 100% automation duration --------------------
      # Collect durations (goods) and build a horizontal lollipop chart
      durations_finite = []   # (name, years)
      censored = []           # [name] where 100% not reached (or 20% missing)
      for name, m, _color in models:
        delta = m.takeoff_metrics.get('full_automation_gns', np.nan)
        auto100 = m.timeline_metrics.get('automation_gns_100%') if hasattr(m, 'timeline_metrics') else np.nan
        auto20  = m.timeline_metrics.get('automation_gns_20%') if hasattr(m, 'timeline_metrics') else np.nan
        if (auto100 is None) or (isinstance(auto100, float) and np.isnan(auto100)):
          censored.append(name)
        elif delta is not None and not np.isnan(delta):
          durations_finite.append((name, float(delta)))
        else:
          censored.append(name)

      if durations_finite or censored:
        # Sort finite by duration ascending; keep censored in input order
        durations_finite.sort(key=lambda x: x[1])
        names_finite = [n for n, _ in durations_finite]
        vals_finite = [v for _, v in durations_finite]
        names_all = names_finite + censored
        colors_all = [scenario_color_map[n] for n in names_all]

        # X-axis max: use max finite, or fallback to 10 if none
        x_max = max(vals_finite) if vals_finite else 10.0
        tail_start = 0.9 * x_max

        fig = go.Figure()
        # Stems for finite durations (solid) + marker at end
        for n, v in durations_finite:
          c = scenario_color_map[n]
          fig.add_trace(go.Scatter(
            x=[0, v], y=[n, n], mode='lines', line=dict(color=c, width=4), showlegend=False,
            hoverinfo='skip'
          ))
        if durations_finite:
          fig.add_trace(go.Scatter(
            x=vals_finite, y=names_finite, mode='markers',
            marker=dict(color=[scenario_color_map[n] for n in names_finite], size=14, line=dict(color='white', width=1)),
            name='20%→100% duration'
          ))

        # Censored: full-length line with dotted tail at end
        for n in censored:
          c = scenario_color_map[n]
          # Solid segment up to tail_start
          fig.add_trace(go.Scatter(
            x=[0, tail_start], y=[n, n], mode='lines', line=dict(color=c, width=4), showlegend=False,
            hoverinfo='skip'
          ))
          # Dotted tail from tail_start to x_max
          fig.add_trace(go.Scatter(
            x=[tail_start, x_max], y=[n, n], mode='lines', line=dict(color=c, width=4, dash='dot'), showlegend=False,
            hoverinfo='skip'
          ))

        fig.update_layout(
          title='Years from 20% to 100% automation (goods) – scenarios',
          xaxis_title='Years', yaxis_title='', template='plotly_white',
          xaxis=dict(range=[0, x_max], zeroline=True, zerolinecolor='#888', dtick=1),
          margin=dict(l=180, r=40, t=60, b=60),
        )
        maybe_write_image(fig, os.path.join(overlay_dir, 'automation_20_to_100_lollipop.png'), width=1200, height=800)

      save_overlay_csv_data(models, overlay_dir, effective_t_cap)
      sys.exit(0)

    json_path = param_jsons[0]
    title, json_params, color = __import__('ftm.core.utils', fromlist=['load_parameters_from_json']).load_parameters_from_json(json_path)
    model = SimulateTakeOff(**json_params, title=title)

    if title:
      import re
      safe_title = re.sub(r'[^\w\-_.]', '_', title)
      plot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', safe_title))
    else:
      plot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'plots'))

    os.makedirs(plot_dir, exist_ok=True)

    model.run_simulation()

    # NEW: Write a single combined CSV for this scenario to FTM_OVERLAY_DIR (or default)
    overlay_base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    overlay_out_dir = os.environ.get('FTM_OVERLAY_DIR', os.path.join(overlay_base, 'overlay_plots'))
    os.makedirs(overlay_out_dir, exist_ok=True)

    _YEAR_SHIFT = 3
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      years = model.timesteps[:idx_cap]
      gwp_data = model.gwp[:idx_cap]
      training_run_data = model.biggest_training_run[:idx_cap]
      goods_automation = model.frac_tasks_automated_goods[:idx_cap] * 100
      rnd_automation = model.frac_tasks_automated_rnd[:idx_cap] * 100
      if model.unemployment_enabled:
        unemployment_rate = model.U[:idx_cap] / (model.labour[:idx_cap] + model.U[:idx_cap]) * 100
    else:
      years = model.timesteps
      gwp_data = model.gwp
      training_run_data = model.biggest_training_run
      goods_automation = model.frac_tasks_automated_goods * 100
      rnd_automation = model.frac_tasks_automated_rnd * 100
      if model.unemployment_enabled:
        unemployment_rate = model.U / (model.labour + model.U) * 100

    years_shifted = years + _YEAR_SHIFT
    training_formatted = [f"{val:.2e}" for val in training_run_data]

    import pandas as _pd  # local import to avoid global type reuse
    data = {
      'Year': years_shifted,
      'GWP': gwp_data,
      'Largest_Training_Run': training_formatted,
      'Goods_Automation': (goods_automation.astype(int) if hasattr(goods_automation, 'astype') else goods_automation),
      'RND_Automation': (rnd_automation.astype(int) if hasattr(rnd_automation, 'astype') else rnd_automation),
    }
    if model.unemployment_enabled:
      data['Unemployment_Rate'] = (np.round(unemployment_rate, 1))

    combined_df = _pd.DataFrame(data)
    outfile = os.path.join(overlay_out_dir, f"{safe_title if title else 'scenario'}.csv")
    combined_df.to_csv(outfile, index=False)

    _YEAR_SHIFT = 3

    def _shift_x():
      ax = plt.gca()
      ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + _YEAR_SHIFT)}"))
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))

    plt.figure(figsize=(14, 8), dpi=80)
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      x = model.timesteps[:idx_cap]
      y = model.gwp[:idx_cap]
    else:
      x = model.timesteps
      y = model.gwp
    plot_color = color if color is not None else 'black'
    plt.plot(x, y, label='GWP', color=plot_color)
    plt.yscale('log')
    plt.title('GWP over time')
    plot_vlines(model)
    _ensure_unique_legend()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'gwp.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

    plt.figure(figsize=(14, 8), dpi=80)
    full_auto_year = model.timeline_metrics['automation_gns_100%']
    idx_end = model.t_idx if np.isnan(full_auto_year) else min(model.time_to_index(full_auto_year + 1), model.t_idx)

    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      idx_end = min(idx_end, idx_cap)

    x_vals = model.timesteps[:idx_end]
    goods_color = color if color is not None else 'blue'
    rnd_color = color if color is not None else 'orange'
    plt.plot(x_vals, model.frac_tasks_automated_goods[:idx_end] * 100, label='Goods', color=goods_color)
    plt.plot(x_vals, model.frac_tasks_automated_rnd[:idx_end] * 100, label='R&D', color=rnd_color)
    plt.ylabel('Percentage of tasks automated')
    plt.ylim(0, 100)
    plt.title('Automation percentage over time')
    plot_vlines(model)
    _ensure_unique_legend()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'automation_percent.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

    # p(C): automation percentage as a function of compute (largest training run)
    plt.figure(figsize=(14, 8), dpi=80)

    # Slice to same horizon as automation percentage over time (full automation + 1 year and t_cap)
    full_auto_year = model.timeline_metrics['automation_gns_100%']
    idx_end_pc = model.t_idx if np.isnan(full_auto_year) else min(model.time_to_index(full_auto_year + 1), model.t_idx)
    if getattr(model, 't_cap', None) is not None:
      idx_cap_pc = min(model.time_to_index(model.t_cap), model.t_idx)
      idx_end_pc = min(idx_end_pc, idx_cap_pc)

    x_compute = model.biggest_training_run[:idx_end_pc]
    y_goods_pc = model.frac_tasks_automated_goods[:idx_end_pc] * 100
    y_rnd_pc = model.frac_tasks_automated_rnd[:idx_end_pc] * 100

    goods_color = color if color is not None else 'blue'
    rnd_color = color if color is not None else 'orange'

    plt.plot(x_compute, y_goods_pc, label='Goods', color=goods_color)
    plt.plot(x_compute, y_rnd_pc, label='R&D', color=rnd_color)

    plt.xscale('log')
    plt.ylabel('Percentage of tasks automated')
    plt.xlabel('Largest training run (FLOP)')
    plt.ylim(0, 100)
    plt.title('Automation percentage vs compute p(C)')
    _ensure_unique_legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'automation_percent_vs_compute.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

    # Task training FLOPs thresholds from AGI requirements and FLOP gap
    try:
      thresholds_goods = np.asarray(model.automation_training_flops_goods)[1:]
      thresholds_rnd = np.asarray(model.automation_training_flops_rnd)[1:]

      # X as task quantile in percent (exclude initial compute-only task at index 0)
      q_goods = (np.arange(1, len(thresholds_goods) + 1) / len(thresholds_goods)) * 100.0
      q_rnd = (np.arange(1, len(thresholds_rnd) + 1) / len(thresholds_rnd)) * 100.0

      plt.figure(figsize=(14, 8), dpi=80)
      goods_color = color if color is not None else 'blue'
      rnd_color = color if color is not None else 'orange'
      plt.plot(q_goods, thresholds_goods, label='Goods', color=goods_color)
      plt.plot(q_rnd, thresholds_rnd, label='R&D', color=rnd_color)
      plt.yscale('log')
      plt.xlabel('Task quantile (%)')
      plt.ylabel('Training FLOPs required')
      plt.title('Task training FLOPs thresholds from AGI requirements and FLOP gap')
      _ensure_unique_legend()
      plt.tight_layout()
      plt.savefig(os.path.join(plot_dir, 'task_thresholds_training.png'), dpi=300, bbox_inches='tight')
      plt.close('all')

      # p(C) from thresholds: fraction of tasks automatable vs compute threshold (log x-axis)
      xg = np.sort(thresholds_goods)
      yg = (np.arange(1, len(xg) + 1) / len(xg)) * 100.0
      xr = np.sort(thresholds_rnd)
      yr = (np.arange(1, len(xr) + 1) / len(xr)) * 100.0

      plt.figure(figsize=(14, 8), dpi=80)
      plt.step(xg, yg, where='post', label='Goods', color=goods_color)
      plt.step(xr, yr, where='post', label='R&D', color=rnd_color)
      plt.xscale('log')
      plt.xlabel('Compute C (training FLOPs)')
      plt.ylabel('Automatable tasks (%)')
      plt.title('p(C): fraction of tasks automatable vs compute (from thresholds)')
      _ensure_unique_legend()
      plt.tight_layout()
      plt.savefig(os.path.join(plot_dir, 'pC_thresholds_training.png'), dpi=300, bbox_inches='tight')
      plt.close('all')

    except Exception as _e:
      # Non-fatal: skip thresholds plot if arrays unavailable
      pass

    if model.unemployment_enabled:
      plot_unemployment_rate(model, save_path=os.path.join(plot_dir, 'unemployment_rate.png'), t_cap=getattr(model, 't_cap', None))

    plt.figure(figsize=(14, 8), dpi=80)
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      x = model.timesteps[:idx_cap]
      y = model.biggest_training_run[:idx_cap]
    else:
      x = model.timesteps
      y = model.biggest_training_run
    plot_color = color if color is not None else 'green'
    plt.plot(x, y, label='Largest training run', color=plot_color)
    plt.yscale('log')
    plt.title('Largest training run over time')
    plot_vlines(model)
    _ensure_unique_legend()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'largest_training_run.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

    delta_idx = int(1 / model.t_step)
    if model.t_idx > delta_idx:
      if getattr(model, 't_cap', None) is not None:
        idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
        x_lr_growth = model.timesteps[delta_idx:idx_cap]
        y_lr_growth = np.log(model.biggest_training_run[delta_idx:idx_cap] / model.biggest_training_run[:len(model.biggest_training_run[delta_idx:idx_cap])])
      else:
        x_lr_growth = model.timesteps[delta_idx:]
        y_lr_growth = np.log(model.biggest_training_run[delta_idx:] / model.biggest_training_run[:len(model.biggest_training_run)-delta_idx])

      plt.figure(figsize=(14, 8), dpi=80)
      plot_color = color if color is not None else 'green'
      plt.plot(x_lr_growth, y_lr_growth, color=plot_color, label='Largest training run growth')
      plt.title('Largest training run yearly growth rate')
      plt.ylabel('ln growth per year')
      plot_vlines(model)
      _ensure_unique_legend()
      _shift_x()
      plt.savefig(os.path.join(plot_dir, 'largest_training_run_growth.png'), dpi=300, bbox_inches='tight')
      plt.close('all')

    if model.t_idx > delta_idx:
      if getattr(model, 't_cap', None) is not None:
        idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
        x_growth = model.timesteps[delta_idx:idx_cap]
        y_growth = np.log(model.gwp[delta_idx:idx_cap] / model.gwp[:len(model.gwp[delta_idx:idx_cap])])
      else:
        x_growth = model.timesteps[delta_idx:]
        y_growth = np.log(model.gwp[delta_idx:] / model.gwp[:len(model.gwp)-delta_idx])

      plt.figure(figsize=(14, 8), dpi=80)
      plot_color = color if color is not None else 'black'
      plt.plot(x_growth, y_growth, color=plot_color, label='GWP growth')
      plt.title('GWP yearly growth rate')
      plt.ylabel('ln growth per year')
      plot_vlines(model)
      _ensure_unique_legend()
      _shift_x()
      plt.savefig(os.path.join(plot_dir, 'gwp_growth.png'), dpi=300, bbox_inches='tight')
      plt.close('all')

    plot_fraction_paths_overlay(model, save_path=os.path.join(plot_dir, 'fraction_paths_overlay.png'), t_cap=getattr(model, 't_cap', None))

    plt.figure(figsize=(14, 8), dpi=80)
    if getattr(model, 't_cap', None) is not None:
      idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
      x = model.timesteps[:idx_cap]
      y = model.runtime_electricity_cost_real[:idx_cap]
    else:
      x = model.timesteps
      y = model.runtime_electricity_cost_real
    plt.plot(x, y, color='crimson', label='Runtime OPEX (2024 $)')
    plt.title('Runtime electricity costs over time')
    plot_vlines(model)
    _ensure_unique_legend()
    _shift_x()
    plt.savefig(os.path.join(plot_dir, 'runtime_opex.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

    print(f"All plots and CSV files saved to: {plot_dir}")
    sys.exit(0)

  parameter_table = get_parameter_table(tradeoff_enabled="from_spreadsheet")
  best_guess_parameters = {parameter: row['Best guess'] for parameter, row in parameter_table.iterrows()}
  model = SimulateTakeOff(**best_guess_parameters)
  title = getattr(model, 'title', None)

  model.run_simulation()

  updated_conservative = (title == 'updated_conservative')
  _YEAR_SHIFT = 3
  _PLOT_CAP_YEAR = 2100
  _PLOT_CAP_X = _PLOT_CAP_YEAR - _YEAR_SHIFT

  def _customise_axis(ax, t_cap=None):
    _PLOT_START_YEAR = 2025
    _PLOT_START_X = _PLOT_START_YEAR - _YEAR_SHIFT
    ax.set_xlim(left=_PLOT_START_X)
    if t_cap is not None:
      _PLOT_CAP_X = t_cap - _YEAR_SHIFT
      _, xmax = ax.get_xlim()
      ax.set_xlim(right=min(xmax, _PLOT_CAP_X))
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
    elif updated_conservative:
      ax.xaxis.set_major_locator(_mticker.MultipleLocator(5))
      _, xmax = ax.get_xlim()
      ax.set_xlim(right=min(xmax, _PLOT_CAP_X))

  plot_model_metric(model, 'gwp', year_shift=3, t_cap=getattr(model, 't_cap', None))
  if plt.gca().lines:
    plt.gca().lines[0].set_label('GWP')
  plt.legend()
  _customise_axis(plt.gca(), t_cap=getattr(model, 't_cap', None))

  if updated_conservative:
    _PLOT_DIR_NAME = 'conservative_plots'
  elif title == 'updated_baseline':
    _PLOT_DIR_NAME = 'baseline_plots'
  else:
    _PLOT_DIR_NAME = 'plots'

  _BASE_PLOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
  plot_dir = os.path.join(_BASE_PLOT_DIR, _PLOT_DIR_NAME)
  os.makedirs(plot_dir, exist_ok=True)
  plt.savefig(os.path.join(plot_dir, 'gwp.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  plt.figure(figsize=(14,8), dpi=80)
  full_auto_year = model.timeline_metrics['automation_gns_100%']
  if np.isnan(full_auto_year):
    idx_end = model.t_idx
  else:
    idx_end = model.time_to_index(full_auto_year + 1)
    idx_end = min(idx_end, model.t_idx)

  if getattr(model, 't_cap', None) is not None:
    idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
    idx_end = min(idx_end, idx_cap)

  x = model.timesteps[:idx_end]
  plt.plot(x, model.frac_tasks_automated_goods[:idx_end] * 100, label='Goods', color='blue')
  plt.plot(x, model.frac_tasks_automated_rnd[:idx_end] * 100, label='R&D', color='orange')
  plt.ylabel('Percentage of tasks automated')
  plt.ylim(0, 100)
  plot_vlines(model)
  ax = plt.gca()
  ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
  ax.yaxis.set_major_locator(_mticker.MultipleLocator(5))
  plt.legend()
  plt.title('Automation percentage over time')
  _customise_axis(ax, t_cap=getattr(model, 't_cap', None))

  plt.savefig(os.path.join(plot_dir, 'automation_percent.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  # p(C): automation percentage as a function of compute (largest training run)
  plt.figure(figsize=(14, 8), dpi=80)

  # Slice to same horizon as automation percentage over time (full automation + 1 year and t_cap)
  full_auto_year = model.timeline_metrics['automation_gns_100%']
  idx_end_pc = model.t_idx if np.isnan(full_auto_year) else min(model.time_to_index(full_auto_year + 1), model.t_idx)
  if getattr(model, 't_cap', None) is not None:
    idx_cap_pc = min(model.time_to_index(model.t_cap), model.t_idx)
    idx_end_pc = min(idx_end_pc, idx_cap_pc)

  x_compute = model.biggest_training_run[:idx_end_pc]
  y_goods_pc = model.frac_tasks_automated_goods[:idx_end_pc] * 100
  y_rnd_pc = model.frac_tasks_automated_rnd[:idx_end_pc] * 100

  goods_color = color if color is not None else 'blue'
  rnd_color = color if color is not None else 'orange'

  plt.plot(x_compute, y_goods_pc, label='Goods', color=goods_color)
  plt.plot(x_compute, y_rnd_pc, label='R&D', color=rnd_color)

  plt.xscale('log')
  plt.ylabel('Percentage of tasks automated')
  plt.xlabel('Largest training run (FLOP)')
  plt.ylim(0, 100)
  plt.title('Automation percentage vs compute p(C)')
  _ensure_unique_legend()
  plt.tight_layout()
  plt.savefig(os.path.join(plot_dir, 'automation_percent_vs_compute.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  # Task training FLOPs thresholds from AGI requirements and FLOP gap
  try:
    thresholds_goods = np.asarray(model.automation_training_flops_goods)[1:]
    thresholds_rnd = np.asarray(model.automation_training_flops_rnd)[1:]

    # X as task quantile in percent (exclude initial compute-only task at index 0)
    q_goods = (np.arange(1, len(thresholds_goods) + 1) / len(thresholds_goods)) * 100.0
    q_rnd = (np.arange(1, len(thresholds_rnd) + 1) / len(thresholds_rnd)) * 100.0

    plt.figure(figsize=(14, 8), dpi=80)
    goods_color = color if color is not None else 'blue'
    rnd_color = color if color is not None else 'orange'
    plt.plot(q_goods, thresholds_goods, label='Goods', color=goods_color)
    plt.plot(q_rnd, thresholds_rnd, label='R&D', color=rnd_color)
    plt.yscale('log')
    plt.xlabel('Task quantile (%)')
    plt.ylabel('Training FLOPs required')
    plt.title('Task training FLOPs thresholds from AGI requirements and FLOP gap')
    _ensure_unique_legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'task_thresholds_training.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
  except Exception as _e:
    # Non-fatal: skip thresholds plot if arrays unavailable
    pass

  if model.unemployment_enabled:
    plot_unemployment_rate(model, save_path=os.path.join(plot_dir, 'unemployment_rate.png'), t_cap=getattr(model, 't_cap', None))

  plt.figure(figsize=(14,8), dpi=80)
  if getattr(model, 't_cap', None) is not None:
    cap_year = model.t_cap
  else:
    cap_year = 2100 if updated_conservative else 2035
  idx_end_lr = min(model.time_to_index(cap_year), model.t_idx)
  x = model.timesteps[:idx_end_lr]
  plt.plot(x, model.biggest_training_run[:idx_end_lr], color='green', label='Largest training run')
  y_lr = model.biggest_training_run[:idx_end_lr]
  if len(y_lr) > 1:
    peak_idx = int(np.argmax(y_lr))
    peak_y = y_lr[peak_idx]
    if peak_idx < len(y_lr) - 1 and y_lr[-1] < peak_y:
      peak_x = x[peak_idx]
  plt.yscale('log')
  if len(model.biggest_training_run) > 0:
    ymin = model.biggest_training_run[0] * 0.8
    ax = plt.gca()
    ymax = ax.get_ylim()[1]
    ax.set_ylim(bottom=ymin, top=ymax)
  ax = plt.gca()
  ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
  if len(x) > 0:
    ax.set_xlim(left=x[0])
  plt.title('Largest training run over time')
  plot_vlines(model)
  plt.legend()
  _customise_axis(ax, t_cap=getattr(model, 't_cap', None))
  plt.savefig(os.path.join(plot_dir, 'largest_training_run.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  delta_idx = int(1 / model.t_step)
  if getattr(model, 't_cap', None) is not None:
    cap_year_growth = model.t_cap
  else:
    cap_year_growth = 2100 if updated_conservative else 2035
  idx_end_growth = min(model.time_to_index(cap_year_growth), model.t_idx)

  x_growth = model.timesteps[delta_idx:idx_end_growth]
  min_len = min(len(model.gwp[delta_idx:idx_end_growth]), len(model.gwp[:idx_end_growth-delta_idx]))
  y_growth = np.log(model.gwp[delta_idx:delta_idx+min_len] / model.gwp[:min_len])

  plt.figure(figsize=(14, 8), dpi=80)
  plt.plot(x_growth, y_growth, color='black', label='GWP growth')
  plot_vlines(model)

  ax = plt.gca()
  ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
  ax.xaxis.set_major_locator(_mticker.MultipleLocator(2))
  plt.legend()
  plt.title('GWP yearly growth rate')
  plt.ylabel('ln growth per year')
  _customise_axis(ax, t_cap=getattr(model, 't_cap', None))
  plt.savefig(os.path.join(plot_dir, 'gwp_growth.png'), dpi=300, bbox_inches='tight')
  plt.close('all')

  idx_end_lr_growth = idx_end_lr
  if idx_end_lr_growth - delta_idx > 0:
    x_lr_growth = model.timesteps[delta_idx:idx_end_lr_growth]
    min_len = min(len(model.biggest_training_run[delta_idx:idx_end_lr_growth]), len(model.biggest_training_run[:idx_end_lr_growth-delta_idx]))
    y_lr_growth = np.log(model.biggest_training_run[delta_idx:delta_idx+min_len] / model.biggest_training_run[:min_len])

    plt.figure(figsize=(14, 8), dpi=80)
    plot_color = color if color is not None else 'green'
    plt.plot(x_lr_growth, y_lr_growth, color=plot_color, label='Largest training run growth')
    plot_vlines(model)

    ax = plt.gca()
    ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda val, pos: f"{int(val + 3)}"))
    ax.xaxis.set_major_locator(_mticker.MultipleLocator(1))
    plt.legend()
    plt.title('Largest training run yearly growth rate')
    plt.ylabel('ln growth per year')
    _customise_axis(ax, t_cap=getattr(model, 't_cap', None))
    plt.savefig(os.path.join(plot_dir, 'largest_training_run_growth.png'), dpi=300, bbox_inches='tight')
    plt.close('all')

  plot_fraction_paths_overlay(model, save_path=os.path.join(plot_dir, 'fraction_paths_overlay.png'), t_cap=getattr(model, 't_cap', None)) 