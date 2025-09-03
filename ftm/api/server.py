import io
import os
import base64
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify
from flask_cors import CORS

from ftm.core.model import SimulateTakeOff
from ftm.core.plotting import plot_model_metric, plot_vlines, _ensure_unique_legend, plot_unemployment_rate
from ftm.core.utils import get_parameter_table
import matplotlib.ticker as _mticker
import numpy as np
import inspect

app = Flask(__name__)
CORS(app)


def _filter_params_from_json(data_dict):
  title = data_dict.pop('title', None)
  color = data_dict.pop('color', None)
  valid_keys = set(inspect.signature(SimulateTakeOff).parameters.keys())
  params = {k: v for k, v in data_dict.items() if k in valid_keys}
  return title, params, color


def _fig_to_data_url():
  buf = io.BytesIO()
  plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
  plt.close('all')
  buf.seek(0)
  b64 = base64.b64encode(buf.read()).decode('ascii')
  return f"data:image/png;base64,{b64}"


@app.route('/health', methods=['GET'])
def health():
  return jsonify({'status': 'ok'})


@app.route('/run', methods=['POST'])
def run_model():
  try:
    # Accept either raw JSON body or multipart with a file field
    if request.content_type and 'multipart/form-data' in request.content_type:
      file = request.files.get('file') or request.files.get('json')
      if not file:
        return jsonify({'error': 'No file uploaded under field "file" or "json"'}), 400
      data = json.load(file.stream)
    else:
      data = request.get_json(silent=True)
      if data is None:
        # try raw body
        try:
          data = json.loads(request.data.decode('utf-8'))
        except Exception:
          return jsonify({'error': 'Invalid or missing JSON payload'}), 400

    # Filter and construct model
    data = dict(data)  # copy
    title, user_params, color = _filter_params_from_json(data)

    # Merge with best-guess defaults
    parameter_table = get_parameter_table(tradeoff_enabled="from_spreadsheet")
    defaults = {parameter: row['Best guess'] for parameter, row in parameter_table.iterrows()}
    params = {**defaults, **user_params}

    model = SimulateTakeOff(**params, title=title)
    model.run_simulation()

    images = {}

    # 1) GWP
    plot_model_metric(model, 'gwp', year_shift=3, t_cap=getattr(model, 't_cap', None))
    if plt.gca().lines:
      plt.gca().lines[0].set_label('GWP')
    plt.legend()
    images['gwp.png'] = _fig_to_data_url()

    # 2) Automation percentage (goods vs R&D)
    plt.figure(figsize=(14, 8), dpi=80)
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
    images['automation_percent.png'] = _fig_to_data_url()

    # 3) Largest training run
    plt.figure(figsize=(14, 8), dpi=80)
    if getattr(model, 't_cap', None) is not None:
      cap_year = model.t_cap
      idx_end_lr = min(model.time_to_index(cap_year), model.t_idx)
    else:
      idx_end_lr = model.t_idx
    x = model.timesteps[:idx_end_lr]
    plt.plot(x, model.biggest_training_run[:idx_end_lr], color='green', label='Largest training run')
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
    images['largest_training_run.png'] = _fig_to_data_url()

    # 4) Unemployment rate (optional)
    if getattr(model, 'unemployment_enabled', False):
      plot_unemployment_rate(model, save_path=None, t_cap=getattr(model, 't_cap', None))
      images['unemployment_rate.png'] = _fig_to_data_url()
    else:
      images['unemployment_rate.png'] = None

    return jsonify({'status': 'ok', 'title': title, 'images': images})
  except Exception as e:
    return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == '__main__':
  host = os.environ.get('HOST', '0.0.0.0')
  port = int(os.environ.get('PORT', '8000'))
  app.run(host=host, port=port) 