import os
import json
import uuid
import traceback
from threading import Thread, Lock
from datetime import datetime
from typing import Dict, Any

from flask import Flask, request, jsonify, send_from_directory, abort, redirect  # type: ignore
try:
  from flask_cors import CORS  # type: ignore
  _CORS_AVAILABLE = True
except Exception:
  _CORS_AVAILABLE = False

# Import simulation utilities
from ftm.core.model import SimulateTakeOff
from ftm.core.utils import get_parameter_table, get_option
from ftm.core.export import save_csv_data

app = Flask(__name__)
if _CORS_AVAILABLE:
  CORS(app)

# ----------------------------------------------------------------------------
# Job state
# ----------------------------------------------------------------------------
_jobs_lock = Lock()
_jobs: Dict[str, Dict[str, Any]] = {}

STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')
# ftm/api → .. = ftm, .. = /app; then /scenarios
SCENARIOS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'scenarios'))
# Prefer upper-case Race directory but fall back to lower-case if needed
_PRECOMP_RACE_DIR_UPPER = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Race'))
_PRECOMP_RACE_DIR_LOWER = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'race'))
PRECOMP_RACE_DIR = _PRECOMP_RACE_DIR_UPPER if os.path.isdir(_PRECOMP_RACE_DIR_UPPER) else _PRECOMP_RACE_DIR_LOWER


def _jobs_dir() -> str:
  base = get_option('report_dir', os.path.join(os.getcwd(), '_output_'))
  jobs_path = os.path.join(base, 'api_jobs')
  os.makedirs(jobs_path, exist_ok=True)
  return jobs_path


def _now_iso() -> str:
  return datetime.utcnow().isoformat() + 'Z'

# Helper to start a simulation job

def _start_job(overrides: Dict[str, Any], label: str = None) -> str:
  job_id = uuid.uuid4().hex
  with _jobs_lock:
    _jobs[job_id] = {
      'id': job_id,
      'status': 'queued',
      'created_at': _now_iso(),
      'started_at': None,
      'finished_at': None,
      'output_dir': None,
      'result_files': [],
      'params': overrides,
      'label': label,
    }
  t = Thread(target=_run_simulation_job, args=(job_id, overrides), daemon=True)
  t.start()
  return job_id


# ----------------------------------------------------------------------------
# Self-hosted dashboard
# ----------------------------------------------------------------------------
@app.get('/')
def index_redirect():
  return redirect('/ui')


@app.get('/ui')
def ui_index():
  return send_from_directory(STATIC_DIR, 'index.html')


@app.get('/ui/<path:path>')
def ui_assets(path: str):
  return send_from_directory(STATIC_DIR, path)


# ----------------------------------------------------------------------------
# Scenarios API (read-only)
# ----------------------------------------------------------------------------
@app.get('/scenarios')
def list_scenarios():
  try:
    files = [f for f in os.listdir(SCENARIOS_DIR) if f.endswith('.json')]
  except Exception:
    files = []
  items = []
  for f in sorted(files):
    path = os.path.join(SCENARIOS_DIR, f)
    title = None
    color = None
    try:
      with open(path, 'r') as fh:
        data = json.load(fh)
        title = data.get('title')
        color = data.get('color')
    except Exception:
      pass
    items.append({
      'file': f,
      'name': os.path.splitext(f)[0],
      'title': title or os.path.splitext(f)[0],
      'color': color,
    })
  return jsonify({'scenarios': items})


@app.get('/scenarios/<name>')
def get_scenario(name: str):
  safe = name.replace('..', '').replace('/', '')
  filename = safe if safe.endswith('.json') else safe + '.json'
  path = os.path.join(SCENARIOS_DIR, filename)
  if not os.path.commonpath([SCENARIOS_DIR, os.path.abspath(path)]) == SCENARIOS_DIR:
    return jsonify({'error': 'invalid path'}), 400
  if not os.path.exists(path):
    return jsonify({'error': 'not found'}), 404
  try:
    with open(path, 'r') as fh:
      data = json.load(fh)
    return jsonify(data)
  except Exception as e:
    return jsonify({'error': str(e)}), 500


# ----------------------------------------------------------------------------
# Precomputed Race CSVs
# ----------------------------------------------------------------------------
@app.get('/race/precomputed/list')
def race_precomputed_list():
  if not os.path.isdir(PRECOMP_RACE_DIR):
    return jsonify({'files': [], 'note': 'precomputed race directory not found'}), 200
  files = [f for f in os.listdir(PRECOMP_RACE_DIR) if f.endswith('.csv')]
  files.sort()
  return jsonify({'files': files})


@app.get('/race/precomputed/<path:filename>')
def race_precomputed_get(filename: str):
  if not os.path.isdir(PRECOMP_RACE_DIR):
    return jsonify({'error': 'precomputed race directory not found'}), 404
  if '..' in filename or filename.startswith('/'):
    abort(400)
  target = os.path.join(PRECOMP_RACE_DIR, filename)
  if not os.path.exists(target):
    return jsonify({'error': 'file not found'}), 404
  return send_from_directory(PRECOMP_RACE_DIR, filename, as_attachment=False)


# ----------------------------------------------------------------------------
# Spec endpoint: expose params (min, default, max)
# ----------------------------------------------------------------------------
@app.get('/spec')
def spec():
  table = get_parameter_table()
  # Build minimal spec for sliders
  params = []
  for name, row in table.iterrows():
    try:
      default = row.get('Best guess')
      pmin = row.get('Conservative')
      pmax = row.get('Aggressive')
      params.append({
        'name': name,
        'label': str(row.get('Parameter')) if 'Parameter' in row else name,
        'default': None if (default != default) else default,  # NaN-safe
        'min': None if (pmin != pmin) else pmin,
        'max': None if (pmax != pmax) else pmax,
      })
    except Exception:
      continue

  return jsonify({
    'parameters': params,
    'notes': 'Defaults correspond to Best guess; slider bounds use Conservative/Aggressive where defined.'
  })


# ----------------------------------------------------------------------------
# Job runner
# ----------------------------------------------------------------------------


def _run_simulation_job(job_id: str, overrides: Dict[str, Any]):
  with _jobs_lock:
    job = _jobs.get(job_id)
    if not job:
      return
    job['status'] = 'running'
    job['started_at'] = _now_iso()

  try:
    table = get_parameter_table()
    base_params = {
      name: row.get('Best guess')
      for name, row in table.iterrows()
    }

    valid_keys = set(SimulateTakeOff.__init__.__code__.co_varnames)
    params = {k: v for k, v in base_params.items() if k in valid_keys}
    for k, v in overrides.items():
      if k in valid_keys:
        params[k] = v

    params.setdefault('dynamic_t_end', True)
    params.setdefault('allocation_rule', 'replicator')

    model = SimulateTakeOff(**params)
    model.run_simulation()

    output_dir = os.path.join(_jobs_dir(), job_id)
    os.makedirs(output_dir, exist_ok=True)
    save_csv_data(model, output_dir, t_cap=None)

    with _jobs_lock:
      job = _jobs[job_id]
      job['status'] = 'done'
      job['finished_at'] = _now_iso()
      job['output_dir'] = output_dir
      job['result_files'] = sorted([f for f in os.listdir(output_dir) if f.endswith('.csv')])
  except Exception as e:
    tb = traceback.format_exc()
    with _jobs_lock:
      job = _jobs.get(job_id)
      if job is not None:
        job['status'] = 'error'
        job['error'] = str(e)
        job['traceback'] = tb
        job['finished_at'] = _now_iso()


# ----------------------------------------------------------------------------
# Run endpoint: start a job
# ----------------------------------------------------------------------------
@app.post('/run')
def run():
  try:
    payload = request.get_json(force=True, silent=False) or {}
  except Exception:
    return jsonify({'error': 'Invalid JSON'}), 400

  overrides = payload.get('params') or {}
  if not isinstance(overrides, dict):
    return jsonify({'error': 'params must be an object'}), 400

  label = payload.get('label') if isinstance(payload.get('label'), str) else None
  job_id = _start_job(overrides, label=label)
  return jsonify({'job_id': job_id})


# ----------------------------------------------------------------------------
# Upload endpoint: accept one or multiple JSON files and start jobs
# ----------------------------------------------------------------------------
@app.post('/upload')
def upload():
  if not request.files:
    return jsonify({'error': 'no files uploaded; use multipart/form-data with one or more files[]'}), 400

  files = request.files.getlist('files')
  if not files:
    # Fallback: if client didn't use the key 'files', accept all provided files
    files = list(request.files.values())

  accepted = []
  errors = []

  for f in files:
    fname = f.filename or 'scenario.json'
    try:
      raw = f.read()
      if isinstance(raw, (bytes, bytearray)):
        data = json.loads(raw.decode('utf-8'))
      else:
        data = json.loads(raw)
    except Exception as e:
      errors.append({'filename': fname, 'error': f'failed to parse JSON: {str(e)}'})
      continue

    if isinstance(data, dict):
      overrides = data.get('params') if isinstance(data.get('params'), dict) else data
    else:
      errors.append({'filename': fname, 'error': 'top-level JSON must be an object'})
      continue

    label = None
    if isinstance(data, dict):
      if isinstance(data.get('title'), str):
        label = data.get('title')
      else:
        label = os.path.splitext(os.path.basename(fname))[0]

    try:
      job_id = _start_job(overrides, label=label)
      accepted.append({'filename': fname, 'job_id': job_id, 'label': label})
    except Exception as e:
      errors.append({'filename': fname, 'error': str(e)})

  if not accepted:
    return jsonify({'error': 'no valid scenario files were accepted', 'errors': errors}), 400

  return jsonify({'jobs': accepted, 'errors': errors})


# ----------------------------------------------------------------------------
# Status endpoint
# ----------------------------------------------------------------------------
@app.get('/status/<job_id>')
def status(job_id: str):
  with _jobs_lock:
    job = _jobs.get(job_id)
    if not job:
      return jsonify({'error': 'job not found'}), 404
    view = {k: v for k, v in job.items() if k != 'output_dir'}
  return jsonify(view)


# ----------------------------------------------------------------------------
# Results endpoints
# ----------------------------------------------------------------------------
@app.get('/results/<job_id>/list')
def list_results(job_id: str):
  with _jobs_lock:
    job = _jobs.get(job_id)
    if not job:
      return jsonify({'error': 'job not found'}), 404
    if job.get('status') != 'done':
      return jsonify({'error': 'job not completed'}), 400
    files = job.get('result_files', [])
  return jsonify({'files': files})


@app.get('/results/<job_id>/<path:filename>')
def get_result(job_id: str, filename: str):
  with _jobs_lock:
    job = _jobs.get(job_id)
    if not job:
      return jsonify({'error': 'job not found'}), 404
    if job.get('status') != 'done':
      return jsonify({'error': 'job not completed'}), 400
    output_dir = job.get('output_dir')
    if not output_dir:
      return jsonify({'error': 'no output directory recorded'}), 500
  if '..' in filename or filename.startswith('/'):
    abort(400)
  if not os.path.exists(os.path.join(output_dir, filename)):
    return jsonify({'error': 'file not found'}), 404
  return send_from_directory(output_dir, filename, as_attachment=False)


# ----------------------------------------------------------------------------
# Health check
# ----------------------------------------------------------------------------
@app.get('/healthz')
def healthz():
  return jsonify({'status': 'ok'})


if __name__ == '__main__':
  port = int(os.environ.get('PORT', '8000'))
  app.run(host='0.0.0.0', port=port, debug=True) 