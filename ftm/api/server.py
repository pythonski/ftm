# server.py
import os
import sys
import json
import uuid
import time
from typing import Dict, Any, Optional
from pathlib import Path

from flask import Flask, jsonify, request, make_response  # updated
from flask_cors import CORS
from werkzeug.middleware.proxy_fix import ProxyFix          # new
import pandas as pd
import numpy as np

# Make local repo importable as before
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from ftm.core.model import SimulateTakeOff

# Ensure upload directory exists when module loads
def ensure_upload_dir() -> None:
    # Kept, but uploads will not be persisted anymore in this version
    os.makedirs(UPLOAD_DIR, exist_ok=True)

# Upload directory will be ensured after constants are defined

# ------------------------------------------------------------------------------------
# App and CORS
# ------------------------------------------------------------------------------------
app = Flask(__name__)
# Trust proxy headers so request.is_secure works behind Cloud Run
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Secret for signing cookies. Override in prod.
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", uuid.uuid4().hex)

# Session cookie config
SESSION_COOKIE_NAME = os.environ.get("SESSION_COOKIE_NAME", "ftm_sid")
SESSION_COOKIE_SAMESITE = os.environ.get("SESSION_COOKIE_SAMESITE", "Lax")
SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "true").lower() == "true"
SESSION_TTL_SECONDS = int(os.environ.get("SESSION_TTL_SECONDS", "7200"))  # 2 hours default

# CORS. If you host frontend on a different origin, set FRONTEND_ORIGIN to that URL.
FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN")
if FRONTEND_ORIGIN:
    CORS(app, resources={r"/api/*": {"origins": FRONTEND_ORIGIN}}, supports_credentials=True)
else:
    CORS(app, resources={r"/api/*": {"origins": "*"}})

# ------------------------------------------------------------------------------------
# Paths and constants (unchanged)
# ------------------------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_CSV_PATH = os.environ.get(
    "FTM_OVERLAY_CSV",
    os.path.join(REPO_ROOT, "overlay_plots", "combined_overlay_data.csv"),
)
UPLOAD_DIR = os.environ.get("FTM_UPLOAD_DIR", os.path.join(REPO_ROOT, "uploads"))
BASELINE_JSON_PATH = os.path.join(REPO_ROOT, "scenarios", "baseline.json")

# Ensure upload directory exists after constants are set
ensure_upload_dir()

DEFAULT_SCENARIO_LABELS = {
    "plateau": "Plateau",
    "big_ai": "Big AI",
    "race": "Race",
    "take_off": "Take-Off",
}

SCENARIO_PARAM_DEFAULTS: Dict[str, Dict[str, float]] = {
    "plateau": {
        "full_automation_requirements_training": 8e40,
        "full_automation_requirements_runtime": 1e20,
        "flop_gap_training": 1e10,
        "flop_gap_runtime": 100,
        "hardware_returns": 2.5,
        "software_returns": 0.6,
        "gamma_data": 0.5,
    },
    "big_ai": {
        "full_automation_requirements_training": 4e36,
        "full_automation_requirements_runtime": 1.6e18,
        "flop_gap_training": 1e8,
        "flop_gap_runtime": 10,
        "hardware_returns": 4.5,
        "software_returns": 1.8,
        "gamma_data": 0.5,
    },
    "race": {
        "full_automation_requirements_training": 2e36,
        "full_automation_requirements_runtime": 1e17,
        "flop_gap_training": 1e8,
        "flop_gap_runtime": 10,
        "hardware_returns": 4.5,
        "software_returns": 1.8,
        "gamma_data": 0.35,
    },
    "take_off": {
        "full_automation_requirements_training": 1e36,
        "full_automation_requirements_runtime": 1e17,
        "flop_gap_training": 1e8,
        "flop_gap_runtime": 10,
        "hardware_returns": 5,
        "software_returns": 3.25,
        "gamma_data": 0.2,
    },
}

METRIC_COLUMNS = {
    "GWP": "GWP",
    "Largest_Training_Run": "Largest_Training_Run",
    "Goods_Automation": "Goods_Automation",
    "RND_Automation": "RND_Automation",
    "Unemployment_Rate": "Unemployment_Rate",
}

KNOWN_SUFFIXES = ["plateau", "big_ai", "race", "take_off"]

BASELINE_PARAMS: Dict[str, Any] = {
    # ... keep your baseline dict exactly as before ...
    # no changes needed here
    "title": "Big AI",
    "full_automation_requirements_training": 4e36,
    "flop_gap_training": 1e8,
    "goods_vs_rnd_requirements_training": 3,
    "full_automation_requirements_runtime": 1.6e18,
    "runtime_training_max_tradeoff": 100,
    "labour_substitution_rnd": -0.5,
    "hardware_returns": 4.5,
    "software_returns": 1.8,
    "rnd_parallelization_penalty": 0.5,
    "frac_gwp_compute_growth": 0.19,
    "frac_compute_training_ceiling": 0.1,
    "initial_biggest_training_run": 6e25,
    "flop_gap_runtime": 10,
    "goods_vs_rnd_requirements_runtime": 100,
    "runtime_training_tradeoff": 1.5,
    "labour_substitution_goods": -0.5,
    "capital_substitution_goods": -0.4,
    "capital_substitution_rnd": -0.25,
    "research_experiments_substitution_software": -0.01,
    "compute_software_rnd_experiments_efficiency": 0.4,
    "hardware_performance_ceiling": 1e26,
    "software_ceiling": 1e12,
    "hardware_delay": 1,
    "frac_capital_hardware_rnd_ceiling": 0.03,
    "frac_labour_hardware_rnd_ceiling": 0.03,
    "frac_compute_hardware_rnd_ceiling": 0.2,
    "frac_labour_software_rnd_ceiling": 0.03,
    "frac_compute_software_rnd_ceiling": 0.2,
    "frac_gwp_compute_ceiling": 0.1,
    "initial_frac_capital_hardware_rnd": 0.002,
    "initial_frac_labour_hardware_rnd": 0.002,
    "initial_frac_compute_hardware_rnd": 0.002,
    "initial_frac_labour_software_rnd": 0.0002,
    "initial_frac_compute_software_rnd": 0.0002,
    "ratio_initial_to_cumulative_input_hardware_rnd": 0.047,
    "ratio_initial_to_cumulative_input_software_rnd": 0.2,
    "initial_hardware_production": 2.5e29,
    "ratio_hardware_to_initial_hardware_production": 2,
    "initial_buyable_hardware_performance": 4e18,
    "initial_gwp": 8.9e13,
    "initial_population": 3.6e9,
    "initial_cognitive_share_goods": 0.5,
    "initial_cognitive_share_hardware_rnd": 0.7,
    "initial_compute_share_goods": 0.01,
    "initial_compute_share_rnd": 0.01,
    "initial_experiment_share_software_rnd": 0.3,
    "initial_capital_growth": 0.03,
    "labour_growth": 0.008,
    "tfp_growth": 0.005,
    "compute_depreciation": 0.2,
    "money_cap_training_before_wakeup": 4e9,
    "training_requirements_steepness": 0,
    "runtime_requirements_steepness": 0,
    "runtime_training_tradeoff_enabled": True,
    "cooldown_threshold": 0.6,
    "cooldown_window": 5,
    "cooldown_enabled": False,
    "kappa_compute": 0.1,
    "kappa_hardware": 1,
    "kappa_labour": 0.2,
    "t_cap": 2037,
    "t_cap_overlays": 2037,
    "color": "#f47d5b",
    "unemployment_enabled": True,
    "unemployment_type": "legacy",
    "unemployment_params": {
        "logistic_k": 15,
        "logistic_p": 0.08,
        "immediate_reemployment_frac": 0.15,
        "zeta_V": 0.002,
        "delta_V": 0.7,
        "m": 0.3,
        "alpha": 0.4,
        "second_pass_enabled": False
    },
    "unemployment_params_legacy": {
        "redeployment_rate": 0.02,
        "job_finding_base_rate": 0.03,
        "scarring_lambda": 0.5,
        "displacement_k": 30,
        "displacement_mid": 0.03,
        "second_pass_enabled": False,
        "lambda_U": 0.0
    },
    "chinchilla_a": 406.4,
    "chinchilla_b": 410.7,
    "chinchilla_alpha": 0.34,
    "chinchilla_beta": 0.28,
    "chinchilla_compute_const": 6.0,
    "d_net": 5.1e14,
    "initial_data_stock": 3.0e13,
    "lambda_net": 1.2e14,
    "kappa_0": 2e11,
    "kappa_1": 1e12,
    "gamma_data": 0.5,
    "initial_frac_compute_data": 1e-4,
    "frac_compute_data_ceiling": 0.02,
    "data_addon_enabled": True,
    "extended_data_model": False,
    "phi_xi": 0.1,
    "pi_clip": 10.0
}

# ------------------------------------------------------------------------------------
# Per-session in-memory store. Nothing is persisted. Entries are pruned by TTL.
# ------------------------------------------------------------------------------------
SESSION_STORES: Dict[str, Dict[str, Any]] = {}
SESSION_LAST_SEEN: Dict[str, float] = {}

def _get_or_create_sid() -> str:
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    if not sid:
        sid = uuid.uuid4().hex
    SESSION_LAST_SEEN[sid] = time.time()
    return sid

def _get_store(sid: str) -> Dict[str, Any]:
    return SESSION_STORES.setdefault(sid, {
        "pending_models": {},    # model_id -> {id, title, params}
        "user_scenarios": {},    # title -> scenario dict
        "user_parameters": {},   # title -> extracted_params
    })

def _prune_sessions() -> None:
    now = time.time()
    expired = [sid for sid, ts in SESSION_LAST_SEEN.items() if now - ts > SESSION_TTL_SECONDS]
    for sid in expired:
        SESSION_LAST_SEEN.pop(sid, None)
        SESSION_STORES.pop(sid, None)

def _with_cookie(response, sid: str):
    response.set_cookie(
        SESSION_COOKIE_NAME, sid,
        httponly=True,
        secure=SESSION_COOKIE_SECURE,
        samesite=SESSION_COOKIE_SAMESITE,
        max_age=None
    )
    return response

# ------------------------------------------------------------------------------------
# Helpers from your original code
# ------------------------------------------------------------------------------------
def load_overlay_dataframe() -> pd.DataFrame:
    if not os.path.exists(DATA_CSV_PATH):
        raise FileNotFoundError(f"Overlay CSV not found at {DATA_CSV_PATH}")
    df = pd.read_csv(DATA_CSV_PATH)
    return df

def dataframe_to_scenarios(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    scenarios: Dict[str, Dict[str, Any]] = {}
    for suffix in KNOWN_SUFFIXES:
        has_any = any((f"{METRIC_COLUMNS['GWP']}_{suffix}" in df.columns) for metric in METRIC_COLUMNS.values())
        if not has_any:
            continue
        label = DEFAULT_SCENARIO_LABELS.get(suffix, suffix.replace("_", " ").title())
        scenarios[suffix] = {
            "label": label,
            "GWP": df[f"{METRIC_COLUMNS['GWP']}_{suffix}"].tolist() if f"{METRIC_COLUMNS['GWP']}_{suffix}" in df.columns else [],
            "Largest_Training_Run": df[f"{METRIC_COLUMNS['Largest_Training_Run']}_{suffix}"].tolist() if f"{METRIC_COLUMNS['Largest_Training_Run']}_{suffix}" in df.columns else [],
            "Goods_Automation": df[f"{METRIC_COLUMNS['Goods_Automation']}_{suffix}"].tolist() if f"{METRIC_COLUMNS['Goods_Automation']}_{suffix}" in df.columns else [],
            "RND_Automation": df[f"{METRIC_COLUMNS['RND_Automation']}_{suffix}"].tolist() if f"{METRIC_COLUMNS['RND_Automation']}_{suffix}" in df.columns else [],
            "Unemployment_Rate": df[f"{METRIC_COLUMNS['Unemployment_Rate']}_{suffix}"].tolist() if f"{METRIC_COLUMNS['Unemployment_Rate']}_{suffix}" in df.columns else [],
        }
    return scenarios

def parse_single_scenario_df(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    expected_cols = ["Year", "GWP", "Largest_Training_Run", "Goods_Automation", "RND_Automation", "Unemployment_Rate"]
    if not all(col in df.columns for col in expected_cols):
        return None
    return {
        "GWP": df["GWP"].tolist(),
        "Largest_Training_Run": df["Largest_Training_Run"].tolist(),
        "Goods_Automation": df["Goods_Automation"].tolist(),
        "RND_Automation": df["RND_Automation"].tolist(),
        "Unemployment_Rate": df["Unemployment_Rate"].tolist(),
    }

def try_run_core_cli(title: str, overrides: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    params = dict(BASELINE_PARAMS)
    params.update(overrides)
    params["title"] = title
    params.pop("color", None)
    model = SimulateTakeOff(**params)
    model.run_simulation()

    _YEAR_SHIFT = 3
    if getattr(model, 't_cap', None) is not None:
        idx_cap = min(model.time_to_index(model.t_cap), model.t_idx)
        years = model.timesteps[:idx_cap]
        gwp_data = model.gwp[:idx_cap]
        training_run_data = model.biggest_training_run[:idx_cap]
        goods_automation = model.frac_tasks_automated_goods[:idx_cap] * 100
        rnd_automation = model.frac_tasks_automated_rnd[:idx_cap] * 100
        unemployment_rate = model.U[:idx_cap] / (model.labour[:idx_cap] + model.U[:idx_cap]) * 100 if model.unemployment_enabled else []
    else:
        years = model.timesteps
        gwp_data = model.gwp
        training_run_data = model.biggest_training_run
        goods_automation = model.frac_tasks_automated_goods * 100
        rnd_automation = model.frac_tasks_automated_rnd * 100
        unemployment_rate = model.U / (model.labour + model.U) * 100 if model.unemployment_enabled else []

    scenario = {
        "label": title,
        "GWP": gwp_data.tolist(),
        "Largest_Training_Run": [f"{val:.2e}" for val in training_run_data],
        "Goods_Automation": goods_automation.tolist(),
        "RND_Automation": rnd_automation.tolist(),
        "Unemployment_Rate": unemployment_rate.tolist() if len(unemployment_rate) > 0 else [],
    }
    return scenario

# ------------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------------
@app.before_request
def _touch_and_prune():
    _prune_sessions()

@app.get("/api/health")
def health():
    sid = _get_or_create_sid()
    resp = make_response(jsonify({"status": "ok"}))
    return _with_cookie(resp, sid)

@app.get("/api/overlay_data")
def get_overlay_data():
    sid = _get_or_create_sid()
    store = _get_store(sid)
    try:
        df = load_overlay_dataframe()
        years = df["Year"].tolist() if "Year" in df.columns else []
        scenarios = dataframe_to_scenarios(df)

        baseline_key = "race" if "race" in scenarios else (next(iter(scenarios.keys())) if scenarios else None)
        for suffix in KNOWN_SUFFIXES:
            if suffix not in scenarios:
                label = DEFAULT_SCENARIO_LABELS.get(suffix, suffix.title())
                if baseline_key is not None:
                    base = scenarios[baseline_key]
                    scenarios[suffix] = {
                        "label": label,
                        "GWP": list(base.get("GWP", [])),
                        "Largest_Training_Run": list(base.get("Largest_Training_Run", [])),
                        "Goods_Automation": list(base.get("Goods_Automation", [])),
                        "RND_Automation": list(base.get("RND_Automation", [])),
                        "Unemployment_Rate": list(base.get("Unemployment_Rate", [])),
                    }
                else:
                    scenarios[suffix] = {"label": label, "GWP": [], "Largest_Training_Run": [], "Goods_Automation": [], "RND_Automation": [], "Unemployment_Rate": []}

        scenario_parameters = {key: SCENARIO_PARAM_DEFAULTS.get(key, {}) for key in KNOWN_SUFFIXES}

        payload = {
            "years": years,
            "scenarios": scenarios,
            "user_scenarios": store["user_scenarios"],
            "scenario_parameters": scenario_parameters,
            "user_parameters": store["user_parameters"],
        }
        resp = make_response(jsonify(payload))
        return _with_cookie(resp, sid)
    except Exception as exc:
        resp = make_response(jsonify({"error": str(exc)}), 500)
        return _with_cookie(resp, sid)

@app.post("/api/upload_model")
def upload_model():
    sid = _get_or_create_sid()
    store = _get_store(sid)
    content_type = request.headers.get("Content-Type", "")

    try:
        if content_type.startswith("application/json"):
            model_data = request.get_json(force=True, silent=False) or {}
        else:
            if "file" not in request.files:
                resp = make_response(jsonify({"error": "Missing file 'file' in upload"}), 400)
                return _with_cookie(resp, sid)
            file = request.files["file"]
            if not file.filename.lower().endswith(".json"):
                resp = make_response(jsonify({"error": "Only .json files are accepted"}), 400)
                return _with_cookie(resp, sid)
            model_data = json.loads(file.read().decode("utf-8"))
    except Exception as exc:
        resp = make_response(jsonify({"error": f"Invalid JSON: {exc}"}), 400)
        return _with_cookie(resp, sid)

    title = str(model_data.get("title") or model_data.get("name") or "Custom Scenario").strip() or "Custom Scenario"
    model_id = str(uuid.uuid4())

    # Do NOT persist to disk. Fully ephemeral.
    store["pending_models"][model_id] = {"id": model_id, "title": title, "params": model_data}

    resp = make_response(jsonify({"status": "ok", "id": model_id, "title": title}))
    return _with_cookie(resp, sid)

@app.post("/api/run_model")
def run_model():
    sid = _get_or_create_sid()
    store = _get_store(sid)
    payload = request.get_json(silent=True) or {}
    model_id = payload.get("id")

    if model_id and model_id in store["pending_models"]:
        title = store["pending_models"][model_id]["title"]
        params = store["pending_models"][model_id]["params"]
    else:
        params = payload.get("params") or payload
        title = str(params.get("title") or "Custom Scenario").strip() or "Custom Scenario"

    extracted_params: Dict[str, float] = {}
    for key in [
        "full_automation_requirements_training", "full_automation_requirements_runtime",
        "flop_gap_training", "flop_gap_runtime", "hardware_returns", "software_returns", "gamma_data"
    ]:
        try:
            extracted_params[key] = float(params.get(key))
        except (TypeError, ValueError):
            pass

    try:
        scenario = try_run_core_cli(title, extracted_params)
    except Exception as e:
        resp = make_response(jsonify({"error": f"Model execution failed: {str(e)}"}), 500)
        return _with_cookie(resp, sid)

    if not scenario:
        resp = make_response(jsonify({"error": "Failed to run model and generate scenario data"}), 500)
        return _with_cookie(resp, sid)

    store["user_scenarios"][title] = scenario
    store["user_parameters"][title] = extracted_params

    resp = make_response(jsonify({
        "status": "ok",
        "title": title,
        "scenario": scenario,
        "parameters": extracted_params
    }))
    return _with_cookie(resp, sid)

@app.get("/api/user_scenarios")
def get_user_scenarios():
    sid = _get_or_create_sid()
    store = _get_store(sid)
    resp = make_response(jsonify({
        "user_scenarios": store["user_scenarios"],
        "user_parameters": store["user_parameters"]
    }))
    return _with_cookie(resp, sid)

@app.delete("/api/session")
def end_session():
    # Client can call this to end session explicitly. Server forgets data immediately.
    sid = request.cookies.get(SESSION_COOKIE_NAME)
    if sid:
        SESSION_STORES.pop(sid, None)
        SESSION_LAST_SEEN.pop(sid, None)
    resp = make_response(jsonify({"status": "cleared"}))
    # Expire cookie on client side
    resp.delete_cookie(SESSION_COOKIE_NAME)
    return resp
