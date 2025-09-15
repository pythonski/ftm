import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import json
import uuid
from typing import Dict, Any, Optional
from pathlib import Path

from flask import Flask, jsonify, request  # type: ignore
from flask_cors import CORS  # type: ignore
import pandas as pd  # type: ignore
import numpy as np

from ftm.core.model import SimulateTakeOff


app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Resolve paths inside the container or local dev
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_CSV_PATH = os.environ.get(
    "FTM_OVERLAY_CSV",
    os.path.join(REPO_ROOT, "overlay_plots", "combined_overlay_data.csv"),
)
UPLOAD_DIR = os.environ.get("FTM_UPLOAD_DIR", os.path.join(REPO_ROOT, "uploads"))
BASELINE_JSON_PATH = os.path.join(REPO_ROOT, "scenarios", "baseline.json")

# In-memory stores for simplicity
PENDING_MODELS: Dict[str, Dict[str, Any]] = {}
USER_SCENARIOS: Dict[str, Dict[str, Any]] = {}
USER_SCENARIOS_META: Dict[str, Dict[str, Any]] = {}

DEFAULT_SCENARIO_LABELS = {
    "plateau": "Plateau",
    "big_ai": "Big AI",
    "race": "Race",
    "take_off": "Take-Off",
}

# Defaults for sliders (from scenario JSONs)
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


def ensure_upload_dir() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)


def load_overlay_dataframe() -> pd.DataFrame:
    if not os.path.exists(DATA_CSV_PATH):
        raise FileNotFoundError(f"Overlay CSV not found at {DATA_CSV_PATH}")
    df = pd.read_csv(DATA_CSV_PATH)
    return df


def dataframe_to_scenarios(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    scenarios: Dict[str, Dict[str, Any]] = {}

    # Use known suffixes; include scenario if any metric column for the suffix exists
    for suffix in KNOWN_SUFFIXES:
        has_any = any((f"{metric}_{suffix}" in df.columns) for metric in METRIC_COLUMNS.values())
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


def find_latest_csv(search_dir: Path, within_seconds: int = 180) -> Optional[Path]:
    """Find the most recently modified CSV in search_dir within the last within_seconds."""
    import time
    if not search_dir.exists():
        return None
    
    latest_path = None
    latest_time = 0.0
    current_time = time.time()
    
    try:
        for csv_file in search_dir.glob("**/*.csv"):
            try:
                mtime = csv_file.stat().st_mtime
                if (current_time - mtime <= within_seconds) and (mtime > latest_time):
                    latest_time = mtime
                    latest_path = csv_file
            except Exception:
                continue
    except Exception:
        pass
    return latest_path


def parse_single_scenario_df(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Parse a dataframe that contains a single scenario (no suffix columns)."""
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
    """Run the simulation directly in-process and return the scenario data."""
    params = dict(BASELINE_PARAMS)
    params.update(overrides)
    params["title"] = title

    # Remove non-model parameters before instantiation
    params.pop("color", None)

    # Instantiate and run model
    model = SimulateTakeOff(**params)
    model.run_simulation()

    # Extract data (logic mirrored from cli.py)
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

    data = {
        'Year': (years + _YEAR_SHIFT).tolist(),
        'GWP': gwp_data.tolist(),
        'Largest_Training_Run': [f"{val:.2e}" for val in training_run_data],
        'Goods_Automation': goods_automation.tolist(),
        'RND_Automation': rnd_automation.tolist(),
    }
    if model.unemployment_enabled and len(unemployment_rate) > 0:
        data['Unemployment_Rate'] = unemployment_rate.tolist()

    # Format into scenario dictionary
    scenario = {
        "label": title,
        "GWP": data["GWP"],
        "Largest_Training_Run": data["Largest_Training_Run"],
        "Goods_Automation": data["Goods_Automation"],
        "RND_Automation": data["RND_Automation"],
        "Unemployment_Rate": data.get("Unemployment_Rate", []),
    }
    return scenario


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/overlay_data")
def get_overlay_data():
    try:
        df = load_overlay_dataframe()
        years = df["Year"].tolist() if "Year" in df.columns else []
        scenarios = dataframe_to_scenarios(df)

        # Ensure all four scenarios are present; fill missing ones by copying a baseline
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

        # Build parameter metadata for base scenarios
        scenario_parameters = {key: SCENARIO_PARAM_DEFAULTS.get(key, {}) for key in KNOWN_SUFFIXES}

        return jsonify({
            "years": years,
            "scenarios": scenarios,
            "user_scenarios": USER_SCENARIOS,
            "scenario_parameters": scenario_parameters,
            "user_parameters": {k: v.get("parameters", {}) for k, v in USER_SCENARIOS_META.items()},
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/upload_model")
def upload_model():
    ensure_upload_dir()
    content_type = request.headers.get("Content-Type", "")

    model_data: Dict[str, Any]
    try:
        if content_type.startswith("application/json"):
            model_data = request.get_json(force=True, silent=False) or {}
        else:
            if "file" not in request.files:
                return jsonify({"error": "Missing file 'file' in upload"}), 400
            file = request.files["file"]
            if not file.filename.lower().endswith(".json"):
                return jsonify({"error": "Only .json files are accepted"}), 400
            model_data = json.loads(file.read().decode("utf-8"))
    except Exception as exc:
        return jsonify({"error": f"Invalid JSON: {exc}"}), 400

    title = str(model_data.get("title") or model_data.get("name") or "Custom Scenario").strip()
    if not title:
        title = "Custom Scenario"
    model_id = str(uuid.uuid4())

    try:
        with open(os.path.join(UPLOAD_DIR, f"{model_id}.json"), "w", encoding="utf-8") as f:
            json.dump(model_data, f)
    except Exception:
        pass

    PENDING_MODELS[model_id] = {"id": model_id, "title": title, "params": model_data}

    return jsonify({"status": "ok", "id": model_id, "title": title})


@app.post("/api/run_model")
def run_model():
    payload = request.get_json(silent=True) or {}
    model_id = payload.get("id")

    params: Dict[str, Any]
    title: str

    if model_id and model_id in PENDING_MODELS:
        title = PENDING_MODELS[model_id]["title"]
        params = PENDING_MODELS[model_id]["params"]
    else:
        params = payload.get("params") or payload
        title = str(params.get("title") or "Custom Scenario").strip() or "Custom Scenario"

    # Extract relevant parameters for sliders
    extracted_params: Dict[str, float] = {}
    param_keys = [
        "full_automation_requirements_training", "full_automation_requirements_runtime",
        "flop_gap_training", "flop_gap_runtime", "hardware_returns", "software_returns", "gamma_data"
    ]
    for key in param_keys:
        try:
            extracted_params[key] = float(params.get(key))
        except (TypeError, ValueError):
            pass

    # Run the real model via CLI with Big AI defaults + overrides and parse combined overlay CSV
    try:
        scenario = try_run_core_cli(title, extracted_params)
    except Exception as e:
        return jsonify({"error": f"Model execution failed: {str(e)}"}), 500

    if not scenario:
        return jsonify({"error": "Failed to run model and generate scenario data"}), 500

    USER_SCENARIOS[title] = scenario
    USER_SCENARIOS_META[title] = {"parameters": extracted_params}

    return jsonify({"status": "ok", "title": title, "scenario": scenario, "parameters": extracted_params})


@app.get("/api/user_scenarios")
def get_user_scenarios():
    return jsonify({
        "user_scenarios": USER_SCENARIOS, 
        "user_parameters": {k: v.get("parameters", {}) for k, v in USER_SCENARIOS_META.items()}
    })


if __name__ == "__main__":
    ensure_upload_dir()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port)
