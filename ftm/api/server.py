import os
import json
import uuid
from typing import Dict, Any

from flask import Flask, jsonify, request  # type: ignore
from flask_cors import CORS  # type: ignore
import pandas as pd  # type: ignore


app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Resolve paths inside the container or local dev
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_CSV_PATH = os.environ.get(
    "FTM_OVERLAY_CSV",
    os.path.join(REPO_ROOT, "overlay_plots", "combined_overlay_data.csv"),
)
UPLOAD_DIR = os.environ.get("FTM_UPLOAD_DIR", os.path.join(REPO_ROOT, "uploads"))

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


def generate_user_scenario_from_params(title: str, params: Dict[str, Any]) -> Dict[str, Any]:
    df = load_overlay_dataframe()

    base_suffix = "plateau"
    scenarios = dataframe_to_scenarios(df)
    if base_suffix not in scenarios and len(scenarios) > 0:
        base_suffix = next(iter(scenarios.keys()))

    gwp_scale = float(params.get("gwp_scale", 1.02))
    ltr_scale = float(params.get("ltr_scale", 1.10))
    goods_auto_offset = float(params.get("goods_auto_offset", 0.5))
    rnd_auto_offset = float(params.get("rnd_auto_offset", 0.5))
    unemployment_offset = float(params.get("unemployment_offset", 0.2))

    def safe_list(key: str) -> list:
        return scenarios.get(base_suffix, {}).get(key, [])

    generated = {
        "label": title,
        "GWP": [v * gwp_scale for v in safe_list("GWP")],
        "Largest_Training_Run": [v * ltr_scale for v in safe_list("Largest_Training_Run")],
        "Goods_Automation": [v + goods_auto_offset for v in safe_list("Goods_Automation")],
        "RND_Automation": [v + rnd_auto_offset for v in safe_list("RND_Automation")],
        "Unemployment_Rate": [v + unemployment_offset for v in safe_list("Unemployment_Rate")],
    }
    return generated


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

    scenario = generate_user_scenario_from_params(title, params)
    USER_SCENARIOS[title] = scenario

    # Extract relevant parameters for sliders
    extracted_params = {}
    param_keys = [
        "full_automation_requirements_training", "full_automation_requirements_runtime",
        "flop_gap_training", "flop_gap_runtime", "hardware_returns", "software_returns", "gamma_data"
    ]
    for key in param_keys:
        try:
            extracted_params[key] = float(params.get(key))
        except (TypeError, ValueError):
            pass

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
