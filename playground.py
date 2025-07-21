import streamlit as st
import json
import inspect
import os
import io
import numpy as np
import matplotlib.pyplot as plt
from ftm.core.model import SimulateTakeOff

# -----------------------------------------------------------------------------
# Utility – load default parameters (updated_baseline.json sits next to this file)
# -----------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_JSON = os.path.join(_THIS_DIR, "updated_baseline.json")

with open(_DEFAULT_JSON, "r") as f:
    _DEFAULT_PARAMS = json.load(f)

# Introspect SimulateTakeOff signature to keep parameter order consistent
_SIG = inspect.signature(SimulateTakeOff.__init__)
_PARAM_NAMES = [p for p in _SIG.parameters if p != "self"]

# -----------------------------------------------------------------------------
# Sidebar – parameter input helpers
# -----------------------------------------------------------------------------

def _sidebar_input(name: str, value):
    """Return a Streamlit widget appropriate for *value* and return the user input."""

    # Boolean – checkbox
    if isinstance(value, bool):
        return st.sidebar.checkbox(name, value)

    # Strings (e.g. allocation_rule)
    if isinstance(value, str):
        return st.sidebar.text_input(name, value)

    # Numeric parameters ------------------------------------------------------
    # Fractions (0–1) → slider
    if isinstance(value, (int, float)) and 0.0 <= value <= 1.0:
        return st.sidebar.slider(name, 0.0, 1.0, float(value), step=0.001)

    # Substitution elasticities often in -1..1 → slider too
    if isinstance(value, (int, float)) and -1.0 <= value <= 1.0:
        return st.sidebar.slider(name, -1.0, 1.0, float(value), step=0.01)

    # Generic numeric input (supports scientific notation)
    return st.sidebar.number_input(name, value=float(value) if isinstance(value, (int, float)) else value,
                                   format="%.5e")

# -----------------------------------------------------------------------------
# Load parameters: defaults + uploaded overrides
# -----------------------------------------------------------------------------
params = _DEFAULT_PARAMS.copy()

st.sidebar.header("Parameters")

uploaded_json = st.sidebar.file_uploader("Upload parameter JSON", type=["json"])
if uploaded_json is not None:
    try:
        uploaded_params = json.load(uploaded_json)
        params.update(uploaded_params)
        st.sidebar.success("Parameters loaded from JSON.")
    except Exception as e:
        st.sidebar.error(f"Failed to parse JSON: {e}")

st.sidebar.markdown("---")

# Build widgets for every parameter in the SimulateTakeOff signature
user_params = {}
for key in _PARAM_NAMES:
    default_val = params.get(key, _SIG.parameters[key].default)
    # Skip *args we really don't want to expose (e.g. t_start etc.) if default is inspect._empty
    if default_val is inspect._empty:
        continue
    val = _sidebar_input(key, default_val)
    # Preserve integer type for parameters whose default is int (and not bool)
    if isinstance(default_val, int) and not isinstance(default_val, bool):
        try:
            val = int(val)
        except Exception:
            # Fallback to original if conversion fails
            pass
    user_params[key] = val

# Download current parameters
st.sidebar.markdown("---")
param_json_str = json.dumps(user_params, indent=2)
st.sidebar.download_button("Download current parameters", data=param_json_str, file_name="params.json")

# -----------------------------------------------------------------------------
# Main panel – run simulation & display plots
# -----------------------------------------------------------------------------
st.title("FTM Simulation Playground")

if "model" not in st.session_state:
    st.session_state.model = None

if st.button("Run simulation"):
    # Construct and run model
    try:
        model = SimulateTakeOff(**user_params)
        model.run_simulation()
        st.session_state.model = model
    except Exception as e:
        st.exception(e)

model = st.session_state.model
if model is not None:
    st.success("Simulation finished!")

    # Helper to display a matplotlib figure and then close it to free memory
    def _show_fig():
        st.pyplot(plt.gcf())
        plt.close()

    # 1) GWP (level)
    model.plot("gwp", year_shift=3)
    _show_fig()

    # 2) GWP growth
    model.plot("gwp", plot_growth=True, year_shift=3)
    _show_fig()

    # 3) Largest training run
    model.plot("biggest_training_run", year_shift=3)
    _show_fig()

    # 4) Largest training run growth
    model.plot("biggest_training_run", plot_growth=True, year_shift=3)
    _show_fig()

    # 5) Automation percent (Goods & R&D) – bespoke plot
    plt.figure(figsize=(10, 6), dpi=80)
    x = model.timesteps
    plt.plot(x, model.frac_tasks_automated_goods * 100, label="Goods", color="blue")
    plt.plot(x, model.frac_tasks_automated_rnd * 100, label="R&D", color="orange")
    plt.ylabel("Tasks automated [%]")
    plt.ylim(0, 100)
    model._plot_vlines()
    plt.legend()
    plt.title("Automation percentage over time")
    _show_fig()

    # 6) Fraction paths overlay
    model.plot_fraction_paths_overlay()
    _show_fig()

    st.info("Re-tune parameters in the sidebar and press 'Run simulation' again to update the plots.") 