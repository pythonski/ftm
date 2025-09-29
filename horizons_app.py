# streamlit run ah_shape.py
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from scipy.special import betainc, beta as BetaFunc  # regularized incomplete beta I_x(a,b); BetaFunc = Beta function

st.set_page_config(page_title="A(H) shape explorer", layout="centered")
st.title("Shape of A(H) with Beta CDF on normalized log-horizon")

st.markdown(
    "We place a Beta distribution on the normalized log-horizon "
    "u(H) = log2(H/H_today) / log2(H_100/H_today) clipped to [0,1]. "
    "Then A(H) = A_today + (1 - A_today) * I_u(a,b), where "
    "a = 1 + u_mode * (kappa - 2), b = 1 + (1 - u_mode) * (kappa - 2)."
)

# -------------------------
# Controls
# -------------------------
col = st.columns(2)

H_today = col[0].number_input(
    "H_today [minutes]",
    min_value=1.0,
    max_value=1e12,
    value=137.0,
    step=1.0
)

# Default H_100 set to 52,560,000 minutes
default_H_100 = 52_560_000.0
H_100 = col[1].number_input(
    "H_100 [minutes] (full automation)",
    min_value=H_today + 1.0,
    max_value=1e12,
    value=default_H_100,
    step=1.0
)

A_today = st.slider(
    "A_today (share already automated)",
    min_value=0.0, max_value=0.5, value=0.04, step=0.001
)

# Mode and kappa
# Constrain H_mode to [H_today, H_100]; default 10,080 minutes (7 days)
default_H_mode = float(np.clip(10080.0, H_today, H_100))
H_mode = st.slider(
    "H_mode [minutes] for task requirement mode",
    min_value=float(H_today),
    max_value=float(H_100),
    value=default_H_mode,
    step=1.0
)
kappa = st.slider(
    "kappa (concentration, > 2 gives thinner tails)",
    min_value=2.01, max_value=50.0, value=8.0, step=0.01
)

# -------------------------
# Mapping
# -------------------------
def A_of_H_beta(H, H_today, H_100, A_today, H_mode, kappa):
    # Normalize to u in [0,1] on base-2 log scale
    Z = np.log2(H_100 / H_today)
    if Z <= 0:
        return np.full_like(H, np.nan), (np.nan, np.nan)
    u = np.clip(np.log2(H / H_today) / Z, 0.0, 1.0)

    # Mode location in u
    u_mode = np.clip(np.log2(H_mode / H_today) / Z, 1e-6, 1 - 1e-6)

    # Shape parameters from mode and concentration
    a = 1.0 + u_mode * (kappa - 2.0)
    b = 1.0 + (1.0 - u_mode) * (kappa - 2.0)

    # Regularized incomplete beta for the CDF
    Iu = betainc(a, b, u)  # returns I_u(a,b)
    A = A_today + (1.0 - A_today) * Iu
    return A, (a, b, u_mode)

# H grid for plotting
H_min = max(1.0, H_today / 8.0)
H_max = max(H_100, H_today * 2.0)
H_grid_log = np.logspace(np.log10(H_min), np.log10(H_max), 800)

A_vals_log, (a, b, u_mode) = A_of_H_beta(H_grid_log, H_today, H_100, A_today, H_mode, kappa)

# -------------------------
# Plot 1: A(H) with log x axis
# -------------------------
st.subheader("A(H) with log x axis")
fig1, ax1 = plt.subplots()
ax1.plot(H_grid_log, 100.0 * A_vals_log, linewidth=2)

# Mark anchors
ax1.axvline(H_today, linestyle="--", alpha=0.7)
ax1.text(H_today, 2, "H_today", rotation=90, va="bottom", ha="right")
ax1.axvline(H_mode, linestyle=":", alpha=0.7)
ax1.text(H_mode, 2, "H_mode", rotation=90, va="bottom", ha="right")
ax1.axvline(H_100, linestyle="--", alpha=0.7)
ax1.text(H_100, 98, "H_100", rotation=90, va="top", ha="right")

ax1.set_xscale("log")
ax1.set_ylim(0, 100)
ax1.set_xlabel("Horizon H in minutes (log scale)")
ax1.set_ylabel("Automated share A(H) in percent")
ax1.grid(True, which="both", ls=":")
st.pyplot(fig1, clear_figure=True)

# -------------------------
# Task density per log2-H bin: dA/dy with y = log2 H
# -------------------------
st.subheader("Task density per log2-H bin (log H)")
Z = np.log2(H_100 / H_today)
u_vals = np.clip(np.log2(H_grid_log / H_today) / Z, 0.0, 1.0)
pdf_logH = (1.0 - A_today) * (u_vals**(a - 1.0) * (1.0 - u_vals)**(b - 1.0)) / (BetaFunc(a, b) * Z)

fig2, ax2 = plt.subplots()
ax2.plot(H_grid_log, pdf_logH, linewidth=2)
ax2.set_xscale("log")
ax2.set_xlabel("Horizon H in minutes (log scale)")
ax2.set_ylabel("Task density per log2-H bin, dA/dy")
ax2.grid(True, which="both", ls=":")
st.pyplot(fig2, clear_figure=True)
