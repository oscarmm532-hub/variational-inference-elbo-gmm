import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from data_gen import covariance_ellipse_points, generate_gmm_dataset
from vb_gmm import fit_em_gmm, fit_vb_gmm

st.set_page_config(
    page_title="Variational Inference (ELBO) vs. EM GMM Lab",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Variational Inference (VB-GMM & ELBO) vs. Classic EM")
st.markdown(
    "From-scratch **Mean-Field Variational Inference (CAVI)** for Bayesian Gaussian Mixture Models"
    " built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, showing"
    " **ELBO convergence** and **automatic component pruning** when $K_{\\text{init}} > K_{\\text{true}}$."
)

with st.sidebar:
  st.header("Variational GMM Controls")
  k_true = st.slider("True Clusters (K_true)", 2, 5, 3, 1)
  k_init = st.slider("Model Capacity (K_init)", 3, 12, 8, 1)
  alpha_0 = st.slider("Dirichlet Prior (α₀)", 0.05, 2.00, 0.20, 0.05)
  cluster_spread = st.slider("Cluster Spread / Overlap", 0.35, 1.35, 0.65, 0.05)
  n_samples = st.slider("Dataset Samples (N)", 180, 600, 360, 30)
  max_iter = st.slider("CAVI / EM Iterations", 15, 100, 55, 5)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

X, y_true = generate_gmm_dataset(
    n_samples=n_samples,
    k_true=k_true,
    cluster_spread=cluster_spread,
    seed=int(seed),
)

vb = fit_vb_gmm(
    X,
    n_components=k_init,
    alpha_0=alpha_0,
    max_iter=max_iter,
    seed=int(seed),
)
em = fit_em_gmm(
    X,
    n_components=k_init,
    max_iter=max_iter,
    seed=int(seed),
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("True Clusters", f"{k_true}")
m2.metric("VB-GMM Active (π ≥ 3%)", f"{vb['active_components']} / {k_init}", delta=f"{vb['active_components'] - k_true:+d} vs true")
m3.metric("EM Active (π ≥ 3%)", f"{em['active_components']} / {k_init}", delta=f"{em['active_components'] - k_true:+d} vs true")
m4.metric("Final ELBO", f"{vb['elbo_history'][-1]:.1f}", delta=f"{vb['runtime_ms']:.1f} ms")

palette = plt.cm.tab10(np.linspace(0, 1, max(k_init, 10)))
col_vb, col_em = st.columns(2)

with col_vb:
  st.subheader("1. Bayesian VB-GMM (Automatic Pruning)")
  fig1, ax1 = plt.subplots(figsize=(5.8, 4.3), dpi=120)
  ax1.scatter(X[:, 0], X[:, 1], c=[palette[l % 10] for l in vb["labels"]], s=18, alpha=0.62, edgecolor="none")
  for j in range(k_init):
    if vb["weights"][j] >= 0.03:
      ex, ey = covariance_ellipse_points(vb["means"][j], vb["covs"][j], n_std=2.0)
      ax1.plot(ex, ey, color=palette[j % 10], linewidth=2.2)
      ax1.scatter([vb["means"][j, 0]], [vb["means"][j, 1]], color="#111827", marker="x", s=55, linewidths=1.8)
  ax1.set_title(f"VB-GMM: {vb['active_components']} Active Components (α₀={alpha_0})", fontsize=9.8, fontweight="bold")
  ax1.set_xlabel("x₁")
  ax1.set_ylabel("x₂")
  ax1.grid(True, linestyle="--", alpha=0.32)
  fig1.subplots_adjust(left=0.11, right=0.96, top=0.90, bottom=0.12)
  st.pyplot(fig1)
  plt.close(fig1)

with col_em:
  st.subheader("2. Classic EM (Maximum Likelihood)")
  fig2, ax2 = plt.subplots(figsize=(5.8, 4.3), dpi=120)
  ax2.scatter(X[:, 0], X[:, 1], c=[palette[l % 10] for l in em["labels"]], s=18, alpha=0.62, edgecolor="none")
  for j in range(k_init):
    if em["weights"][j] >= 0.03:
      ex, ey = covariance_ellipse_points(em["means"][j], em["covs"][j], n_std=2.0)
      ax2.plot(ex, ey, color=palette[j % 10], linewidth=2.2)
      ax2.scatter([em["means"][j, 0]], [em["means"][j, 1]], color="#111827", marker="x", s=55, linewidths=1.8)
  ax2.set_title(f"EM Baseline: {em['active_components']} Active Components", fontsize=9.8, fontweight="bold")
  ax2.set_xlabel("x₁")
  ax2.set_ylabel("x₂")
  ax2.grid(True, linestyle="--", alpha=0.32)
  fig2.subplots_adjust(left=0.11, right=0.96, top=0.90, bottom=0.12)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. ELBO Convergence & Effective Component Weights (π_k)")
fig3, (ax_elbo, ax_w) = plt.subplots(1, 2, figsize=(11.6, 3.5), dpi=120)

iters = np.arange(1, len(vb["elbo_history"]) + 1)
ax_elbo.plot(iters, vb["elbo_history"], color="#2563eb", linewidth=2.1, label="VB-GMM ELBO")
ax_elbo.set_xlabel("CAVI Iteration")
ax_elbo.set_ylabel("ELBO")
ax_elbo.set_title("Evidence Lower Bound (ELBO) Trajectory", fontsize=9.8, fontweight="bold")
ax_elbo.legend(fontsize=8.0, loc="lower right")
ax_elbo.grid(True, linestyle="--", alpha=0.35)

x_idx = np.arange(k_init)
width = 0.38
vb_w_sorted = np.sort(vb["weights"])[::-1]
em_w_sorted = np.sort(em["weights"])[::-1]
ax_w.bar(x_idx - width / 2, vb_w_sorted, width=width, color="#2563eb", label="VB-GMM Weights")
ax_w.bar(x_idx + width / 2, em_w_sorted, width=width, color="#f59e0b", label="EM Weights")
ax_w.axhline(0.03, color="#dc2626", linestyle="--", linewidth=1.2, label="Prune Threshold (3%)")
ax_w.set_xticks(x_idx)
ax_w.set_xticklabels([f"C{i + 1}" for i in range(k_init)], fontsize=8.0)
ax_w.set_ylabel("Effective Weight π_k")
ax_w.set_title("Sorted Component Weights (VB Pruning vs. EM)", fontsize=9.8, fontweight="bold")
ax_w.legend(fontsize=7.6, loc="upper right")
ax_w.grid(True, axis="y", linestyle="--", alpha=0.35)

fig3.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.16, wspace=0.22)
st.pyplot(fig3)
plt.close(fig3)

summary_df = pd.DataFrame([
    {
        "Method": "VB-GMM (Mean-Field CAVI)",
        "Initial K": k_init,
        "Active K (π ≥ 3%)": vb["active_components"],
        "Final Objective": f"ELBO = {vb['elbo_history'][-1]:.2f}",
        "Runtime (ms)": round(vb["runtime_ms"], 2),
    },
    {
        "Method": "Classic EM (MLE)",
        "Initial K": k_init,
        "Active K (π ≥ 3%)": em["active_components"],
        "Final Objective": f"Log-Lik = {em['ll_history'][-1]:.2f}",
        "Runtime (ms)": round(em["runtime_ms"], 2),
    },
])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
