# Variational Inference (VB-GMM & ELBO) vs. Classic EM

A from-scratch **Mean-Field Variational Inference (CAVI)** workstation for **Bayesian Gaussian Mixture Models (VB-GMM)** built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, optimizing the **Evidence Lower Bound (ELBO)** and comparing **automatic component pruning** directly against classic **EM (Maximum Likelihood)** without external scientific dependencies.

🚀 **Live Demo:** [Try the VB-GMM & ELBO Lab Here](https://oscar-vb-gmm-elbo.streamlit.app/)

## Modular Variational Inference Architecture
```mermaid
flowchart LR
    A["Synthetic 2D Mixture<br/>K_true Anisotropic Clusters"] --> B["VB-GMM (CAVI)<br/>Dirichlet + Normal-Wishart"]
    A --> C["Classic EM (MLE)<br/>Unregularized Baseline"]
    B --> D["ELBO Tracking<br/>Expected Log-Likelihood - KL"]
    B --> E["Automatic Pruning<br/>Effective Weights π_k ≥ 3%"]
    C --> F["Model Comparison<br/>Active K • 2σ Ellipses"]
    E --> F
```

## Project Structure
* `src/vb_gmm.py` — Implements **Mean-Field Variational Inference (CAVI)** for 2D GMMs (`fit_vb_gmm`) with custom vectorized digamma and log-Dirichlet helpers in pure NumPy, **ELBO** computation per iteration, and classic **EM** (`fit_em_gmm`) as a baseline.
* `src/data_gen.py` — Generates synthetic 2D anisotropic Gaussian mixtures with configurable cluster count ($K_{\text{true}}$) and spread, plus $2\sigma$ covariance ellipse coordinate extraction.
* `app.py` — Interactive Streamlit workstation with controls for true clusters ($K_{\text{true}}$), model capacity ($K_{\text{init}}$), Dirichlet prior ($\alpha_0$), spread, sample count ($N$), and iterations, plotting **VB-GMM vs. EM** clusters, **ELBO** convergence, and sorted effective weights ($\pi_k$).
* `requirements.txt` — Lightweight project dependencies (`numpy`, `pandas`, `matplotlib`, `streamlit`).

## Key Technical Highlights
* **Automatic Component Pruning:** Uses a sparse Dirichlet prior ($\alpha_0$) over mixture weights so redundant components collapse below the 3% threshold when $K_{\text{init}} > K_{\text{true}}$.
* **Pure NumPy Special Functions:** Implements asymptotic vectorized digamma ($\psi$) and log-Dirichlet normalization via `math.lgamma` to eliminate heavy dependencies and ensure fast cloud deployment.
* **Quantitative Variational Diagnostics:** Tracks the **ELBO** trajectory alongside active component counts and runtime against the unregularized **EM** baseline.
<img width="925" height="398" alt="image" src="https://github.com/user-attachments/assets/86a72700-7778-434d-9bb7-39c6f21c1b83" />
