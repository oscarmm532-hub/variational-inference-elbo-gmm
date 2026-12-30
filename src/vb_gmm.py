import math
import time
import numpy as np


def _digamma_vec(x: np.ndarray) -> np.ndarray:
  """Aproximación asintótica de alta precisión para la función digamma ψ(x) en NumPy."""
  x = np.asarray(x, dtype=float)
  out = np.zeros_like(x)
  mask = x < 6.0
  x_work = x.copy()
  while np.any(mask):
    out[mask] -= 1.0 / np.maximum(x_work[mask], 1e-12)
    x_work[mask] += 1.0
    mask = x_work < 6.0
  inv_x = 1.0 / x_work
  inv_x2 = inv_x * inv_x
  out += (
      np.log(x_work)
      - 0.5 * inv_x
      - inv_x2 * (1.0 / 12.0 - inv_x2 * (1.0 / 120.0 - inv_x2 / 252.0))
  )
  return out


def _log_dirichlet_norm(alpha: np.ndarray) -> float:
  """Log-constante de normalización log C(α) de una distribución Dirichlet."""
  lgamma_sum = sum(math.lgamma(float(a)) for a in alpha)
  return float(math.lgamma(float(np.sum(alpha))) - lgamma_sum)


def _log_gauss_pdf(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
  """Log-densidad Gaussiana multivariada 2D."""
  d = X.shape[1]
  cov_reg = 0.5 * (cov + cov.T) + np.eye(d) * 1e-5
  sign, logdet = np.linalg.slogdet(cov_reg)
  if sign <= 0:
    cov_reg += np.eye(d) * 1e-3
    _, logdet = np.linalg.slogdet(cov_reg)
  inv_cov = np.linalg.inv(cov_reg)
  diff = X - mean[None, :]
  maha = np.sum((diff @ inv_cov) * diff, axis=1)
  return -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)


def _init_means(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
  """Inicialización tipo k-means++ simplificada para estabilidad."""
  n = len(X)
  centers = [X[int(rng.integers(0, n))]]
  for _ in range(1, k):
    dists = np.min(
        np.stack([np.sum((X - c[None, :]) ** 2, axis=1) for c in centers], axis=1),
        axis=1,
    )
    probs = dists / max(float(np.sum(dists)), 1e-12)
    idx = int(rng.choice(n, p=probs))
    centers.append(X[idx])
  return np.asarray(centers, dtype=float)


def fit_vb_gmm(
    X: np.ndarray,
    n_components: int = 8,
    alpha_0: float = 0.25,
    beta_0: float = 0.5,
    nu_0: float = 4.0,
    max_iter: int = 60,
    seed: int = 42,
) -> dict:
  """Mean-Field Variational Inference (CAVI) para GMM Bayesiano 2D (Normal-Wishart + Dirichlet)."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  n, d = X.shape
  k = n_components

  # Priors
  m_0 = np.mean(X, axis=0)
  data_cov = np.cov(X.T) + np.eye(d) * 1e-4
  W_0_inv = (nu_0 * np.diag(np.diag(data_cov))) * 0.6 + np.eye(d) * 1e-3
  W_0 = np.linalg.inv(W_0_inv)
  logdet_W0 = float(np.linalg.slogdet(W_0)[1])

  # Inicializar responsabilidades r_ik alrededor de centros k-means++
  init_m = _init_means(X, k, rng)
  d2 = np.stack([np.sum((X - init_m[j][None, :]) ** 2, axis=1) for j in range(k)], axis=1)
  d2 -= np.min(d2, axis=1, keepdims=True)
  r = np.exp(-0.5 * d2)
  r /= np.maximum(np.sum(r, axis=1, keepdims=True), 1e-12)

  elbo_history = []
  alpha = np.full(k, alpha_0, dtype=float)
  beta = np.full(k, beta_0, dtype=float)
  nu = np.full(k, nu_0, dtype=float)
  m = init_m.copy()
  W = np.repeat(W_0[None, :, :], k, axis=0)

  for _ in range(max_iter):
    # --- M-step variacional (CAVI update para q(π, μ, Λ)) ---
    Nk = np.sum(r, axis=0) + 1e-10
    xk = (r.T @ X) / Nk[:, None]

    alpha = alpha_0 + Nk
    beta = beta_0 + Nk
    nu = nu_0 + Nk
    m = (beta_0 * m_0[None, :] + Nk[:, None] * xk) / beta[:, None]

    W = np.zeros((k, d, d), dtype=float)
    logdet_W = np.zeros(k, dtype=float)
    for j in range(k):
      diff = X - xk[j][None, :]
      Sk = (diff.T * r[:, j][None, :]) @ diff / Nk[j]
      dm = (xk[j] - m_0)[:, None]
      Wk_inv = (
          W_0_inv
          + Nk[j] * Sk
          + (beta_0 * Nk[j] / (beta_0 + Nk[j])) * (dm @ dm.T)
      )
      Wk_inv = 0.5 * (Wk_inv + Wk_inv.T) + np.eye(d) * 1e-5
      W[j] = np.linalg.inv(Wk_inv)
      logdet_W[j] = float(np.linalg.slogdet(W[j])[1])

    # --- E-step variacional (actualización de responsabilidades q(Z)) ---
    E_log_pi = _digamma_vec(alpha) - _digamma_vec(np.array([np.sum(alpha)]))[0]
    E_log_det_Lambda = np.zeros(k, dtype=float)
    for j in range(k):
      psi_sum = float(np.sum(_digamma_vec(0.5 * (nu[j] + 1.0 - np.arange(1, d + 1)))))
      E_log_det_Lambda[j] = psi_sum + d * np.log(2.0) + logdet_W[j]

    log_rho = np.zeros((n, k), dtype=float)
    for j in range(k):
      diff = X - m[j][None, :]
      maha = np.sum((diff @ W[j]) * diff, axis=1)
      E_quad = d / beta[j] + nu[j] * maha
      log_rho[:, j] = E_log_pi[j] + 0.5 * E_log_det_Lambda[j] - 0.5 * d * np.log(2.0 * np.pi) - 0.5 * E_quad

    log_rho_shift = log_rho - np.max(log_rho, axis=1, keepdims=True)
    rho = np.exp(log_rho_shift)
    log_sum_rho = np.max(log_rho, axis=1) + np.log(np.maximum(np.sum(rho, axis=1), 1e-300))
    r = rho / np.maximum(np.sum(rho, axis=1, keepdims=True), 1e-300)

    # --- Cálculo del ELBO (Bishop 10.70-10.77 simplificado) ---
    E_log_pX = float(np.sum(r * (log_rho - E_log_pi[None, :])))
    E_log_pZ = float(np.sum(r * E_log_pi[None, :]))
    E_log_qZ = float(np.sum(r * np.log(np.maximum(r, 1e-300))))

    log_p_pi = _log_dirichlet_norm(np.full(k, alpha_0)) + float((alpha_0 - 1.0) * np.sum(E_log_pi))
    log_q_pi = _log_dirichlet_norm(alpha) + float(np.sum((alpha - 1.0) * E_log_pi))

    # Término Normal-Wishart KL aproximado
    kl_nw = 0.0
    for j in range(k):
      dm = m[j] - m_0
      tr_term = float(np.trace(W_0_inv @ W[j]))
      maha_0 = float(dm @ W[j] @ dm)
      kl_nw += 0.5 * (
          d * (beta_0 / beta[j] - np.log(beta_0 / beta[j]) - 1.0)
          + beta_0 * nu[j] * maha_0
          + nu[j] * (tr_term - d)
          + nu_0 * (logdet_W0 - logdet_W[j])
          - (nu[j] - nu_0) * (E_log_det_Lambda[j] - d * np.log(2.0) - logdet_W[j])
      )

    elbo = E_log_pX + E_log_pZ - E_log_qZ + (log_p_pi - log_q_pi) - kl_nw
    elbo_history.append(float(elbo))

  weights = alpha / np.sum(alpha)
  covs = np.array([
      np.linalg.inv(np.maximum(nu[j] - d - 1.0, 1.0) * W[j] + np.eye(d) * 1e-5)
      for j in range(k)
  ])
  # Asegurar covarianza positiva definida simétrica
  covs = np.array([0.5 * (c + c.T) for c in covs])
  labels = np.argmax(r, axis=1)
  active_count = int(np.sum(weights >= 0.03))
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  return {
      "weights": weights,
      "means": m,
      "covs": covs,
      "labels": labels,
      "elbo_history": np.array(elbo_history, dtype=float),
      "active_components": active_count,
      "runtime_ms": float(elapsed_ms),
  }


def fit_em_gmm(
    X: np.ndarray,
    n_components: int = 8,
    max_iter: int = 60,
    seed: int = 42,
) -> dict:
  """EM clásico (Maximum Likelihood) para GMM 2D como línea base."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  n, d = X.shape
  k = n_components

  means = _init_means(X, k, rng)
  base_var = float(np.mean(np.var(X, axis=0))) * 0.5
  covs = np.array([np.eye(d) * max(base_var, 0.25) for _ in range(k)], dtype=float)
  weights = np.full(k, 1.0 / k, dtype=float)
  ll_history = []
  r = np.zeros((n, k), dtype=float)

  for _ in range(max_iter):
    log_resp = np.zeros((n, k), dtype=float)
    for j in range(k):
      log_resp[:, j] = np.log(max(weights[j], 1e-12)) + _log_gauss_pdf(X, means[j], covs[j])

    max_lr = np.max(log_resp, axis=1, keepdims=True)
    log_prob_norm = max_lr[:, 0] + np.log(np.maximum(np.sum(np.exp(log_resp - max_lr), axis=1), 1e-300))
    ll_history.append(float(np.sum(log_prob_norm)))
    r = np.exp(log_resp - log_prob_norm[:, None])

    Nk = np.sum(r, axis=0) + 1e-8
    weights = Nk / np.sum(Nk)
    means = (r.T @ X) / Nk[:, None]
    for j in range(k):
      diff = X - means[j][None, :]
      cov_j = (diff.T * r[:, j][None, :]) @ diff / Nk[j]
      covs[j] = 0.5 * (cov_j + cov_j.T) + np.eye(d) * 1e-2

  labels = np.argmax(r, axis=1)
  active_count = int(np.sum(weights >= 0.03))
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  return {
      "weights": weights,
      "means": means,
      "covs": covs,
      "labels": labels,
      "ll_history": np.array(ll_history, dtype=float),
      "active_components": active_count,
      "runtime_ms": float(elapsed_ms),
  }
