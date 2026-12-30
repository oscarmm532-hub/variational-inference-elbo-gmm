import numpy as np


def generate_gmm_dataset(
    n_samples: int = 360,
    k_true: int = 3,
    cluster_spread: float = 0.65,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  """Genera un dataset 2D sintético con clústeres anisotrópicos y k_true componentes."""
  rng = np.random.default_rng(seed)
  angles = np.linspace(0.0, 2.0 * np.pi, k_true, endpoint=False)
  radius = 3.2 if k_true > 1 else 0.0

  centers = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
  counts = [n_samples // k_true] * k_true
  counts[0] += n_samples - sum(counts)

  X_parts = []
  y_parts = []
  for j in range(k_true):
    theta = angles[j] + 0.55
    R = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])
    scale = np.diag([cluster_spread * 1.45, cluster_spread * 0.65])
    cov = R @ (scale**2) @ R.T
    pts = rng.multivariate_normal(centers[j], cov, size=counts[j])
    X_parts.append(pts)
    y_parts.append(np.full(counts[j], j, dtype=int))

  X = np.vstack(X_parts)
  y = np.concatenate(y_parts)
  perm = rng.permutation(len(X))
  return X[perm], y[perm]


def covariance_ellipse_points(
    mean: np.ndarray,
    cov: np.ndarray,
    n_std: float = 2.0,
    n_pts: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
  """Calcula coordenadas (x, y) de la elipse de covarianza a n_std desviaciones."""
  cov_sym = 0.5 * (cov + cov.T)
  eigvals, eigvecs = np.linalg.eigh(cov_sym)
  eigvals = np.maximum(eigvals, 1e-6)
  theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
  circle = np.vstack([np.cos(theta), np.sin(theta)])
  ellipse = (eigvecs @ np.diag(n_std * np.sqrt(eigvals)) @ circle).T + mean[None, :]
  return ellipse[:, 0], ellipse[:, 1]
