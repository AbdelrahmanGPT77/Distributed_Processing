from typing import Any, Dict

import numpy as np


def generate_points(
    n_points: int,
    n_clusters: int = 5,
    n_features: int = 2,
    cluster_std: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
   

    if n_points < 1 or n_clusters < 1 or n_features < 1:
        raise ValueError("n_points, n_clusters and n_features must be at least 1")

    rng = np.random.default_rng(seed)
    centers = rng.uniform(-10 * cluster_std, 10 * cluster_std, size=(n_clusters, n_features))
    labels = rng.integers(0, n_clusters, size=n_points)  
    noise = rng.normal(0.0, cluster_std, size=(n_points, n_features))
    return centers[labels] + noise


def generate_graph(
    num_nodes: int,
    num_edges: int,
    directed: bool = False,
    max_weight: float = 10.0,
    seed: int = 42,
) -> np.ndarray:
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least 2")

    max_edges = num_nodes * (num_nodes - 1)
    if not directed:
        max_edges //= 2
    if not 0 <= num_edges <= max_edges:
        raise ValueError(f"num_edges must be between 0 and {max_edges}")

    rng = np.random.default_rng(seed)
    codes = rng.choice(max_edges, size=num_edges, replace=False)

    if directed:
        src = codes // (num_nodes - 1)
        dst = codes % (num_nodes - 1)
        dst += dst >= src  
    else:
        dst = ((1 + np.sqrt(1 + 8 * codes.astype(np.float64))) // 2).astype(np.int64)
        src = codes - dst * (dst - 1) // 2

    weights = rng.uniform(1.0, max_weight, size=num_edges)
    return np.column_stack([src, dst, weights])


def generate_market_params(
    n_assets: int = 5,
    initial_value: float = 100_000.0,
    seed: int = 42,
) -> Dict[str, Any]:
    if n_assets < 1:
        raise ValueError("n_assets must be at least 1")

    rng = np.random.default_rng(seed)
    mean_returns = rng.uniform(0.03, 0.15, size=n_assets)
    volatility = rng.uniform(0.10, 0.35, size=n_assets)
    a = rng.normal(size=(n_assets, n_assets))
    cov_raw = a @ a.T + n_assets * np.eye(n_assets)
    d = np.sqrt(np.diag(cov_raw))
    correlation = cov_raw / np.outer(d, d)
    covariance = correlation * np.outer(volatility, volatility)

    weights = rng.dirichlet(np.ones(n_assets))  

    return {
        "mean_returns": mean_returns,
        "covariance": covariance,
        "weights": weights,
        "initial_value": float(initial_value),
    }


def generate_market_scenarios(
    n_scenarios: int,
    params: Dict[str, Any],
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(
        params["mean_returns"], params["covariance"], size=n_scenarios, method="cholesky"
    )
