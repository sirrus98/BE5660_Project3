import numpy as np
from scipy.stats import rankdata

Z_GRID = np.round(np.arange(2.1, 4.51, 0.1), 1)
SHARE_GRID = np.arange(1, 51) / 100.0


def abnormal_share(Z, resected, z_threshold=2.8):
    scored = np.isfinite(Z)
    degree = scored.sum(1)
    abnormal = np.abs(np.nan_to_num(Z)) > z_threshold
    abnormal[resected, :] = False
    abnormal[:, resected] = False
    return np.divide(abnormal.sum(1), degree, out=np.zeros(len(Z)), where=degree > 0)


def abnormal_regions_left(Z, resected, z_threshold=2.8, share_threshold=0.10):
    return int((abnormal_share(Z, resected, z_threshold) >= share_threshold - 1e-12).sum())


def abnormal_regions_grid(Z, resected):
    return np.array([[(abnormal_share(Z, resected, z) >= s - 1e-12).sum() for s in SHARE_GRID] for z in Z_GRID])


def auc(values, not_seizure_free):
    rank = rankdata(values, axis=0)
    n1, n0 = not_seizure_free.sum(), (~not_seizure_free).sum()
    return (rank[not_seizure_free].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def familywise_grid_p(grid_counts, not_seizure_free, n_perm=2000, seed=0):
    rng = np.random.default_rng(seed)
    G = grid_counts.reshape(len(grid_counts), -1).astype(float)
    observed = auc(G, not_seizure_free)
    null = np.array([np.abs(auc(G, rng.permutation(not_seizure_free)) - 0.5).max() for _ in range(n_perm)])
    best = np.argmax(np.abs(observed - 0.5))
    return observed.reshape(len(Z_GRID), len(SHARE_GRID)), (1 + (null >= abs(observed[best] - 0.5)).sum()) / (n_perm + 1)
