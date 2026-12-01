import bct
import networkx as nx
import numpy as np

from data import CORTEX


def zscore(v):
    return (v - v.mean()) / v.std()


def hub_measures(W):
    graph = nx.from_numpy_array(np.where(W > 0, 1.0 / np.where(W > 0, W, 1.0), 0.0))
    betweenness = np.array([v for _, v in sorted(nx.betweenness_centrality(graph, weight="weight").items())])
    return {"strength": zscore(np.log(W.sum(0))[CORTEX]),
            "degree": zscore((W > 0).sum(0).astype(float)[CORTEX]),
            "betweenness": zscore(np.log1p(betweenness * 1e3)[CORTEX])}


def rich_club(control_counts, share=0.75, n_null=100, seed=0):
    keep = (control_counts > 0).mean(0) >= share
    W = np.where(keep, control_counts.mean(0), 0.0)
    np.fill_diagonal(W, 0.0)
    phi = bct.rich_club_wu(W)
    null = np.array([bct.rich_club_wu(bct.null_model_und_sign(W, bin_swaps=5, wei_freq=1, seed=seed + i)[0])
                     for i in range(n_null)])
    phi_norm = phi / np.nanmean(null, 0)
    regime = np.where((phi_norm > 1) & (phi > np.nanpercentile(null, 95, axis=0)))[0]
    k = regime[np.nanargmax(phi_norm[regime])]
    return (W > 0).sum(0) > k, k


def consensus_partition(W, gamma=1.0, n_runs=100, seed=0):
    runs = np.column_stack([bct.community_louvain(W, gamma=gamma, seed=seed + i)[0] for i in range(n_runs)])
    return bct.consensus_und(bct.agreement(runs) / n_runs, tau=0.5, reps=n_runs, seed=seed)


def connector_hubs(control_mean, partition):
    participation = bct.participation_coef(control_mean, partition)
    degree = (control_mean > 0).sum(0)
    eligible = degree > np.quantile(degree, 0.25)
    return eligible & (participation >= np.quantile(participation[eligible], 0.80))


def connection_class(club, ei, ej):
    return np.where(club[ei] & club[ej], "rich club", np.where(club[ei] | club[ej], "feeder", "local"))


def regional_fa_reduction(adjusted, excluded, ei, ej, min_edges=3):
    use = np.isfinite(adjusted) & ~(excluded[ei] | excluded[ej])
    total, count = np.zeros(82), np.zeros(82)
    np.add.at(total, ei[use], adjusted[use])
    np.add.at(total, ej[use], adjusted[use])
    np.add.at(count, ei[use], 1)
    np.add.at(count, ej[use], 1)
    return np.where(count >= min_edges, -total / np.maximum(count, 1), np.nan)[CORTEX]


def hub_effects(abnormality, hub, is_control, min_regions=20):
    slopes = np.full(len(abnormality), np.nan)
    for i, a in enumerate(abnormality):
        m = np.isfinite(a)
        if m.sum() >= min_regions:
            slopes[i] = np.polyfit(hub[m], a[m], 1)[0]
    return (slopes - np.nanmean(slopes[is_control])) / np.nanstd(slopes[is_control], ddof=1)


def spin_permutations(centroids, hemisphere, n_perm=5000, seed=1):
    rng = np.random.default_rng(seed)
    perms = np.empty((n_perm, len(hemisphere)), int)
    left, right = np.where(hemisphere == "L")[0], np.where(hemisphere == "R")[0]
    reflect = np.diag([-1.0, 1.0, 1.0])
    for k in range(n_perm):
        Q, R = np.linalg.qr(rng.normal(size=(3, 3)))
        Q = Q @ np.diag(np.sign(np.diag(R)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        for idx, rotation in ((left, Q), (right, reflect @ Q @ reflect)):
            P = centroids[idx]
            distance = np.linalg.norm((P @ rotation.T)[:, None, :] - P[None, :, :], axis=-1)
            free = np.ones(len(idx), bool)
            assign = np.empty(len(idx), int)
            for a in np.argsort(distance.min(1))[::-1]:
                c = np.where(free)[0][np.argmin(distance[a, free])]
                assign[a] = c
                free[c] = False
            perms[k, idx] = idx[assign]
    return perms


def spin_test(x, y, perms):
    ok = np.isfinite(x) & np.isfinite(y)
    r = np.corrcoef(x[ok], y[ok])[0, 1]
    null = np.array([np.corrcoef(x[ok], y[p][ok])[0, 1] for p in perms])
    return r, (1 + (np.abs(null) >= abs(r)).sum()) / (len(perms) + 1)
