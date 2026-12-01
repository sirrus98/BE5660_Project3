import numpy as np
from scipy.sparse.csgraph import shortest_path

from data import homologue_regions

DISTANCE_BINS = [0.0, 0.25, 0.35, 0.45, 0.55, 2.0]


def onset_and_homologue_edges(resected, ei, ej):
    homologue = homologue_regions(resected)
    rest = ~resected & ~homologue
    onset = (resected[ei] & rest[ej]) | (resected[ej] & rest[ei])
    mirror = (homologue[ei] & rest[ej]) | (homologue[ej] & rest[ei])
    return onset, mirror


def onset_homologue_means(adjusted, resected, ei, ej):
    onset, mirror = onset_and_homologue_edges(resected, ei, ej)
    return np.nanmean(adjusted[onset]), np.nanmean(adjusted[mirror])


def shortest_paths(W):
    cost = np.where(W > 0, 1.0 / np.where(W > 0, W, 1.0), 0.0)
    return shortest_path(cost, method="D", directed=False)


def edge_distance_to_onset(D, resected, ei, ej):
    return np.minimum(D[ei][:, resected].min(1), D[ej][:, resected].min(1))


def distance_profile(adjusted, D, resected, ei, ej, bins=DISTANCE_BINS, min_edges=5):
    touching = resected[ei] ^ resected[ej]
    outside = ~resected[ei] & ~resected[ej]
    which = np.digitize(edge_distance_to_onset(D, resected, ei, ej), bins) - 1
    profile = [np.nanmean(adjusted[touching])]
    for k in range(len(bins) - 1):
        m = outside & (which == k)
        profile.append(np.nanmean(adjusted[m]) if m.sum() >= min_edges else np.nan)
    return np.array(profile)
