import numpy as np

from data import threshold_density, upper
from normative import edge_fa_difference

LENGTH_BINS = [0, 30, 60, 90, 120, 150, 400]


def mean_mind(A):
    return np.nanmean(upper(A))


def mean_length(count, length, density=0.30):
    present = upper(threshold_density(count, density)) > 0
    return upper(length)[present].mean()


def length_distribution(count, length, density=0.30, bins=LENGTH_BINS):
    present = upper(threshold_density(count, density)) > 0
    l = upper(length)[present]
    return np.histogram(l, bins)[0] / present.sum()


def mean_fa(FA, keep):
    values = FA[keep]
    return values[values > 0].mean()


def per_edge_difference(adjusted, is_control):
    return np.nanmean(adjusted[~is_control], 0) - np.nanmean(adjusted[is_control], 0)


def length_slope(difference, length):
    return np.polyfit(length, difference, 1)[0] * 100


def length_slope_permutation(FA, X, is_control, protocol, length, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    observed = length_slope(per_edge_difference(edge_fa_difference(FA, X, is_control), is_control), length)
    blocks = [np.where(protocol == p)[0] for p in np.unique(protocol)]
    null = np.empty(n_perm)
    for k in range(n_perm):
        label = is_control.copy()
        for b in blocks:
            label[b] = rng.permutation(label[b])
        null[k] = length_slope(per_edge_difference(edge_fa_difference(FA, X, label), label), length)
    return observed, (1 + (np.abs(null) >= abs(observed)).sum()) / (n_perm + 1)
