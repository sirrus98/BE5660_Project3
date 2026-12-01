import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests


def cohen_d(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled


def bootstrap_ci(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    draws = [cohen_d(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n_boot)]
    return np.percentile(draws, [2.5, 97.5])


def permutation_p(values, is_patient, strata, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    observed = cohen_d(values[is_patient], values[~is_patient])
    blocks = [np.where(strata == s)[0] for s in np.unique(strata)]
    count = 0
    for _ in range(n_perm):
        label = is_patient.copy()
        for b in blocks:
            label[b] = rng.permutation(label[b])
        count += abs(cohen_d(values[label], values[~label])) >= abs(observed)
    return (count + 1) / (n_perm + 1)


def group_difference(values, is_patient, strata):
    a, b = values[is_patient], values[~is_patient]
    return dict(d=cohen_d(a, b), ci=bootstrap_ci(a, b), p=permutation_p(values, is_patient, strata),
                p_mann_whitney=mannwhitneyu(a, b).pvalue)


def paired_and_one_sample(onset, homologue):
    return dict(p_paired=wilcoxon(onset, homologue).pvalue, p_onset=wilcoxon(onset).pvalue,
                p_homologue=wilcoxon(homologue).pvalue)


def fdr(p):
    return multipletests(p, method="fdr_bh")[1]
