import numpy as np

from data import threshold_density


def design(age, male, covariate):
    return np.column_stack([np.ones(len(age)), covariate, age, male])


def wscore(Yc, Xc, Y, X):
    B = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    residual = Yc - Xc @ B
    sd = np.sqrt((residual ** 2).sum(0) / (len(Xc) - Xc.shape[1]))
    return (Y - X @ B) / sd


def wscore_leave_one_out(Yc, Xc):
    n, p = Xc.shape
    H = Xc @ np.linalg.pinv(Xc.T @ Xc) @ Xc.T
    h = np.diag(H)
    e = Yc - H @ Yc
    variance = ((e ** 2).sum() - e ** 2 / (1 - h)) / (n - p - 1)
    return e / (1 - h) / np.sqrt(variance)


def wscore_all(values, X, is_control):
    w = wscore(values[is_control], X[is_control], values, X)
    w[is_control] = wscore_leave_one_out(values[is_control], X[is_control])
    return w


def edge_fa_difference(FA, X, is_control):
    present = FA > 0
    Y = np.where(present, FA, 0.0)
    weight = (present & is_control[:, None]).astype(float)
    XtX = np.einsum("ie,ij,ik->ejk", weight, X, X)
    XtY = np.einsum("ie,ij,ie->ej", weight, X, Y)
    inverse = np.linalg.pinv(XtX)
    B = np.einsum("ejk,ek->ej", inverse, XtY)
    residual = Y - X @ B.T
    h = np.einsum("ij,ejk,ik->ie", X, inverse, X)
    adjusted = np.where(is_control[:, None], residual / (1 - h), residual)
    return np.where(present, adjusted, np.nan)


def edge_zscore(FA, X, is_control, min_control_share=0.35):
    present = FA > 0
    Z = np.full(FA.shape, np.nan)
    scored = present[is_control].mean(0) >= min_control_share
    controls = np.where(is_control)[0]
    for e in np.where(scored)[0]:
        c = controls[present[controls, e]]
        Xc, yc = X[c], FA[c, e]
        inverse = np.linalg.pinv(Xc.T @ Xc)
        B = inverse @ Xc.T @ yc
        residual = yc - Xc @ B
        h = np.einsum("ij,jk,ik->i", Xc, inverse, Xc)
        sd = np.sqrt((residual ** 2).sum() / (len(c) - Xc.shape[1]))
        patients = np.where(~is_control & present[:, e])[0]
        Z[patients, e] = (FA[patients, e] - X[patients] @ B) / sd
        loo_variance = ((residual ** 2).sum() - residual ** 2 / (1 - h)) / (len(c) - Xc.shape[1] - 1)
        Z[c, e] = residual / (1 - h) / np.sqrt(loo_variance)
    return Z


def consensus_network(control_counts, control_lengths, density=0.30, share=0.75):
    present = np.array([threshold_density(W, density) > 0 for W in control_counts])
    keep = present.mean(0) >= share
    np.fill_diagonal(keep, False)
    weight = np.where(keep, np.log1p(control_counts).mean(0), 0.0)
    length = np.where(keep, np.nanmean(np.where(control_lengths > 0, control_lengths, np.nan), 0), 0.0)
    return keep, weight, length
