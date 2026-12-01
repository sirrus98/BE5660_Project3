import numpy as np
import pandas as pd

SUBCORTICAL = ["Thalamus", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala", "Accumbens"]
CORTICAL = ["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform",
            "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
            "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis",
            "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
            "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
            "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula"]

NODES = ([f"L-{s}" for s in SUBCORTICAL] + [f"R-{s}" for s in SUBCORTICAL]
         + [f"lh-{r}" for r in CORTICAL] + [f"rh-{r}" for r in CORTICAL])
CORTEX = np.arange(14, 82)
HOMOLOGUE = np.r_[np.arange(7, 14), np.arange(0, 7), np.arange(48, 82), np.arange(14, 48)]


def load_connectome(path):
    W = pd.read_csv(path, header=None).to_numpy(float)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    return W


def load_mind(path):
    return np.load(path)["A"]


def upper(W):
    return W[np.triu_indices(len(W), 1)]


def threshold_density(W, density=0.30, seed=0):
    n = len(W)
    iu = np.triu_indices(n, 1)
    w = W[iu]
    k = int(round(density * len(w)))
    order = np.lexsort((np.random.default_rng(seed).random(len(w)), -w))
    keep = np.zeros(len(w), bool)
    keep[order[:k]] = True
    keep &= w > 0
    T = np.zeros((n, n))
    T[iu] = np.where(keep, w, 0.0)
    return T + T.T


def resected_regions(overlap_fraction, resected_voxels, threshold=0.10):
    resected = overlap_fraction > threshold
    if not resected.any():
        resected[np.argmax(resected_voxels)] = True
    return resected


def homologue_regions(resected):
    mirror = np.zeros_like(resected)
    mirror[HOMOLOGUE[resected]] = True
    return mirror & ~resected
