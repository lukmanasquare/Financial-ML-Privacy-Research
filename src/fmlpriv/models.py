"""Constituent model zoo, including two differentially private learners implemented
from their original specifications (no third-party DP library is used because
diffprivlib is incompatible with scikit-learn >= 1.6 at the time of writing).

DP-LR  : objective perturbation for L2-regularised logistic regression
         (Chaudhuri, Monteleoni & Sarwate, 2011, JMLR 12, Algorithm 2).
DP-RDT : random decision trees whose structure is data-independent and whose leaf
         class counts are released with Laplace noise (Jagannathan, Pillaipakkamnatt &
         Wright, 2009/2012).

Both require data-independent preprocessing. Feature scaling bounds are therefore
estimated on a public reference partition that is disjoint from every training,
shadow and evaluation record.  Because ensemble constituents are trained on
disjoint partitions, an ensemble of epsilon-DP constituents is epsilon-DP with
respect to any single record (parallel composition; McSherry, 2009).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class PublicScaler:
    """Median-impute, standardise and clip using statistics from a public reference set,
    then scale rows to L2 norm <= 1 (required by objective perturbation)."""

    def __init__(self, ref: np.ndarray, clip: float = 3.0):
        self.med = np.nanmedian(ref, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        r = np.where(np.isnan(ref), self.med, ref)
        self.mu = r.mean(0)
        self.sd = r.std(0)
        self.sd[self.sd == 0] = 1.0
        self.clip = clip
        self.lo = np.clip((r - self.mu) / self.sd, -clip, clip).min(0)
        self.hi = np.clip((r - self.mu) / self.sd, -clip, clip).max(0)

    def z(self, x):
        x = np.where(np.isnan(x), self.med, x)
        return np.clip((x - self.mu) / self.sd, -self.clip, self.clip)

    def unit(self, x):
        z = np.column_stack([self.z(x), np.ones(len(x))])  # constant feature -> intercept
        n = np.linalg.norm(z, axis=1, keepdims=True)
        return z / np.maximum(n, 1.0)


class DPLogisticRegression:
    """Objective perturbation (Chaudhuri et al. 2011, Alg. 2) for logistic loss (c = 1/4)."""

    def __init__(self, epsilon, scaler: PublicScaler, lam=1e-2, random_state=0):
        self.eps, self.scaler, self.lam, self.rs = epsilon, scaler, lam, random_state

    def fit(self, x, y):
        rng = np.random.default_rng(self.rs)
        X = self.scaler.unit(x)
        n, d = X.shape
        s = 2 * y - 1
        c, lam = 0.25, self.lam
        eps_p = self.eps - np.log(1 + 2 * c / (n * lam) + c ** 2 / (n * lam) ** 2)
        delta = 0.0
        if eps_p <= 0:
            delta = c / (n * (np.exp(self.eps / 4) - 1)) - lam
            eps_p = self.eps / 2
        norm = rng.gamma(shape=d, scale=2.0 / eps_p)
        direction = rng.normal(size=d)
        b = norm * direction / np.linalg.norm(direction)

        def obj(w):
            m = s * (X @ w)
            loss = np.logaddexp(0, -m).mean()
            g = -(X * (s * (1 / (1 + np.exp(m))))[:, None]).mean(0)
            reg = 0.5 * (lam + delta) * w @ w
            return loss + reg + b @ w / n, g + (lam + delta) * w + b / n

        self.w = minimize(obj, np.zeros(d), jac=True, method='L-BFGS-B').x
        return self

    def predict_proba(self, x):
        p = 1 / (1 + np.exp(-(self.scaler.unit(x) @ self.w)))
        return np.column_stack([1 - p, p])


class DPRandomDecisionTrees:
    """Random decision trees (Jagannathan et al.): split features and thresholds are drawn
    uniformly within public-reference bounds; each record lands in exactly one leaf per
    tree, so the L1 sensitivity of all T trees' class counts is T and Laplace(T/eps)
    noise yields eps-DP. Probabilities are post-processed noisy counts."""

    def __init__(self, epsilon, scaler: PublicScaler, n_trees=10, depth=5, random_state=0):
        self.eps, self.scaler, self.T, self.h, self.rs = epsilon, scaler, n_trees, depth, random_state

    def _leaf(self, z, f, t):
        idx = np.zeros(len(z), dtype=int)
        for lvl in range(self.h):
            node = (1 << lvl) - 1 + idx
            go = z[np.arange(len(z)), f[node]] > t[node]
            idx = 2 * idx + go
        return idx

    def fit(self, x, y):
        rng = np.random.default_rng(self.rs)
        z = self.scaler.z(x)
        d = z.shape[1]
        n_int = (1 << self.h) - 1
        self.trees = []
        for _ in range(self.T):
            f = rng.integers(0, d, n_int)
            t = rng.uniform(self.scaler.lo[f], self.scaler.hi[f])
            leaf = self._leaf(z, f, t)
            counts = np.zeros((1 << self.h, 2))
            np.add.at(counts, (leaf, y), 1)
            counts += rng.laplace(scale=self.T / self.eps, size=counts.shape)
            counts = np.clip(counts, 0, None) + 0.5
            self.trees.append((f, t, counts[:, 1] / counts.sum(1)))
        return self

    def predict_proba(self, x):
        z = self.scaler.z(x)
        p = np.mean([pr[self._leaf(z, f, t)] for f, t, pr in self.trees], axis=0)
        return np.column_stack([1 - p, p])


ARCHS = ['RF', 'RF-L25', 'ET', 'HGB', 'LR', 'MLP']


def make_model(name: str, seed: int, scaler: PublicScaler | None = None):
    if name == 'RF':
        return make_pipeline(SimpleImputer(strategy='median'),
                             RandomForestClassifier(n_estimators=50, min_samples_leaf=1, n_jobs=1,
                                                    random_state=seed))
    if name == 'RF-L25':
        return make_pipeline(SimpleImputer(strategy='median'),
                             RandomForestClassifier(n_estimators=50, min_samples_leaf=25, n_jobs=1,
                                                    random_state=seed))
    if name == 'ET':
        return make_pipeline(SimpleImputer(strategy='median'),
                             ExtraTreesClassifier(n_estimators=50, min_samples_leaf=1, n_jobs=1,
                                                  random_state=seed))
    if name == 'HGB':
        return HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=seed)
    if name == 'LR':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    if name == 'MLP':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-4, max_iter=200,
                                           random_state=seed))
    if name.startswith('DP-LR-'):
        return DPLogisticRegression(float(name.split('-')[-1]), scaler, random_state=seed)
    if name.startswith('DP-RDT-'):
        return DPRandomDecisionTrees(float(name.split('-')[-1]), scaler, random_state=seed)
    raise ValueError(name)
