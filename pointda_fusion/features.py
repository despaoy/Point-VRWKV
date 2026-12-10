"""Frozen feature loading and source-domain classification utilities."""
from itertools import combinations
import numpy as np

def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-08)

def standard(x):
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-07)

def probability(x):
    w = np.exp(x - x.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)

def ridge(X, y, groups, penalty):
    w = (1 / np.bincount(groups)[groups]).astype('f')
    w /= w.mean()
    Y = np.eye(10, dtype='f')[y]
    mu = w @ X / len(X)
    prior = w @ Y / len(X)
    Z = X - mu
    K = Z.T @ (Z * w[:, None])
    K.flat[::len(K) + 1] += penalty
    W = np.linalg.solve(K, Z.T @ ((Y - prior) * w[:, None]))
    return (W, prior - mu @ W)

def read(data_root, domain, train, geometry=True):
    split = 'train' if train else 'test'
    stem = domain + '_' + split + '.npz'
    h = np.load(data_root / 'parts' / stem)
    x = np.load(data_root / ('seed42' if train else 'scale') / (domain + '.npz'))
    if not np.array_equal(x['ids'], h['ids']):
        raise ValueError(f"Appearance cache IDs differ for {stem}")
    a = dict(ids=x['ids'], fg=h['fg'].astype('f'), contrast=h['bg'].astype('f'))
    if geometry:
        with np.load(data_root / 'xyz' / stem) as g:
            if not np.array_equal(g['ids'], x['ids']):
                raise ValueError(f"Geometry cache IDs differ for {stem}")
            a['geo'] = g['x']
    if train:
        a.update(cls=x['v'], y=x['y'].astype(int))
    else:
        v = norm(x['v'].astype('f'))
        a.update(cls=norm((v * x['area'][:, :, None]).sum(1)), views=v.astype(float), area=x['area'].astype(float))
    return a

def choose_pairs(src):
    rates = []
    for a, b in [src, src[::-1]]:
        W, bias = ridge(a['cls'], a['y'], np.zeros(len(a['y']), int), 1.0)
        p = (b['cls'] @ W + bias).argmax(1)
        m = np.bincount(10 * b['y'] + p, minlength=100).reshape(10, 10)
        m = m / m.sum(1, keepdims=True)
        rates.append(m + m.T)
    scores = np.minimum(*rates)
    return sorted(combinations(range(10), 2), key=lambda ij: -scores[ij])[:3]

def support(A, y, T):
    mu = A.mean(0)
    Z = norm(A - mu)
    Q = norm(T - mu)
    centers = norm(np.stack([Z[y == j].mean(0) for j in range(10)]))
    S = Z @ centers.T
    P = Q @ centers.T

    def cdf(v, z):
        return (np.searchsorted(np.sort(v), z) + 0.5) / (len(v) + 1)
    result = []
    for j in range(10):
        J = Z[y == j]
        own = (norm(J.sum(0) - J) * J).sum(1)
        gap = own - np.delete(S[y == j], j, axis=1).max(1)
        result.append([cdf(own, P[:, j]), cdf(gap, P[:, j] - np.delete(P, j, axis=1).max(1))])
    return np.stack(result, axis=-1)
