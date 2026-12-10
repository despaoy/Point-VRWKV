"""Cross-source residual regression, calibration and reference retrieval."""
import numpy as np
from features import norm, ridge, standard

def affinities(a, t, k):
    mu = a[k].mean(0)
    return norm(t[k].astype('f') - mu) @ norm(a[k].astype('f') - mu).T

def residual_inputs(src, t, seed, size=24, geometry=True):
    Y = np.concatenate([a['y'] for a in src])
    D = np.repeat([0, 1], [len(a['y']) for a in src])
    X = np.vstack([np.hstack([a['cls'], a['fg']]) for a in src])
    o = np.ones(len(Y), int)
    cross = np.zeros((len(Y), 10), dtype='f')
    for j in (0, 1):
        m = D == j
        W, b = ridge(X[m], Y[m], o[m], 1.0)
        cross[~m] = X[~m] @ W + b
    err = np.eye(10)[Y] - cross
    features = []
    rng = np.random.default_rng(seed)
    L = np.concatenate([rng.choice(np.flatnonzero((Y == c) & (D == j)), min(size, np.sum((Y == c) & (D == j))), replace=False) for j in (0, 1) for c in range(10)])
    for k in (('cls', 'geo') if geometry else ('cls',)):
        A = np.vstack([a[k] for a in src]).astype('f')
        mu = A.mean(0)
        A = norm(A - mu)
        B = norm(t[k] - mu)
        features.extend([A @ A[L].T, B @ A[L].T])
    return (features, err, Y, D)

def evaluate_margin(A, B, err):
    mu = A.mean(0)
    X = A - mu
    K = X.T @ X
    K.flat[::len(K) + 1] += 1.0
    W = np.linalg.solve(K, X.T @ (err - err.mean(0)))
    return (B - mu) @ W + err.mean(0)

def proposals(src, t, geometry=True):
    bank = {}
    for a in src:
        v = standard(affinities(a, t, 'cls'))
        metrics = [('visual', v)]
        if geometry:
            g = standard(affinities(a, t, 'geo'))
            metrics.append(('paired', (v + g) / 2))
        for k, h in metrics:
            z = standard(np.stack([h[:, a['y'] == i].max(1) for i in range(10)], axis=1))
            order = np.sort(z, axis=1)
            bank.setdefault(k, []).append((z.argmax(1), order[:, -1] - order[:, -2]))
    out = {}
    for k, ((q, m), (q2, m2)) in bank.items():
        out[k] = np.where((q == q2) & (np.minimum(m, m2) > 1.0), q, -1)
    return out

def select_strength(src, seed=900, geometry=True):
    rng = np.random.default_rng(seed)
    folds = []
    for a in src:
        l = a['y']
        f = np.empty(len(l), int)
        for k in range(10):
            ix = rng.permutation(np.flatnonzero(l == k))
            f[ix] = np.arange(len(ix)) % 2
        folds.append(f)
    records = {k: [] for k in (('paired', 'visual') if geometry else ('visual',))}
    for h in (0, 1):
        tr = [f != h for f in folds]
        T = [np.hstack([a['cls'], a['fg']]) for a in src]
        head = [ridge(X[m], a['y'][m], np.zeros(sum(m), int), 1.0) for X, a, m in zip(T, src, tr)]
        train_y = np.concatenate([a['y'][m] for a, m in zip(src, tr)])
        D = np.repeat((0, 1), [sum(m) for m in tr])
        rng_anchor = np.random.default_rng(829)
        L = np.concatenate([rng_anchor.choice(np.flatnonzero((train_y == c) & (D == d)), min(24, sum((train_y == c) & (D == d))), replace=False) for d in (0, 1) for c in range(10)])
        Z = {}
        for k in (('cls', 'geo') if geometry else ('cls',)):
            train = np.vstack([a[k][m] for a, m in zip(src, tr)])
            mu = train.mean(0)
            bank = norm(train - mu)[L]
            Z[k] = [norm(a[k] - mu) @ bank.T for a in src]
        for i, j in ((0, 1), (1, 0)):
            y = src[j]['y'][~tr[j]]
            visual = T[j][~tr[j]] @ head[i][0] + head[i][1]
            err = np.eye(10)[src[i]['y'][tr[i]]] - (T[i][tr[i]] @ head[j][0] + head[j][1])
            for name in records:
                other = 'geo' if name == 'paired' else 'cls'
                X = (Z['cls'][i] * Z[other][i])[tr[i]]
                Q = (Z['cls'][j] * Z[other][j])[~tr[j]]
                p = evaluate_margin(X, Q, err)
                records[name].append((y, visual, p, j))
    grid = np.arange(21) / 20
    res = {}
    curves = []
    for k, rr in records.items():
        rates = []
        for j in (0, 1):
            arr = [a[:3] for a in rr if a[3] == j]
            y, v, p = [np.concatenate(x) for x in zip(*arr)]
            w = 1 / np.bincount(y)[y]
            rates.append([np.average((v + g * p).argmax(1) == y, weights=w) for g in grid])
        rates = np.array(rates)
        value = rates.mean(0)
        best = int(np.argmax(value))
        res[k] = grid[best]
        for n, g in enumerate(grid):
            curves.append(dict(kernel=k, multiplier=g, source0=rates[0, n], source1=rates[1, n], mean=value[n], chosen=n == best))
    return (res, curves)
