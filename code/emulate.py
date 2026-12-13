"""Emulation layer + feedback loop (paper Sec. III-E/III-F): LOAFO campaigns, evasion transforms, feedback selection strategies."""
import numpy as np
from core import *

# ---------- feedback selection strategies (paper uses 'hard'; others are the comparison asked for by the examiner) ----------
def _embed(d, idx):
    Z = np.sign(d.X[idx]) * np.log1p(np.abs(d.X[idx])); return Z

def kcenter_greedy(Z, k, rng):
    n = len(Z); first = int(rng.integers(n)); chosen = [first]; dist = ((Z - Z[first])**2).sum(1)
    for _ in range(min(k, n) - 1):
        j = int(dist.argmax()); chosen.append(j); dist = np.minimum(dist, ((Z - Z[j])**2).sum(1))
    return np.array(chosen)

def select(strategy, p, d, pool, k, rng):
    """returns positions (into pool) of the k flows to be labeled. p = current attack probability of pool flows (all pool flows are attacks)."""
    k = min(k, len(pool))
    if strategy == 'hard':          # paper: lowest attack probability first (confidence-based hard positives)
        return np.argsort(p, kind='stable')[:k]
    if strategy == 'random':
        return rng.choice(len(pool), k, replace=False)
    if strategy == 'uncertainty':   # closest to the decision boundary
        return np.argsort(np.abs(p - 0.5), kind='stable')[:k]
    if strategy == 'coreset':       # k-center greedy in (log-scaled) feature space, model-independent diversity
        Z = _embed(d, pool); mu, sd = Z.mean(0), Z.std(0) + 1e-9; return kcenter_greedy((Z - mu) / sd, k, rng)
    if strategy == 'cluster_hard':  # diversity-aware hard positives: k clusters, lowest-p flow of each cluster
        from sklearn.cluster import MiniBatchKMeans
        Z = _embed(d, pool); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        lab = MiniBatchKMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(1 << 30))).fit_predict(Z)
        out = [np.where(lab == c)[0][np.argmin(p[lab == c])] for c in range(k) if (lab == c).any()]
        rest = [i for i in np.argsort(p) if i not in set(out)]
        return np.array((out + rest)[:k])
    if strategy == 'density':       # NetGuard-style density-aware prior: flows nearest to cluster centres of the pool
        from sklearn.cluster import MiniBatchKMeans
        Z = _embed(d, pool); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        km = MiniBatchKMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(1 << 30))).fit(Z)
        out = []
        for c in range(k):
            m = np.where(km.labels_ == c)[0]
            if len(m): out.append(m[np.argmin(((Z[m] - km.cluster_centers_[c])**2).sum(1))])
        return np.array(out[:k])
    raise ValueError(strategy)

STRATEGIES = ['hard', 'random', 'uncertainty', 'coreset', 'cluster_hard', 'density']

# ---------- LOAFO campaign ----------
PROTO = os.environ.get('PROTO', 'block')
def campaign(d, fam, seed, proto=None):
    """leave-one-attack-family-out: training = train split without family F; F's flows are split into an emulation pool (~70%) and a live campaign (~30%).
    proto='block' (primary, capture-aware): the family's flows are ordered by capture file and row, cut into blocks of 100 consecutive flows, ~30% of the blocks form the live campaign and
    the neighbouring blocks are dropped from the pool, so that near-identical consecutive flows never sit on both sides; proto='random': random 70/30 split of the flows."""
    proto = proto or PROTO; rng = np.random.default_rng(seed)
    allf = np.where(d.fam == fam)[0]
    if proto == 'random':
        perm = rng.permutation(allf); npool = int(round(0.7 * len(allf))); pool, live = np.sort(perm[:npool]), np.sort(perm[npool:])
    else:
        order = allf[np.lexsort((d.row[allf], d.src[allf]))]; nb = int(np.ceil(len(order) / 100)); is_live = rng.random(nb) < 0.30
        if not is_live.any(): is_live[rng.integers(nb)] = True
        near = np.zeros(nb, bool); near[:-1] |= is_live[1:]; near[1:] |= is_live[:-1]; blk = np.arange(len(order)) // 100
        live, pool = np.sort(order[is_live[blk]]), np.sort(order[(~is_live & ~near)[blk]])
    tr = d.tr[d.fam[d.tr] != fam]; ben_te = d.te[d.y[d.te] == 0]
    return tr, pool, live, ben_te

def feedback_run(d, fam, model, k, seed, strategy='hard', omega=5.0, base=None, label_noise=0.0, label_frac=1.0, noise_rng=None, ret=False):
    """one closed-loop iteration. base = (fitted model on tr). Returns recall on live campaign and benign FPR on test benign flows."""
    tr, pool, live, ben_te = campaign(d, fam, seed)
    if base is None: base = fit(model, d.X[tr], d.y[tr], seed=seed)
    p_pool = proba(base, d.X[pool]); rng = np.random.default_rng(seed + 1)
    if k > 0:
        pos = select(strategy, p_pool, d, pool, k, rng); S = pool[pos]
        yS = np.ones(len(S), dtype=int)
        if label_frac < 1.0:      # incomplete feedback: only a fraction of the selected flows come back labeled
            keep = rng.random(len(S)) < label_frac; S, yS = S[keep], yS[keep]
        if label_noise > 0:       # incorrect labels: flip a share of the returned labels (attack flows mislabeled as benign)
            flip = rng.random(len(S)) < label_noise; yS = np.where(flip, 0, yS)
        X = np.vstack([d.X[tr], d.X[S]]); y = np.concatenate([d.y[tr], yS]); w = np.concatenate([np.ones(len(tr)), np.full(len(S), omega)])
        m = fit(model, X, y, w, seed=seed)
    else: m = base
    pl = proba(m, d.X[live]); pb = proba(m, d.X[ben_te])
    out = dict(recall=100*float((pl >= 0.5).mean()), fpr=100*float((pb >= 0.5).mean()), n_live=int(len(live)), n_sel=int(k))
    if ret: out['pl'] = pl; out['pb'] = pb; out['live'] = live; out['ben'] = ben_te
    return out

# ---------- evasion ----------
TIMING = ['Flow Duration', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Tot', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
          'Bwd IAT Tot', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Active Mean', 'Active Std', 'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min']
RATE = ['Flow Byts/s', 'Flow Pkts/s', 'Fwd Pkts/s', 'Bwd Pkts/s']
PADLEN = ['Fwd Pkt Len Max', 'Fwd Pkt Len Min', 'Fwd Pkt Len Mean', 'Pkt Len Min', 'Pkt Len Max', 'Pkt Len Mean', 'Pkt Size Avg', 'Fwd Seg Size Avg']

def evade(d, idx, s=0.0, pi=0.0):
    """feature-consistent timing (slow-down s) and padding (pi bytes per forward packet) perturbation (rules in the attack-emulation section of the paper). Returns a transformed copy of X[idx]."""
    X = d.X[idx].astype(np.float64).copy(); f = d.fi
    if s > 0:
        for c in TIMING: X[:, f[c]] *= (1 + s)
        for c in RATE: X[:, f[c]] /= (1 + s)
    if pi > 0:
        for c in PADLEN: X[:, f[c]] += pi
        nf = X[:, f['Tot Fwd Pkts']]; B = X[:, f['TotLen Fwd Pkts']] + pi * nf
        X[:, f['TotLen Fwd Pkts']] = B
        if 'Subflow Fwd Byts' in f: X[:, f['Subflow Fwd Byts']] += pi * X[:, f['Subflow Fwd Pkts']]
        T = np.maximum(X[:, f['Flow Duration']], 1.0)
        X[:, f['Flow Byts/s']] = (B + X[:, f['TotLen Bwd Pkts']]) / (T / 1e6)
    return np.clip(X, -3.4e38, 3.4e38).astype(np.float32)

def evasive_copies(d, idx, rng, share=0.2):
    sel = rng.choice(idx, int(share * len(idx)), replace=False); out = []
    typ = rng.random(len(sel)) < 0.5; sv = rng.choice([0.5, 1, 2, 4], len(sel)); pv = rng.choice([50, 100, 200, 400], len(sel))
    Xs = d.X[sel].copy()
    for g, mask in (('t', typ), ('p', ~typ)):
        if mask.any():
            # apply each strength group separately
            for val in (np.unique(sv[mask]) if g == 't' else np.unique(pv[mask])):
                m2 = mask & ((sv == val) if g == 't' else (pv == val))
                Xs[m2] = evade(d, sel[m2], s=val if g == 't' else 0.0, pi=0.0 if g == 't' else val)
    return Xs
