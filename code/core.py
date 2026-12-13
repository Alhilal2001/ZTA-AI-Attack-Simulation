"""Core utilities: data loading, preprocessing, detectors, metrics (paper Sec. III-C/III-E, Table 7)."""
import os, json, time, numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             matthews_corrcoef, confusion_matrix)
D = os.environ.get('ZTA_DATA', '/tmp/zta/data'); R = os.environ.get('ZTA_RES', '/tmp/zta/results')
META = ('family', 'label_raw', 'row', 'source_file')
ATTACKS = ['DoS/DDoS', 'PortScan', 'BruteForce', 'WebAttack', 'Bot']

class Data:
    """One dataset with the fixed 70/30 split of E1. X is float32, NaN imputed with TRAIN medians, constant-in-train features dropped."""
    def __init__(self, year, split_seed=None, like=None):
        df = pd.read_parquet(f'{D}/working_{year}.parquet'); self.year = year
        self.feats_all = [c for c in df.columns if c not in META]
        self.fam = df['family'].values; self.y = (self.fam != 'BENIGN').astype(np.int8)
        self.src = df['source_file'].values; self.row = df['row'].values
        if split_seed is None:
            z = np.load(f'{D}/split_{year}.npz'); self.tr, self.te = z['tr'], z['te']
        else:
            from sklearn.model_selection import train_test_split
            self.tr, self.te = train_test_split(np.arange(len(df)), test_size=0.30, stratify=self.fam, random_state=split_seed)
        X = df[self.feats_all].values.astype(np.float64)
        if like is None:
            const = [i for i in range(X.shape[1]) if len(np.unique(X[self.tr, i][~np.isnan(X[self.tr, i])])) <= 1]
            self.keep = [i for i in range(X.shape[1]) if i not in const]; self.feats = [self.feats_all[i] for i in self.keep]
            X = X[:, self.keep]; self.med = np.nanmedian(X[self.tr], axis=0)
        else:   # reuse the feature list and imputation medians of another dataset (needed for cross-dataset transfer)
            self.keep = [self.feats_all.index(f) for f in like.feats]; self.feats = list(like.feats)
            X = X[:, self.keep]; self.med = like.med
        bad = np.isnan(X); X[bad] = np.take(self.med, np.where(bad)[1])
        self.X = np.clip(X, -3.4e38, 3.4e38).astype(np.float32)
        self.fi = {f: i for i, f in enumerate(self.feats)}
    def idx(self, split, fam=None, y=None):
        ii = self.tr if split == 'tr' else self.te
        if fam is not None: ii = ii[self.fam[ii] == fam]
        if y is not None: ii = ii[self.y[ii] == y]
        return ii

def make_model(name, seed=42, n_jobs=2):
    if name == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=seed)
    if name == 'xgb':
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                                 tree_method='hist', n_jobs=n_jobs, random_state=seed, verbosity=0)
    if name == 'lgbm':
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.1, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, n_jobs=n_jobs, random_state=seed, verbose=-1)
    raise ValueError(name)

def fit(name, X, y, w=None, seed=42):
    m = make_model(name, seed); m.fit(X, y, sample_weight=w); return m

def proba(m, X): return m.predict_proba(X)[:, 1]

def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = dict(acc=100*accuracy_score(y, pred), prec=100*precision_score(y, pred, zero_division=0), rec=100*recall_score(y, pred, zero_division=0),
               f1=100*f1_score(y, pred, zero_division=0), mcc=float(matthews_corrcoef(y, pred)), fpr=100*fp/max(fp+tn, 1), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    try: out['auc'] = float(roc_auc_score(y, p))
    except Exception: out['auc'] = float('nan')
    return out

def save(name, obj):
    os.makedirs(R, exist_ok=True)
    json.dump(obj, open(f'{R}/{name}.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

def tci(vals, conf=0.95):
    """mean and t-based CI half-width across seeds"""
    from scipy import stats
    v = np.asarray(vals, float); n = len(v); m = v.mean()
    if n < 2: return float(m), float('nan')
    return float(m), float(stats.t.ppf(0.5 + conf/2, n-1) * v.std(ddof=1) / np.sqrt(n))

# ---------------- extra evaluation helpers ----------------
def block_split(d, seed, block=2000, test_share=0.30, embargo=1):
    """capture-aware split: per capture file, flows in time order are cut into blocks of `block` consecutive flows; ~30% of the blocks go to
    test, blocks adjacent to a test block are dropped from training (embargo) so that correlated neighbouring flows never straddle the split."""
    rng = np.random.default_rng(seed); tr, te = [], []
    for f in np.unique(d.src):
        ii = np.where(d.src == f)[0]; ii = ii[np.argsort(d.row[ii], kind='stable')]
        nb = int(np.ceil(len(ii) / block)); is_te = rng.random(nb) < test_share
        if nb > 1 and not is_te.any(): is_te[rng.integers(nb)] = True
        blk = np.arange(len(ii)) // block
        near = np.zeros(nb, bool)
        for e in range(1, embargo + 1):
            near[:-e] |= is_te[e:]; near[e:] |= is_te[:-e]
        te.append(ii[is_te[blk]]); tr.append(ii[(~is_te & ~near)[blk]])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))

def tpr_at_fpr(y, p, fprs=(0.001, 0.01)):
    from sklearn.metrics import roc_curve, average_precision_score
    f, t, _ = roc_curve(y, p); out = {f'tpr@fpr{x}': 100*float(np.interp(x, f, t)) for x in fprs}
    out['pr_auc'] = float(average_precision_score(y, p)); return out

def calib(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1); ece = 0.0; n = len(y)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.any(): ece += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return dict(ece=float(ece), brier=float(np.mean((p - y) ** 2)))

def per_family_recall(fam, y, p, thr=0.5):
    out = {}
    for f in np.unique(fam):
        if f == 'BENIGN': continue
        m = fam == f; out[f] = (100*float((p[m] >= thr).mean()), int(m.sum()))
    return out

def rule_scores(d, tr):
    """paper's rule baseline; returns a callable producing 0/1 predictions"""
    cols = ['Flow Pkts/s', 'Fwd Pkts/s', 'SYN Flag Cnt', 'Tot Fwd Pkts', 'Bwd Pkt Len Std', 'Flow IAT Max']; ci = [d.fi[c] for c in cols]
    ben = tr[d.y[tr] == 0]; thr = np.quantile(d.X[ben][:, ci].astype(np.float64), 0.99, axis=0)
    syn, dur = d.fi['SYN Flag Cnt'], d.fi['Flow Duration']
    def f(X): return (((X[:, ci] > thr).any(1)) | ((X[:, syn] > 0) & (X[:, dur] < 100))).astype(float)
    return f

class JL:
    """append-only json-lines store with resume: key -> record"""
    def __init__(self, name):
        os.makedirs(R, exist_ok=True); self.path = f'{R}/{name}.jsonl'; self.done = set()
        if os.path.exists(self.path):
            for l in open(self.path):
                try: self.done.add(json.loads(l)['key'])
                except Exception: pass
    def has(self, key): return key in self.done
    def add(self, key, **rec):
        rec['key'] = key
        with open(self.path, 'a') as f: f.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
        self.done.add(key)
