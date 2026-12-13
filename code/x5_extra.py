"""X5: one-class/novelty baselines, calibration, near-duplicate leakage, cluster-bootstrap CIs, latency benchmark, MMD."""
import sys, time
from emulate import *
import policy as P_
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
store = JL('x5_extra'); QUICK = bool(os.environ.get('QUICK'))
def lg(X): return np.sign(X) * np.log1p(np.abs(X))
def stdz(Xtr, *Xs):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; return [(x - mu) / sd for x in (Xtr,) + Xs]
def thr_at(score_val, fpr=0.01): return float(np.quantile(score_val, 1 - fpr))

# ---------------- 5a one-class / novelty baselines (benign-only training; threshold = 99th pct of held-out benign score => 1% target FPR)
def oc_scores(name, Xb_fit, Xb_val, Xeval_list, seed=1):
    A = lg(Xb_fit.astype(np.float64)); V = lg(Xb_val.astype(np.float64)); E = [lg(x.astype(np.float64)) for x in Xeval_list]
    A, V, *E = stdz(A, V, *E); t = time.time()
    if name == 'iforest': m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=2).fit(A); f = lambda X: -m.score_samples(X)
    elif name == 'ocsvm':
        sub = A[np.random.default_rng(seed).choice(len(A), min(8000, len(A)), replace=False)]; m = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05).fit(sub); f = lambda X: -m.score_samples(X)
    elif name == 'lof':
        sub = A[np.random.default_rng(seed).choice(len(A), min(20000, len(A)), replace=False)]; m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=2).fit(sub); f = lambda X: -m.score_samples(X)
    elif name == 'autoenc':
        sub = A[np.random.default_rng(seed).choice(len(A), min(100000, len(A)), replace=False)]
        m = MLPRegressor(hidden_layer_sizes=(48, 12, 48), activation='relu', max_iter=25, batch_size=512, random_state=seed, early_stopping=False).fit(sub, sub)
        f = lambda X: ((m.predict(X) - X) ** 2).mean(1)
    fit_s = time.time() - t; sv = f(V); th = thr_at(sv); return [f(x) for x in E], th, fit_s
def oc_eval(year, proto, seed):
    d = Data(year, split_seed=seed if proto == 'random' else None)
    if proto == 'block': d.tr, d.te = block_split(d, seed)
    ben = d.tr[d.y[d.tr] == 0]; rng = np.random.default_rng(seed); ben = rng.permutation(ben); nv = max(len(ben) // 5, 1000); bval, bfit = ben[:nv], ben[nv:]
    if QUICK: bfit = bfit[:20000]
    te = d.te[::4] if QUICK else d.te
    for name in ('iforest', 'ocsvm', 'lof', 'autoenc'):
        key = f'OC|{year}|{proto}|{seed}|{name}'
        if store.has(key): continue
        (s,), th, fit_s = oc_scores(name, d.X[bfit], d.X[bval], [d.X[te]], seed); y = d.y[te]; p = (s > th).astype(float)
        r = metrics(y, p); r.update(tpr_at_fpr(y, (s - s.min()) / (s.max() - s.min() + 1e-12)))
        r['fam_recall'] = per_family_recall(d.fam[te], y, p); r['fit_s'] = fit_s; r['auc'] = float(roc_auc_score(y, s))
        store.add(key, year=year, proto=proto, seed=seed, model=name, **r); print(key, round(r['f1'], 1), round(r['fpr'], 2), flush=True)
def oc_transfer(seed=1):
    d17 = Data('2017', split_seed=seed); d18 = Data('2018', like=d17)
    ben = np.random.default_rng(seed).permutation(d17.tr[d17.y[d17.tr] == 0]); nv = len(ben) // 5; bval, bfit = ben[:nv], ben[nv:]
    te = np.concatenate([d18.tr, d18.te]); 
    if QUICK: te = te[::6]
    for name in ('iforest', 'ocsvm', 'lof', 'autoenc'):
        key = f'OCT|{seed}|{name}'
        if store.has(key): continue
        (s,), th, fit_s = oc_scores(name, d17.X[bfit], d17.X[bval], [d18.X[te]], seed); y = d18.y[te]; p = (s > th).astype(float)
        r = metrics(y, p); r['fam_recall'] = per_family_recall(d18.fam[te], y, p); r['auc'] = float(roc_auc_score(y, s))
        store.add(key, seed=seed, model=name, **r); print(key, round(r['f1'], 1), round(r['fpr'], 2), flush=True)

# ---------------- 5b calibration (in-distribution and 2017 -> 2018 transfer)
def calibration(seed):
    d17 = Data('2017', split_seed=seed); d18 = Data('2018', like=d17)
    tr = np.random.default_rng(seed).permutation(d17.tr); nv = int(0.2 * len(tr)); va, fi_ = tr[:nv], tr[nv:]
    for det in ('lgbm', 'xgb'):
        key = f'CAL|{seed}|{det}'
        if store.has(key): continue
        m = fit(det, d17.X[fi_], d17.y[fi_], seed=seed); pv = proba(m, d17.X[va]); yv = d17.y[va]
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(np.log(np.clip(pv, 1e-6, 1 - 1e-6) / (1 - np.clip(pv, 1e-6, 1 - 1e-6)))[:, None], yv)
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(pv, yv)
        platt = lambda p: lr.predict_proba(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None])[:, 1]
        rec = dict(seed=seed, det=det)
        for tag, X, y in (('in17', d17.X[d17.te], d17.y[d17.te]), ('x18', d18.X, d18.y)):
            p = proba(m, X)
            for cn, f in (('raw', lambda q: q), ('platt', platt), ('isotonic', iso.predict)):
                q = f(p); mm = metrics(y, q); rec[f'{tag}_{cn}'] = dict(ece=calib(y, q)['ece'], brier=calib(y, q)['brier'], f1=mm['f1'], fpr=mm['fpr'], rec=mm['rec'])
        store.add(key, **rec); print(key, flush=True)

# ---------------- 5c near-duplicate / correlated-flow leakage
def leakage(year, proto, seed, n_te=8000, n_tr=60000):
    key = f'LEAK|{year}|{proto}|{seed}'
    if store.has(key): return
    d = Data(year, split_seed=seed if proto == 'random' else None)
    if proto == 'block': d.tr, d.te = block_split(d, seed)
    z = np.load(f'{R}/preds/{year}_{proto}_{seed}_lgbm.npz'); assert (z['te'] == d.te).all(); p_all = np.zeros(len(d.y), np.float32); p_all[d.te] = z['p']
    rng = np.random.default_rng(seed); te = rng.choice(d.te, min(n_te, len(d.te)), replace=False); tr = rng.choice(d.tr, min(n_tr, len(d.tr)), replace=False)
    A, B = stdz(lg(d.X[tr].astype(np.float64)), lg(d.X[te].astype(np.float64))); 
    nn = NearestNeighbors(n_neighbors=1, algorithm='brute', n_jobs=2).fit(A); dist, ix = nn.kneighbors(B); dist = dist[:, 0]; same_lab = d.y[tr][ix[:, 0]] == d.y[te]
    # same-capture adjacency: nearest train neighbour taken from the same source file within +-2000 rows
    rec = dict(year=year, proto=proto, seed=seed, n=int(len(te)), q=[float(np.quantile(dist, q)) for q in (.01, .1, .25, .5, .75, .9)])
    for th in (0.01, 0.05, 0.1, 0.25): rec[f'share_nn<{th}'] = 100 * float((dist < th).mean())
    y = d.y[te]; pred = p_all[te] >= .5
    for nm, m in (('near<0.05', dist < .05), ('far>=0.05', dist >= .05)):
        if m.sum() > 0:
            tpm = (y[m] == 1); rec[f'{nm}_n'] = int(m.sum()); rec[f'{nm}_err'] = 100 * float((pred[m] != y[m]).mean()); rec[f'{nm}_nn_label_agree'] = 100 * float(same_lab[m].mean())
    store.add(key, **rec); print(key, rec['share_nn<0.05'], flush=True)

# ---------------- 5g cluster (block) bootstrap CIs from saved predictions
def cboot(year, proto, seed, det, B=300):
    key = f'CB|{year}|{proto}|{seed}|{det}'
    if store.has(key): return
    df = pd.read_parquet(f'{D}/working_{year}.parquet', columns=['family', 'row', 'source_file']); z = np.load(f'{R}/preds/{year}_{proto}_{seed}_{det}.npz'); te = z['te']; p = z['p']
    y = (df['family'].values[te] != 'BENIGN').astype(int); cl = pd.factorize(df['source_file'].values[te].astype(str) + '_' + (df['row'].values[te] // 2000).astype(str))[0]; ncl = cl.max() + 1
    pred = (p >= .5).astype(int)
    TP = np.bincount(cl, weights=(pred * y), minlength=ncl); FP = np.bincount(cl, weights=(pred * (1 - y)), minlength=ncl); FN = np.bincount(cl, weights=((1 - pred) * y), minlength=ncl); TN = np.bincount(cl, weights=((1 - pred) * (1 - y)), minlength=ncl)
    def f(tp, fp, fn, tn): return 100 * 2 * tp / max(2 * tp + fp + fn, 1), 100 * fp / max(fp + tn, 1), 100 * tp / max(tp + fn, 1)
    pt = f(TP.sum(), FP.sum(), FN.sum(), TN.sum()); rng = np.random.default_rng(0); bs = []
    for _ in range(B):
        c = rng.integers(0, ncl, ncl); bs.append(f(TP[c].sum(), FP[c].sum(), FN[c].sum(), TN[c].sum()))
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    # naive (iid flow) bootstrap for comparison
    n = len(y); nb = []; 
    for _ in range(100):
        i = rng.integers(0, n, n); tp = (pred[i] * y[i]).sum(); fp = (pred[i] * (1 - y[i])).sum(); fn = ((1 - pred[i]) * y[i]).sum(); tn = ((1 - pred[i]) * (1 - y[i])).sum(); nb.append(f(tp, fp, fn, tn))
    nb = np.array(nb); nlo, nhi = np.percentile(nb, [2.5, 97.5], axis=0)
    store.add(key, year=year, proto=proto, seed=seed, det=det, n_clusters=int(ncl), f1=pt[0], fpr=pt[1], rec=pt[2], f1_ci=[lo[0], hi[0]], fpr_ci=[lo[1], hi[1]], rec_ci=[lo[2], hi[2]], f1_ci_iid=[nlo[0], nhi[0]], fpr_ci_iid=[nlo[1], nhi[1]]); print(key, flush=True)

# ---------------- 5d latency benchmark
def latency(seed=1):
    d = Data('2017', split_seed=seed); Xte = d.X[d.te]
    for det in ('lgbm', 'xgb', 'rf'):
        key = f'LAT|{det}'
        if store.has(key): continue
        m = fit(det, d.X[d.tr], d.y[d.tr], seed=seed)
        try: m.set_params(n_jobs=1)
        except Exception: pass
        t = time.perf_counter(); _ = proba(m, Xte); batch = time.perf_counter() - t
        lat = []
        for i in range(300):
            x = Xte[i:i + 1]; t = time.perf_counter(); proba(m, x); lat.append((time.perf_counter() - t) * 1e3)
        # full authorization = score one completed flow + evaluate the policy for a one-request session
        ctxS = np.array([[0]]); att = np.array([False]); Pm = np.array([0.1], np.float32)
        Sl, at = P_.build_sessions(np.zeros(1, int), 1, P_.CFG, 'compromised', 1, 1); ctx = P_.draw_context(Sl, at, 1, P_.CFG)
        pl = []
        for i in range(300):
            x = Xte[i:i + 1]; t = time.perf_counter(); pp = proba(m, x); P_.run(pp.astype(np.float32), Sl, at, ctx); pl.append((time.perf_counter() - t) * 1e3)
        store.add(key, det=det, n_batch=int(len(Xte)), batch_s=batch, flows_per_s=len(Xte) / batch, single_ms_median=float(np.median(lat)), single_ms_p95=float(np.percentile(lat, 95)),
                  auth_ms_median=float(np.median(pl)), auth_ms_p95=float(np.percentile(pl, 95)), cpu='2 vCPU cloud container, n_jobs=1'); print(key, flush=True)

# ---------------- 5e' MMD of a withheld family against the other attack families (LOAFO difficulty) and the benign-halves check
def mmd_loafo():
    d = Data('2017'); rng = np.random.default_rng(0); att = np.where(d.y == 1)[0]
    for fam in ATTACKS + ['BENIGN-halves']:
        key = f'MMDF|{fam}'
        if store.has(key): continue
        if fam == 'BENIGN-halves':
            b = rng.permutation(np.where(d.y == 0)[0]); a, z = b[:1500], b[1500:3000]
        else:
            a = np.where(d.fam == fam)[0]; z = att[(d.fam[att] != fam) & (d.fam[att] != 'Infiltration')]
            a = rng.choice(a, min(1500, len(a)), replace=False); z = rng.choice(z, 1500, replace=False)
        A, B = stdz(lg(d.X[a].astype(np.float64)), lg(d.X[z].astype(np.float64))); med = np.median(((A[:500, None] - B[None, :500]) ** 2).sum(-1)); g = 1 / med
        store.add(key, group=fam, n_x=int(len(a)), n_z=int(len(z)), mmd2=mmd2(A, B, g), gamma=float(g)); print(key, flush=True)

# ---------------- 5e MMD 2017 vs 2018
def mmd2(A, B, gamma):
    def k(X, Y): 
        xx = (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2 * X @ Y.T; return np.exp(-gamma * xx)
    return float(k(A, A).mean() + k(B, B).mean() - 2 * k(A, B).mean())
def mmd():
    d17 = Data('2017'); d18 = Data('2018', like=d17); rng = np.random.default_rng(0)
    for grp in ('BENIGN',) + tuple(ATTACKS) + ('Infiltration',):
        key = f'MMD|{grp}'
        if store.has(key): continue
        a = np.where(d17.fam == grp)[0]; b = np.where(d18.fam == grp)[0]
        if len(a) < 50 or len(b) < 50: continue
        a = rng.choice(a, min(3000, len(a)), replace=False); b = rng.choice(b, min(3000, len(b)), replace=False)
        A, B = stdz(lg(d17.X[a].astype(np.float64)), lg(d18.X[b].astype(np.float64))); 
        med = np.median(((A[:500, None] - B[None, :500]) ** 2).sum(-1)); gamma = 1 / med
        store.add(key, group=grp, n17=int(len(a)), n18=int(len(b)), mmd2=mmd2(A, B, gamma), gamma=float(gamma)); print(key, flush=True)

if __name__ == '__main__':
    parts = sys.argv[1:] or ['cboot', 'leak', 'mmd', 'cal', 'oc', 'oct']
    for p in parts:
        if p == 'cboot':
            for proto in ('random', 'block'):
                for year in ('2017', '2018'):
                    for seed in (1, 2, 3):
                        for det in ('lgbm', 'xgb'): cboot(year, proto, seed, det)
        if p == 'leak':
            for year in ('2017', '2018'):
                for proto in ('random', 'block'): leakage(year, proto, 1)
        if p == 'lat': latency()
        if p == 'mmd': mmd(); mmd_loafo()
        if p == 'cal':
            for s in (1, 2, 3): calibration(s)
        if p == 'oc':
            for year in ('2017', '2018'):
                for proto in ('random', 'block'): oc_eval(year, proto, 1)
        if p == 'oct': oc_transfer(1)
    print('X5 DONE')
