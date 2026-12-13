"""X6: transfer 2017 -> 2018 (E6) with the paper's feedback loop and the false-positive-constrained mechanisms asked for by the examiner:
V0 paper loop | V1 attack-only feedback | V2 gate (validation gate + rollback) | V3 threshold re-fit | V4 benign anchor | V5 anchor+gate+threshold (FPR-constrained)
plus label-noise / incomplete-feedback tests and a multi-round gate/rollback trajectory."""
import sys, time
from emulate import *
FAM18 = ['Bot', 'BruteForce', 'DoS/DDoS', 'Infiltration', 'WebAttack']
QUICK = bool(os.environ.get('QUICK')); KSALL = [10] if QUICK else [10, 25, 50, 100, 200]; OMEGA = 5.0; N_VAL = 5000; N_ANCHOR = 2000; FPR_TARGET = 1.0
PROTO = os.environ.get('PROTO', 'block'); store = JL('x6_transfer' if PROTO == 'block' else 'x6_transfer_random')

def ev(d, X, y, fam, p, thr=0.5):
    m = metrics(y, p, thr); m['fam_recall'] = per_family_recall(fam, y, p, thr)
    m.update({k: v for k, v in tpr_at_fpr(y, p).items()}); return m

def build_feedback(d18, pool, p_pool, k, rng, strategy='hard', benign='hard', anchor=None):
    """attack flows: k per family chosen by `strategy`; benign: 2k flows with highest attack score ('hard') as in the paper."""
    Sa = []
    for f in FAM18:
        ii = pool[d18.fam[pool] == f]
        if len(ii) == 0: continue
        pf = p_pool[np.searchsorted(pool, ii)]; pos = select(strategy, pf, d18, ii, k, rng); Sa.append(ii[pos])
    Sa = np.concatenate(Sa); idx = [Sa]; lab = [np.ones(len(Sa), int)]
    if benign == 'hard':
        bi = pool[d18.y[pool] == 0]; pb = p_pool[np.searchsorted(pool, bi)]; Sb = bi[np.argsort(-pb, kind='stable')[:2 * k]]; idx.append(Sb); lab.append(np.zeros(len(Sb), int))
    return np.concatenate(idx), np.concatenate(lab)

def train_with(det, d17, d18, idx, lab, seed, anchor=None, w_anchor=1.0, noise=0.0, frac=1.0, rng=None):
    if frac < 1.0:
        keep = rng.random(len(idx)) < frac; idx, lab = idx[keep], lab[keep]
    if noise > 0: lab = np.where(rng.random(len(idx)) < noise, 1 - lab, lab)
    X = [d17.X[d17.tr], d18.X[idx]]; y = [d17.y[d17.tr], lab]; w = [np.ones(len(d17.tr)), np.full(len(idx), OMEGA)]
    if anchor is not None: X.append(d18.X[anchor]); y.append(np.zeros(len(anchor), int)); w.append(np.full(len(anchor), w_anchor))
    return fit(det, np.vstack(X), np.concatenate(y), np.concatenate(w), seed=seed)

def run(seed):
    d17 = Data('2017'); d18 = Data('2018', split_seed=seed, like=d17)
    if PROTO == 'block': d18.tr, d18.te = block_split(d18, seed)      # capture-aware split of the new network (pool = train blocks, test = held-out blocks)
    pool, te = np.sort(d18.tr), np.sort(d18.te); yte, fte = d18.y[te], d18.fam[te]
    rng = np.random.default_rng(seed); ben_pool = pool[d18.y[pool] == 0]
    perm = rng.permutation(len(ben_pool)); val = ben_pool[perm[:N_VAL]]; anchor = ben_pool[perm[N_VAL:N_VAL + N_ANCHOR]]   # disjoint: validation vs anchor
    for det in (('lgbm',) if QUICK else (('lgbm', 'xgb') if seed == 1 else ('lgbm',))):
        t0 = time.time(); base = fit(det, d17.X[d17.tr], d17.y[d17.tr], seed=seed); p_pool = proba(base, d18.X[pool]); p_te0 = proba(base, d18.X[te]); p_val0 = proba(base, d18.X[val])
        key = f'{seed}|{det}|base'
        if not store.has(key): store.add(key, seed=seed, det=det, variant='base', k=0, **ev(d18, None, yte, fte, p_te0), train_s=time.time() - t0)
        thr0 = float(np.quantile(p_val0, 0.99))
        KS = KSALL if det == 'lgbm' else [10, 50, 200]
        for k in KS:
            rk = np.random.default_rng(seed * 1000 + k)
            idx, lab = build_feedback(d18, pool, p_pool, k, rk)                       # paper loop feedback
            idxA, labA = build_feedback(d18, pool, p_pool, k, rk, benign=None)        # attack only
            need = [f'{seed}|{det}|{v}|{k}' for v in ('V0', 'V1', 'V2', 'V3', 'V4', 'V5')]
            if all(store.has(x) for x in need): continue
            t1 = time.time(); m0 = train_with(det, d17, d18, idx, lab, seed); tt0 = time.time() - t1
            p0 = proba(m0, d18.X[te]); pv0 = proba(m0, d18.X[val])
            fv0 = 100 * float((pv0 >= 0.5).mean()); acc0 = fv0 <= FPR_TARGET
            if not store.has(need[0]): store.add(need[0], seed=seed, det=det, variant='V0', k=k, val_fpr=fv0, retrain_s=tt0, **ev(d18, None, yte, fte, p0))
            # V2 gate: accept the candidate only if its FPR on held-out benign validation flows is <= 1%, otherwise roll back to the previous (base) model
            pg = p0 if acc0 else p_te0
            if not store.has(need[2]): store.add(need[2], seed=seed, det=det, variant='V2', k=k, accepted=bool(acc0), val_fpr=fv0, **ev(d18, None, yte, fte, pg))
            # V3 threshold re-fit at the 99th percentile of benign validation scores of the candidate model
            t3 = float(np.quantile(pv0, 0.99)); t3 = max(t3, 0.5)
            if not store.has(need[3]): store.add(need[3], seed=seed, det=det, variant='V3', k=k, thr=t3, **ev(d18, None, yte, fte, p0, t3))
            if not store.has(need[1]):
                m1 = train_with(det, d17, d18, idxA, labA, seed); p1 = proba(m1, d18.X[te]); store.add(need[1], seed=seed, det=det, variant='V1', k=k, **ev(d18, None, yte, fte, p1))
            m4 = train_with(det, d17, d18, idx, lab, seed, anchor=anchor); p4 = proba(m4, d18.X[te]); pv4 = proba(m4, d18.X[val])
            if not store.has(need[4]): store.add(need[4], seed=seed, det=det, variant='V4', k=k, val_fpr=100 * float((pv4 >= 0.5).mean()), **ev(d18, None, yte, fte, p4))
            # V5: anchor + threshold re-fit (99th percentile of validation scores, never below 0.5) + gate (fallback to the previous model if the target is still violated)
            t5 = max(float(np.quantile(pv4, 0.99)), 0.5); fv5 = 100 * float((pv4 >= t5).mean()); acc5 = fv5 <= FPR_TARGET
            p5, thr5 = (p4, t5) if acc5 else (p_te0, 0.5)
            if not store.has(need[5]): store.add(need[5], seed=seed, det=det, variant='V5', k=k, accepted=bool(acc5), thr=thr5, val_fpr=fv5, **ev(d18, None, yte, fte, p5, thr5))
            print(seed, det, k, 'V0 f1/fpr', round(store_last(store, need[0], 'f1'), 1), round(store_last(store, need[0], 'fpr'), 2), 'V5', round(store_last(store, need[5], 'f1'), 1), round(store_last(store, need[5], 'fpr'), 2), round(time.time() - t0), flush=True)
        # upper reference: retrain on 2017 train + the whole 2018 pool (full supervision in the new network)
        key = f'{seed}|{det}|ref_full'
        if seed <= 3 and det == 'lgbm' and not QUICK and not store.has(key):
            m = fit(det, np.vstack([d17.X[d17.tr], d18.X[pool]]), np.concatenate([d17.y[d17.tr], d18.y[pool]]), seed=seed); p = proba(m, d18.X[te])
            store.add(key, seed=seed, det=det, variant='ref_full', k=0, **ev(d18, None, yte, fte, p))
        # label noise / incomplete feedback at k = 50 for the constrained variant V5 (and V0 for comparison)
        if seed <= 3 and det == 'lgbm' and not QUICK:
            k = 50; rk = np.random.default_rng(seed * 1000 + k); idx, lab = build_feedback(d18, pool, p_pool, k, rk)
            for tag, nz, fr in (('noise0.1', .1, 1.0), ('noise0.2', .2, 1.0), ('noise0.3', .3, 1.0), ('frac0.5', 0, .5), ('frac0.25', 0, .25)):
                key = f'{seed}|{det}|{tag}'
                if store.has(key): continue
                rr = np.random.default_rng(seed * 77 + int(100 * (nz + fr)))
                m = train_with(det, d17, d18, idx, lab, seed, anchor=anchor, noise=nz, frac=fr, rng=rr); p = proba(m, d18.X[te]); pv = proba(m, d18.X[val])
                t5 = max(float(np.quantile(pv, 0.99)), 0.5); acc = 100 * float((pv >= t5).mean()) <= FPR_TARGET
                pp, th = (p, t5) if acc else (p_te0, 0.5)
                store.add(key, seed=seed, det=det, variant=tag, k=k, accepted=bool(acc), thr=th, **ev(d18, None, yte, fte, pp, th))
        # multi-round trajectory with gate/rollback, 5 rounds x 50 feedback flows per family (paper loop with / without the gate)
        if seed <= 3 and det == 'lgbm' and not QUICK:
            for gate in (False, True):
                key = f'{seed}|{det}|traj_gate{int(gate)}'
                if store.has(key): continue
                cur = base; hist = []; fb_idx = np.zeros(0, int); fb_lab = np.zeros(0, int)
                for rnd in range(1, 6):
                    p_cur = proba(cur, d18.X[pool]); rk = np.random.default_rng(seed * 31 + rnd)
                    ii, ll = build_feedback(d18, pool, p_cur, 50, rk); fb_idx = np.concatenate([fb_idx, ii]); fb_lab = np.concatenate([fb_lab, ll])
                    cand = train_with(det, d17, d18, fb_idx, fb_lab, seed); pv = proba(cand, d18.X[val]); fv = 100 * float((pv >= 0.5).mean())
                    ok = (not gate) or fv <= FPR_TARGET
                    if ok: cur = cand
                    else: fb_idx, fb_lab = fb_idx[:-len(ii)], fb_lab[:-len(ii)]      # rollback: discard this round's feedback and keep the previous model
                    pt = proba(cur, d18.X[te]); mt = metrics(yte, pt); hist.append(dict(round=rnd, accepted=bool(ok), val_fpr=fv, f1=mt['f1'], recall=mt['rec'], fpr=mt['fpr']))
                store.add(key, seed=seed, det=det, variant=f'traj_gate{int(gate)}', rounds=hist)
def store_last(store, key, field):
    for l in open(store.path):
        r = json.loads(l)
        if r['key'] == key: return r[field]
if __name__ == '__main__':
    for s in ([1] if QUICK else range(1, 4)): run(s)
    print('X6 DONE')
