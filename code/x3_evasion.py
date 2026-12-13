"""X3: evasion robustness and adversarial retraining on CIC-IDS2017 (multi-seed, random 70/30 splits)."""
import time
from emulate import *
store = JL('x3_evasion'); d_cache = {}
TR = [('clean', 0, 0)] + [(f'slow{s}', s, 0) for s in (0.5, 1, 2, 4)] + [(f'pad{p}', 0, p) for p in (50, 100, 200, 400)] + [('slow2+pad100', 2, 100), ('slow4+pad400', 4, 400)]
for seed in (1, 2, 3, 4, 5):
    d = Data('2017', split_seed=seed); att_te = d.te[d.y[d.te] == 1]; ben_te = d.te[d.y[d.te] == 0]; att_tr = d.tr[d.y[d.tr] == 1]
    EV = {n: (d.X[att_te] if (s == 0 and p == 0) else evade(d, att_te, s, p)) for n, s, p in TR}
    rng = np.random.default_rng(seed); Xe = evasive_copies(d, att_tr, rng, share=0.2)
    for det in ('lgbm', 'xgb') + (('rf',) if seed <= 3 else ()):
        for variant in ('standard', 'adv_trained'):
            key = f'{det}|{variant}|{seed}'
            if store.has(key): continue
            t = time.time()
            if variant == 'standard': m = fit(det, d.X[d.tr], d.y[d.tr], seed=seed)
            else: m = fit(det, np.vstack([d.X[d.tr], Xe]), np.concatenate([d.y[d.tr], np.ones(len(Xe), int)]), seed=seed)
            rec = dict(det=det, variant=variant, seed=seed, n_extra=0 if variant == 'standard' else int(len(Xe)), fit_s=time.time() - t)
            pb = proba(m, d.X[ben_te]); rec['fpr'] = 100 * float((pb >= .5).mean())
            pall = proba(m, d.X[d.te]); rec.update({f'clean_{k}': v for k, v in metrics(d.y[d.te], pall).items() if k in ('f1', 'acc', 'rec', 'prec', 'fpr')})
            for n, _, _ in TR:
                pa = proba(m, EV[n]); rec[f'rec_{n}'] = 100 * float((pa >= .5).mean())
                if n == 'slow4+pad400': rec['fam_worst'] = {f: 100 * float((pa[d.fam[att_te] == f] >= .5).mean()) for f in ATTACKS}
            store.add(key, **rec); print(key, round(rec['rec_slow2+pad100'], 1), round(rec['fpr'], 3), flush=True)
print('X3 DONE')
