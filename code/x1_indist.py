"""X1: in-distribution detection, multi-seed, two protocols: 'random' stratified 70/30 and 'block' (capture-aware, embargoed blocks)."""
import sys, time
from emulate import *
store = JL('x1_indist'); os.makedirs(f'{R}/preds', exist_ok=True)
plan = []
for seed in range(1, 11):
    for year in ('2017', '2018'): plan.append((year, 'random', seed))
for seed in range(1, 6):
    for year in ('2017', '2018'): plan.append((year, 'block', seed))
plan.sort(key=lambda t: (t[2] > 5, t[2], t[1] == 'block', t[0]))
for year, proto, seed in plan:
    if all(store.has(f'{year}|{proto}|{seed}|{m}') for m in ('rule', 'lgbm', 'xgb', 'rf')): continue
    t0 = time.time(); d = Data(year, split_seed=seed if proto == 'random' else None)
    if proto == 'block':
        tr, te = block_split(d, seed); d.tr, d.te = tr, te
    yte, fte = d.y[d.te], d.fam[d.te]
    for m in ('rule', 'lgbm', 'xgb', 'rf'):
        key = f'{year}|{proto}|{seed}|{m}'
        if store.has(key) or (m == 'rf' and seed > 5): continue
        t1 = time.time()
        if m == 'rule':
            f = rule_scores(d, d.tr); p = f(d.X[d.te]); tt = time.time() - t1; tm = time.time()
        else:
            mod = fit(m, d.X[d.tr], d.y[d.tr], seed=seed); tt = time.time() - t1; t2 = time.time(); p = proba(mod, d.X[d.te]); tm = t2
        rec = dict(year=year, proto=proto, seed=seed, model=m, n_tr=int(len(d.tr)), n_te=int(len(d.te)), n_te_att=int(yte.sum()), train_s=tt, test_s=time.time() - tm)
        rec.update(metrics(yte, p)); rec['fam_recall'] = per_family_recall(fte, yte, p)
        if m != 'rule': rec.update(tpr_at_fpr(yte, p)); rec.update(calib(yte, p))
        store.add(key, **rec)
        if seed <= 5 and m != 'rf': np.savez_compressed(f'{R}/preds/{year}_{proto}_{seed}_{m}.npz', p=p.astype(np.float32), te=d.te)
        print(key, round(rec['f1'], 2), round(rec['fpr'], 3), round(time.time() - t1), flush=True)
print('X1 DONE')
