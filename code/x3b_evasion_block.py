"""X3b: evasion under the capture-aware split (primary protocol) and with transformation strengths that were NOT used in adversarial training
(slow 3 => factor x4... see TR2), LightGBM, seeds 1-3."""
import time
from emulate import *
store = JL('x3b_evasion_block')
TR1 = [('clean', 0, 0)] + [(f'slow{s}', s, 0) for s in (0.5, 1, 2, 4)] + [(f'pad{p}', 0, p) for p in (50, 100, 200, 400)] + [('slow2+pad100', 2, 100), ('slow4+pad400', 4, 400)]
TR2 = [('unseen_slow3', 3, 0), ('unseen_slow8', 8, 0), ('unseen_pad75', 0, 75), ('unseen_pad150', 0, 150), ('unseen_pad800', 0, 800), ('unseen_slow3+pad150', 3, 150)]
for seed in (1, 2, 3):
    d = Data('2017'); d.tr, d.te = block_split(d, seed); att_te = d.te[d.y[d.te] == 1]; ben_te = d.te[d.y[d.te] == 0]; att_tr = d.tr[d.y[d.tr] == 1]
    EV = {n: (d.X[att_te] if (s == 0 and p == 0) else evade(d, att_te, s, p)) for n, s, p in TR1 + TR2}
    rng = np.random.default_rng(seed); Xe = evasive_copies(d, att_tr, rng, share=0.2)
    for det in ('lgbm',):
        for variant in ('standard', 'adv_trained'):
            key = f'{det}|{variant}|{seed}'
            if store.has(key): continue
            t = time.time()
            if variant == 'standard': m = fit(det, d.X[d.tr], d.y[d.tr], seed=seed)
            else: m = fit(det, np.vstack([d.X[d.tr], Xe]), np.concatenate([d.y[d.tr], np.ones(len(Xe), int)]), seed=seed)
            rec = dict(det=det, variant=variant, seed=seed, fit_s=time.time() - t)
            pb = proba(m, d.X[ben_te]); rec['fpr'] = 100 * float((pb >= .5).mean())
            for n, _, _ in TR1 + TR2:
                pa = proba(m, EV[n]); rec[f'rec_{n}'] = 100 * float((pa >= .5).mean())
            store.add(key, **rec); print(key, round(rec['rec_clean'], 1), round(rec['rec_unseen_slow3+pad150'], 1), round(rec['fpr'], 3), flush=True)
print('X3b DONE')
