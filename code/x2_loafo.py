"""X2: LOAFO campaigns on CIC-IDS2017 (E2/E3) with multiple seeds, six feedback-selection strategies, label noise / incomplete feedback.
Saves attack probabilities of live and benign test flows (k=0 and k=50, hard) for the closed-loop policy experiment."""
import sys, time
from emulate import *
QUICK = bool(os.environ.get('QUICK'))
store = JL('x2_loafo' if PROTO == 'block' else 'x2_loafo_random'); os.makedirs(f'{R}/preds', exist_ok=True)
d = Data('2017'); cur_split = [None]
def set_split(seed):
    if PROTO == 'block':
        if cur_split[0] != seed: d.tr, d.te = block_split(d, seed); cur_split[0] = seed; bases.clear()
bases = {}
KS_MAIN = [10, 25, 50, 100, 200]; KS_STRAT = [10, 50, 200]
def jobs():
    for seed in (1, 2, 3): yield ('hard', seed, KS_MAIN, ('lgbm', 'xgb') if seed == 1 else ('lgbm',))
    for seed in (1, 2):
        for st in ('random', 'uncertainty', 'coreset', 'cluster_hard'): yield (st, seed, KS_STRAT, ('lgbm',))
    for seed in (1, 2): yield ('density', seed, KS_STRAT, ('lgbm',))
    for seed in (1, 2): yield ('noise', seed, [50], ('lgbm',))
    for seed in (4, 5): yield ('hard', seed, KS_MAIN, ('lgbm',))
def get_base(det, fam, seed):
    kk = (det, fam, seed)
    if kk not in bases:
        if len(bases) > 12: bases.clear()
        tr, pool, live, ben = campaign(d, fam, seed); t = time.time(); bases[kk] = (fit(det, d.X[tr], d.y[tr], seed=seed), time.time() - t)
    return bases[kk]
for st, seed, ks, dets in jobs():
    set_split(seed)
    for fam in ATTACKS:
        for det in dets:
            todo = []
            if st == 'noise':
                for tag, nz, fr in (('noise0.1', .1, 1.0), ('noise0.2', .2, 1.0), ('noise0.3', .3, 1.0), ('frac0.5', 0, .5), ('frac0.25', 0, .25)):
                    if not store.has(f'{st}|{tag}|{seed}|{fam}|{det}|50'): todo.append((tag, 50, nz, fr))
            else:
                for k in ([0] if st == 'hard' else []) + ks:
                    if not store.has(f'{st}|{seed}|{fam}|{det}|{k}'): todo.append((st, k, 0.0, 1.0))
            if not todo: continue
            base, tb = get_base(det, fam, seed)
            for tag, k, nz, fr in todo:
                strategy = 'hard' if tag.startswith(('noise', 'frac')) else tag
                t = time.time(); r = feedback_run(d, fam, det, k, seed, strategy=strategy, base=base, label_noise=nz, label_frac=fr)
                key = f'{st}|{tag}|{seed}|{fam}|{det}|{k}' if st == 'noise' else f'{st}|{seed}|{fam}|{det}|{k}'
                store.add(key, strategy=tag if st == 'noise' else st, seed=seed, fam=fam, det=det, k=k, retrain_s=(time.time() - t) if k > 0 else tb, **r)
                if st == 'hard' and k in (0, 50) and seed <= 3 and det == 'lgbm':     # keep scores for the closed-loop policy experiment
                    pass
            print(st, seed, fam, det, flush=True)
print('X2 DONE')
