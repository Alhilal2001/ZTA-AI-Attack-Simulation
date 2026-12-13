"""X7: closed loop through the policy engine. For each withheld family the live campaign (attack sessions) and the held-out benign flows (legitimate sessions)
are scored by the base detector and by the detector retrained with k feedback flows, and replayed through the deployable (lagged) policy engine."""
import time
from emulate import *
import policy as P_
store = JL('x7_closedloop'); d = Data('2017'); cur = [None]
for seed in (1, 2, 3):
    d.tr, d.te = block_split(d, seed)
    for fam in ATTACKS:
        for k in (0, 10, 50, 200):
            key = f'{seed}|{fam}|{k}'
            if store.has(key): continue
            r = feedback_run(d, fam, 'lgbm', k, seed, strategy='hard', ret=True)
            flows = np.concatenate([r['live'], r['ben']]); y = d.y[flows]; P = np.zeros(len(d.y), np.float32); P[r['live']] = r['pl']; P[r['ben']] = r['pb']
            out = dict(seed=seed, fam=fam, k=k, recall=r['recall'], fpr=r['fpr'])
            for scen in ('compromised', 'neutral'):
                Sl, att = P_.build_sessions(y, seed, P_.CFG, scen); S = np.where(Sl >= 0, flows[np.where(Sl >= 0, Sl, 0)], -1); ctx = P_.draw_context(Sl, att, seed, P_.CFG, scen)
                for nm, kw in (('full', dict(lag=True)), ('policies_only', dict(use_ml=False, use_r6=False))):
                    s_ = P_.summarize(P_.run(P, S, att, ctx, **kw)); out[f'{scen}_{nm}'] = {a: s_[a] for a in ('attack_success', 'containment', 'benign_friction', 'false_alarm', 'flows_to_revoke')}
            store.add(key, **out); print(key, round(r['recall'], 1), round(out['compromised_full']['attack_success'], 2), flush=True)
print('X7 DONE')
