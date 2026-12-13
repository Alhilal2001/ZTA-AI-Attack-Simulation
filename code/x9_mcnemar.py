"""McNemar exact test (LightGBM vs XGBoost) on the discordant flow-level decisions of every partition (paper Sec. III-E, IV-C)."""
import sys, json, numpy as np; sys.path.insert(0, '.')
import core
from scipy.stats import binomtest
out = {}
for y in ('2017', '2018'):
    d = core.Data(y)
    for pr in ('random', 'block'):
        rows = []
        for s in range(1, 6):
            a = np.load(f'{core.R}/preds/{y}_{pr}_{s}_lgbm.npz'); b = np.load(f'{core.R}/preds/{y}_{pr}_{s}_xgb.npz')
            assert (a['te'] == b['te']).all()
            yt = d.y[a['te']]; ca = ((a['p'] >= 0.5) == yt); cb = ((b['p'] >= 0.5) == yt)
            n01 = int((ca & ~cb).sum()); n10 = int((~ca & cb).sum())
            p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
            rows.append(dict(seed=s, lgbm_only=n01, xgb_only=n10, p=p))
        out[f'{y}|{pr}'] = rows
json.dump(out, open(f'{core.R}/x9_mcnemar.json', 'w'), indent=1)
