"""X8: TreeSHAP (LightGBM built-in pred_contrib) global importance, capture-aware split seed 1, CIC-IDS2017; also top features per attack family."""
import sys; from core import *
d = Data('2017'); d.tr, d.te = block_split(d, 1)
m = fit('lgbm', d.X[d.tr], d.y[d.tr], seed=1)
rng = np.random.default_rng(1); te = rng.choice(d.te, 4000, replace=False)
C = m.booster_.predict(d.X[te].astype(np.float32), pred_contrib=True)[:, :-1]
imp = np.abs(C).mean(0); order = np.argsort(-imp)
res = dict(features=[d.feats[i] for i in order], mean_abs_shap=[float(imp[i]) for i in order])
fam = {}
for f in ['DoS/DDoS', 'BruteForce', 'WebAttack', 'PortScan', 'Bot']:
    ii = np.where(d.fam[te] == f)[0]
    if len(ii) < 20: continue
    a = np.abs(C[ii]).mean(0); o = np.argsort(-a)[:5]; fam[f] = [(d.feats[i], float(a[i])) for i in o]
res['per_family_top5'] = fam
save('x8_shap', res); print([(res['features'][i], round(res['mean_abs_shap'][i], 3)) for i in range(10)])
