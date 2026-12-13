from mt_common import *
import numpy as np
from scipy import stats
def holm(ps):
    ps=np.asarray(ps); o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for rank,i in enumerate(o):
        run=max(run,(m-rank)*ps[i]); adj[i]=min(1,run)
    return adj
rows = load('x1_indist'); M = Macros()
YN = {'2017': 'CIC-IDS2017', '2018': 'CSE-CIC-IDS2018'}; PN = {'random': 'Random 70/30', 'block': 'Capture-aware'}; MN = {'lgbm': 'LightGBM', 'xgb': 'XGBoost', 'rf': 'Random forest', 'rule': 'Rule baseline'}
def S(y, p, m): return [r for r in rows if r['year'] == y and r['proto'] == p and r['model'] == m]
body = []
for y in ('2017', '2018'):
    for p in ('random', 'block'):
        for i, m in enumerate(('lgbm', 'xgb', 'rf', 'rule')):
            s = S(y, p, m)
            if not s: continue
            body.append([f'{YN[y]}, {PN[p].lower()}' if i == 0 else '', MN[m], str(len(s)), fmt([r['prec'] for r in s]), fmt([r['rec'] for r in s]), fmt([r['f1'] for r in s]), fmt([r['fpr'] for r in s]), fmt([r.get('tpr@fpr0.01') for r in s], 1), fmt([(r['pr_auc'] * 100 if r.get('pr_auc') is not None else None) for r in s], 2)])
            tag = f"{'a' if y=='2017' else 'b'}{p}{m}"
            M.add(f'fone{tag}', num([r['f1'] for r in s])); M.add(f'fpr{tag}', num([r['fpr'] for r in s])); M.add(f'rec{tag}', num([r['rec'] for r in s])); M.add(f'prec{tag}', num([r['prec'] for r in s]))
            M.add(f'tprone{tag}', num([r.get('tpr@fpr0.01') for r in s], 1)); M.add(f'fonec{tag}', fmt([r['f1'] for r in s])); M.add(f'fonesd{tag}', f"{np.std([r['f1'] for r in s], ddof=1):.2f}" if len(s) > 1 else '--')
            M.add(f'n{tag}', len(s)); M.add(f'ece{tag}', f"{np.mean([r.get('ece', float('nan')) for r in s]):.4f}"); M.add(f'brier{tag}', f"{np.mean([r.get('brier', float('nan')) for r in s]):.4f}")
    body.append('MID')
write('tab_indist', booktab(9, body[:-1], ['Dataset, protocol', 'Detector', 'Seeds', 'Precision', 'Recall', '$F_1$', 'FPR', 'TPR@1\\%FPR', 'PR-AUC'], align='llcccccrc'.replace('r', 'c')))
# per-family recall
FAMS = ['BENIGN', 'DoS/DDoS', 'BruteForce', 'WebAttack', 'PortScan', 'Bot', 'Infiltration']
body = []
for y in ('2017', '2018'):
    for p in ('random', 'block'):
        for i, m in enumerate(('lgbm', 'xgb')):
            s = S(y, p, m)
            if not s: continue
            row = [f'{YN[y]}, {PN[p].lower()}' if i == 0 else '', MN[m]]
            for f in FAMS[1:]:
                v = [r['fam_recall'][f][0] for r in s if f in r['fam_recall']]
                row.append(fmt(v, 1, ci=False) if v else '--')
            body.append(row)
    body.append('MID')
write('tab_famrecall', booktab(8, body[:-1], ['Dataset, protocol', 'Detector'] + FAMS[1:], align='llcccccc'))
# protocol gap and statistical tests
tests = []
for y in ('2017', '2018'):
    for m in ('lgbm', 'xgb', 'rf'):
        a = {r['seed']: r['f1'] for r in S(y, 'random', m)}; b = {r['seed']: r['f1'] for r in S(y, 'block', m)}
        k = sorted(set(a) & set(b))
        if len(k) >= 2:
            d = np.array([a[i] - b[i] for i in k]); t, p = stats.ttest_1samp(d, 0)
            tests.append((f'{YN[y]}: {MN[m]}, random vs capture-aware $F_1$', len(k), d.mean(), d.std(ddof=1), p))
    for p_ in ('random', 'block'):
        a = {r['seed']: r['f1'] for r in S(y, p_, 'lgbm')}; b = {r['seed']: r['f1'] for r in S(y, p_, 'xgb')}; k = sorted(set(a) & set(b))
        if len(k) >= 2:
            d = np.array([a[i] - b[i] for i in k]); t, p = stats.ttest_1samp(d, 0)
            tests.append((f'{YN[y]}, {PN[p_].lower()}: LightGBM vs XGBoost $F_1$', len(k), d.mean(), d.std(ddof=1), p))
if tests:
    adj = holm([t[4] for t in tests])
    body = [[t[0], str(t[1]), f'{t[2]:+.2f}', f'{t[3]:.2f}', f'{t[4]:.3g}', f'{a:.3g}'] for t, a in zip(tests, adj)]
    write('tab_tests', booktab(6, body, ['Comparison (paired over seeds)', 'Seeds', 'Mean difference', 'SD', '$p$', '$p$ (Holm)'], align='lccccc'))
    for t, a in zip(tests, adj):
        key = ''.join(c for c in t[0] if c.isalpha())[:40]
for y, t in (('2017', 'a'), ('2018', 'b')):
    for m in ('lgbm', 'xgb'):
        a = S(y, 'random', m); b = S(y, 'block', m)
        if a and b: M.add(f'gap{t}{m}', f"{np.mean([r['f1'] for r in a]) - np.mean([r['f1'] for r in b]):.1f}")
M.write(f'{OUT}/macros_indist.tex'); print('ok', len(M.d), len(tests))
