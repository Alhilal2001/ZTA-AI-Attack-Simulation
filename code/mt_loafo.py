from mt_common import *
from scipy import stats
rows = load('x2_loafo'); ex = load('x5_extra'); M = Macros()
FAMS = ['DoS/DDoS', 'BruteForce', 'WebAttack', 'PortScan', 'Bot']; SN = {'DoS/DDoS': 'DoS/DDoS', 'BruteForce': 'BruteForce', 'WebAttack': 'WebAttack', 'PortScan': 'PortScan', 'Bot': 'Bot'}
def S(st, det='lgbm', fam=None, k=None, seeds=None): return [r for r in rows if r['strategy'] == st and r['det'] == det and (fam is None or r['fam'] == fam) and (k is None or r['k'] == k) and (seeds is None or r['seed'] in seeds)]
def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(o): run = max(run, (m - rank) * ps[i]); adj[i] = min(1, run)
    return adj
mmdf = {r['key'].split('|')[1]: r['mmd2'] for r in ex if r['key'].startswith('MMDF|')}
# --- base recall of withheld families + MMD
body = []; xs = []; ys = []
for f in FAMS:
    s = S('hard', 'lgbm', f, 0); x = S('hard', 'xgb', f, 0)
    if not s: continue
    mm = mmdf.get(f); body.append([f, str(len(s)), fmt([r['recall'] for r in s], 1), num([r['recall'] for r in x], 1) if x else '--', num([r['fpr'] for r in s], 2), f'{mm:.3f}' if mm is not None else '--'])
    if mm is not None: xs.append(mm); ys.append(np.mean([r['recall'] for r in s]))
    M.add(f'lo{f.replace("/", "")}Base', num([r['recall'] for r in s], 1))
allb = [r['recall'] for r in S('hard', 'lgbm', None, 0)]
body.append(['Mean over families', '', num(allb, 1), '', '', ''])
write('tab_loafo_base', booktab(6, body, ['Withheld family', 'Seeds', 'Recall, LightGBM (\\%)', 'Recall, XGBoost (\\%, seed 1)', 'Benign FPR (\\%)', 'MMD$^2$ to other attacks'], align='lccccc'))
M.add('loBaseMean', num(allb, 1)); M.add('loBaseN', len(allb))
M.add('loBelowHalf', str(sum(np.mean([r['recall'] for r in S('hard', 'lgbm', f, 0)]) < 50 for f in FAMS if S('hard', 'lgbm', f, 0))))
if len(xs) >= 4:
    rho, p = stats.spearmanr(xs, ys); M.add('loRho', f'{rho:+.2f}'); M.add('loRhoP', f'{p:.2f}'); M.add('loRhoN', len(xs))
# --- recall vs k (hard)
KS = [0, 10, 25, 50, 100, 200]; body = []
for f in FAMS + ['mean']:
    row = [f if f != 'mean' else 'Mean over families']
    for k in KS:
        s = S('hard', 'lgbm', None if f == 'mean' else f, k)
        row.append(fmt([r['recall'] for r in s], 1, ci=False) if s else '--')
    body.append(row)
row = ['Benign FPR (\\%)']
for k in KS:
    s = S('hard', 'lgbm', None, k); row.append(num([r['fpr'] for r in s], 2) if s else '--')
body.append(row)
write('tab_loafo_k', booktab(7, body, ['Withheld family'] + [f'$k={k}$' for k in KS], align='lcccccc'))
for k in KS:
    s = S('hard', 'lgbm', None, k)
    if s: M.add(f'loK{ {0:"Z",10:"A",25:"B",50:"C",100:"D",200:"E"}[k] }Rec', num([r['recall'] for r in s], 1)); M.add(f'loK{ {0:"Z",10:"A",25:"B",50:"C",100:"D",200:"E"}[k] }Fpr', num([r['fpr'] for r in s], 2))
# fractions of families reaching >=80% recall at k=200
for k in (50, 200):
    fm = [np.mean([r['recall'] for r in S('hard', 'lgbm', f, k)]) for f in FAMS if S('hard', 'lgbm', f, k)]
    M.add(f'loAboveEighty{ {50:"C",200:"E"}[k] }', str(sum(x >= 80 for x in fm)))
# --- strategies (seeds 1-2, lgbm)
STR = [('hard', 'Hard positives (earlier loop)'), ('random', 'Random'), ('uncertainty', 'Uncertainty'), ('coreset', 'Core-set ($k$-center)'), ('cluster_hard', 'Cluster-hard'), ('density', 'Cluster-center (density)')]
sd = (1, 2); body = []; tests = []
base_r = {(r['fam'], r['seed']): r['recall'] for r in S('hard', 'lgbm', None, 0, sd)}
for st, n in STR:
    row = [n]
    for k in (10, 50, 200):
        s = S(st, 'lgbm', None, k, sd); row.append(fmt([r['recall'] for r in s], 1, ci=False) if s else '--')
        M.add(f'st{st.replace("_", "")}K{ {10:"A",50:"C",200:"E"}[k] }', num([r['recall'] for r in s], 1))
    body.append(row)
    for k in (10, 50, 200):
        if st == 'random': continue
        a = {(r['fam'], r['seed']): r['recall'] for r in S(st, 'lgbm', None, k, sd)}; b = {(r['fam'], r['seed']): r['recall'] for r in S('random', 'lgbm', None, k, sd)}
        kk = sorted(set(a) & set(b))
        if len(kk) >= 4:
            d = np.array([a[i] - b[i] for i in kk]); t, p = stats.ttest_1samp(d, 0); tests.append((st, k, len(kk), d.mean(), p))
write('tab_strat', booktab(4, body, ['Selection strategy', '$k=10$', '$k=50$', '$k=200$'], align='lccc'))
if tests:
    adj = holm([t[4] for t in tests]); body = [[dict(STR)[t[0]], str(t[1]), str(t[2]), f'{t[3]:+.1f}', f'{t[4]:.3g}', f'{a:.3g}'] for t, a in zip(tests, adj)]
    write('tab_strat_tests', booktab(6, body, ['Strategy vs random', '$k$', 'Pairs (family, seed)', 'Mean difference (points)', '$p$', '$p$ (Holm)'], align='lccccc'))
    for t, a in zip(tests, adj): M.add(f'stT{t[0].replace("_", "")}K{ {10:"A",50:"C",200:"E"}[t[1]] }Diff', f'{t[3]:+.1f}'); M.add(f'stT{t[0].replace("_", "")}K{ {10:"A",50:"C",200:"E"}[t[1]] }P', f'{a:.2f}')
# --- label noise / incomplete (hard, k=50, seeds 1-2)
body = []; ref = [r['recall'] for r in S('hard', 'lgbm', None, 50, sd)]
for tag, n in (('hard', 'Correct and complete labels'), ('noise0.1', '10\\% wrong labels'), ('noise0.2', '20\\% wrong labels'), ('noise0.3', '30\\% wrong labels'), ('frac0.5', '50\\% of labels returned'), ('frac0.25', '25\\% of labels returned')):
    s = [r for r in rows if r['strategy'] == tag and r['det'] == 'lgbm' and r['k'] == 50 and r['seed'] in sd] if tag != 'hard' else S('hard', 'lgbm', None, 50, sd)
    if not s: continue
    b0 = [base_r[(r['fam'], r['seed'])] for r in s if (r['fam'], r['seed']) in base_r]
    gain = np.mean([r['recall'] for r in s]) - np.mean(b0)
    body.append([n, str(len(s)), fmt([r['recall'] for r in s], 1, ci=False), f'{gain:+.1f}', num([r['fpr'] for r in s], 2)])
    TG = {'hard': 'Clean', 'noise0.1': 'NoiseA', 'noise0.2': 'NoiseB', 'noise0.3': 'NoiseC', 'frac0.5': 'FracA', 'frac0.25': 'FracB'}[tag]; M.add(f'no{TG}Rec', num([r['recall'] for r in s], 1)); M.add(f'no{TG}Gain', f'{gain:+.1f}')
write('tab_noise_loafo', booktab(5, body, ['Feedback ($k=50$ hard positives)', 'Runs', 'Recall (\\%)', 'Gain over no feedback (points)', 'Benign FPR (\\%)'], align='lcccc'))
# xgb vs lgbm on seed 1
for k in (0, 50, 200):
    a = [r['recall'] for r in S('hard', 'xgb', None, k, (1,))]; b = [r['recall'] for r in S('hard', 'lgbm', None, k, (1,))]
    if a and b: M.add(f'loXgbK{ {0:"Z",50:"C",200:"E"}[k] }', num(a, 1)); M.add(f'loLgbK{ {0:"Z",50:"C",200:"E"}[k] }', num(b, 1))
M.write(f'{OUT}/macros_loafo.tex'); print('ok', len(M.d), len(rows))
