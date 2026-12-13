from mt_common import *
rows = load('x5_extra'); x1 = load('x1_indist'); M = Macros()
YN = {'2017': 'CIC-IDS2017', '2018': 'CSE-CIC-IDS2018'}; PN = {'random': 'random', 'block': 'capture-aware'}
def K(p): return [r for r in rows if r['key'].split('|')[0] == p]
# --- near-duplicate / leakage
body = []
for y in ('2017', '2018'):
    for p in ('random', 'block'):
        s = [r for r in K('LEAK') if r['year'] == y and r['proto'] == p]
        if not s: continue
        r = s[0]
        body.append([f'{YN[y]}, {PN[p]}', f"{r['share_nn<0.01']:.1f}", f"{r['share_nn<0.05']:.1f}", f"{r['share_nn<0.25']:.1f}", f"{r['q'][3]:.3f}", f"{r['near<0.05_err']:.2f} ({r['near<0.05_n']})", f"{r['far>=0.05_err']:.2f} ({r['far>=0.05_n']})"])
        t = ('a' if y == '2017' else 'b') + p
        M.add(f'leakNear{t}', f"{r['share_nn<0.05']:.1f}"); M.add(f'leakErrNear{t}', f"{r['near<0.05_err']:.2f}"); M.add(f'leakErrFar{t}', f"{r['far>=0.05_err']:.2f}"); M.add(f'leakVeryNear{t}', f"{r['share_nn<0.01']:.1f}")
write('tab_leak', booktab(7, body, ['Dataset, protocol', 'Test flows with a training neighbor closer than 0.01 (\\%)', '0.05 (\\%)', '0.25 (\\%)', 'Median nearest distance', 'Error (\\%) if near $<0.05$ (n)', 'Error (\\%) if far (n)'], align='lcccccc'))
# --- one-class baselines
MN = {'iforest': 'Isolation forest', 'ocsvm': 'One-class SVM', 'lof': 'Local outlier factor', 'autoenc': 'Autoencoder', 'lgbm': 'LightGBM (supervised)'}
body = []
for y in ('2017', '2018'):
    for p in ('random', 'block'):
        for i, m in enumerate(('iforest', 'ocsvm', 'lof', 'autoenc', 'lgbm')):
            if m == 'lgbm': s = [r for r in x1 if r['year'] == y and r['proto'] == p and r['model'] == 'lgbm' and r['seed'] == 1]
            else: s = [r for r in K('OC') if r['year'] == y and r['proto'] == p and r['model'] == m and r['seed'] == 1]
            if not s: continue
            r = s[0]; body.append([f'{YN[y]}, {PN[p]}' if i == 0 else '', MN[m], f"{r['prec']:.1f}", f"{r['rec']:.1f}", f"{r['f1']:.1f}", f"{r['fpr']:.2f}", f"{r['auc']:.3f}", f"{r.get('tpr@fpr0.01', float('nan')):.1f}" if 'tpr@fpr0.01' in r else '--'])
            t = ('a' if y == '2017' else 'b') + p + m
            M.add(f'oc{t}F', f"{r['f1']:.1f}"); M.add(f'oc{t}R', f"{r['rec']:.1f}"); M.add(f'oc{t}P', f"{r['fpr']:.2f}"); M.add(f'oc{t}A', f"{r['auc']:.2f}")
    body.append('MID')
write('tab_oc', booktab(8, body[:-1], ['Dataset, protocol', 'Detector', 'Precision', 'Recall', '$F_1$', 'FPR', 'ROC-AUC', 'TPR@1\\%FPR'], align='llccccccc'[:8]))
# one-class transfer vs supervised base
tr = load('x6_transfer'); body = []
for m in ('iforest', 'ocsvm', 'lof', 'autoenc'):
    s = [r for r in K('OCT') if r['model'] == m]
    if s: body.append([MN[m], f"{s[0]['rec']:.1f}", f"{s[0]['fpr']:.2f}", f"{s[0]['f1']:.1f}", f"{s[0]['auc']:.3f}"])
    if s: M.add(f'oct{m}R', f"{s[0]['rec']:.1f}"); M.add(f'oct{m}P', f"{s[0]['fpr']:.2f}"); M.add(f'oct{m}A', f"{s[0]['auc']:.2f}")
b = [r for r in tr if r.get('variant') == 'base' and r['det'] == 'lgbm']
if b: body.append(['LightGBM (supervised, capture-aware 2018 test blocks)', num([r['rec'] for r in b], 1), num([r['fpr'] for r in b], 2), num([r['f1'] for r in b], 1), '--'])
write('tab_oct', booktab(5, body, ['Detector trained on benign 2017 flows', 'Recall (\\%)', 'FPR (\\%)', '$F_1$', 'ROC-AUC'], align='lcccc'))
# --- calibration
body = []
for scope, sn in (('in17', 'CIC-IDS2017 test'), ('x18', 'CSE-CIC-IDS2018 (transfer)')):
    for det, dn in (('lgbm', 'LightGBM'), ('xgb', 'XGBoost')):
        s = [r for r in K('CAL') if r['det'] == det]
        if not s: continue
        row = [sn if det == 'lgbm' else '', dn]
        for cn in ('raw', 'platt', 'isotonic'):
            row += [fmt([r[f'{scope}_{cn}']['ece'] * 100 for r in s], 2, ci=False), fmt([r[f'{scope}_{cn}']['brier'] for r in s], 4, ci=False)]
            M.add(f'cal{ {"in17":"inA","x18":"xB"}[scope] }{det}{cn}Ece', num([r[f'{scope}_{cn}']['ece'] * 100 for r in s], 2)); M.add(f'cal{ {"in17":"inA","x18":"xB"}[scope] }{det}{cn}Brier', num([r[f'{scope}_{cn}']['brier'] for r in s], 4))
        row.append(fmt([r[f'{scope}_raw']['f1'] for r in s], 1, ci=False)); body.append(row)
write('tab_cal', booktab(9, body, ['Evaluation set', 'Detector', 'ECE raw (\\%)', 'Brier raw', 'ECE Platt (\\%)', 'Brier Platt', 'ECE isotonic (\\%)', 'Brier isotonic', '$F_1$ (raw)'], align='llcccccc c'.replace(' ', '')))
# --- MMD
mm = {r['key'].split('|')[1]: r for r in K('MMD')}; mf = {r['key'].split('|')[1]: r for r in K('MMDF')}
body = []
for g in ('BENIGN', 'DoS/DDoS', 'BruteForce', 'WebAttack', 'Bot'):
    a = mm.get(g); b2 = mf.get(g)
    body.append([g.replace('BENIGN', 'Benign'), f"{a['mmd2']:.3f}" if a else '--', f"{b2['mmd2']:.3f}" if b2 else '--'])
    M.add(f'mmdTr{"".join(c for c in g if c.isalpha())}', f"{a['mmd2']:.2f}" if a else '--'); M.add(f'mmdLo{"".join(c for c in g if c.isalpha())}', f"{b2['mmd2']:.2f}" if b2 else '--')
if 'PortScan' in mf: body.append(['PortScan', '--', f"{mf['PortScan']['mmd2']:.3f}"]); M.add('mmdLoPortScan', f"{mf['PortScan']['mmd2']:.2f}")
if 'BENIGN-halves' in mf: body.append(['Benign vs benign (two random halves of 2017; reference)', '--', f"{mf['BENIGN-halves']['mmd2']:.4f}"]); M.add('mmdHalves', f"{mf['BENIGN-halves']['mmd2']:.4f}")
write('tab_mmd', booktab(3, body, ['Group', 'MMD$^2$ between CIC-IDS2017 and CSE-CIC-IDS2018 flows of the same group', 'MMD$^2$ between the group and the other attack flows of CIC-IDS2017'], align='lcc'))
# --- cluster bootstrap
body = []
for y in ('2017', '2018'):
    for p in ('random', 'block'):
        s = [r for r in K('CB') if r['year'] == y and r['proto'] == p and r['det'] == 'lgbm']
        if not s: continue
        w = lambda k: np.mean([r[k][1] - r[k][0] for r in s])
        body.append([f'{YN[y]}, {PN[p]}', str(len(s)), f"{np.mean([r['f1'] for r in s]):.2f}", f"{w('f1_ci_iid'):.2f}", f"{w('f1_ci'):.2f}", f"{w('fpr_ci_iid'):.2f}", f"{w('fpr_ci'):.2f}"])
        t = ('a' if y == '2017' else 'b') + p; M.add(f'cbF{t}Iid', f"{w('f1_ci_iid'):.2f}"); M.add(f'cbF{t}Cl', f"{w('f1_ci'):.2f}")
write('tab_cboot', booktab(7, body, ['Dataset, protocol (LightGBM)', 'Seeds', '$F_1$ (\\%)', 'Width of $F_1$ CI, flows independent', 'Width of $F_1$ CI, cluster bootstrap', 'Width of FPR CI, independent', 'Width of FPR CI, cluster'], align='lcccccc'))
# --- low-FPR operating points (from x1)
body = []
for y in ('2017', '2018'):
    for p in ('random', 'block'):
        for i, m in enumerate(('lgbm', 'xgb', 'rf')):
            s = [r for r in x1 if r['year'] == y and r['proto'] == p and r['model'] == m and 'tpr@fpr0.001' in r]
            if not s: continue
            body.append([f'{YN[y]}, {PN[p]}' if i == 0 else '', {'lgbm': 'LightGBM', 'xgb': 'XGBoost', 'rf': 'Random forest'}[m], fmt([r['tpr@fpr0.001'] for r in s], 1), fmt([r['tpr@fpr0.01'] for r in s], 1), fmt([r['rec'] for r in s], 1), fmt([r['fpr'] for r in s], 2)])
            t = ('a' if y == '2017' else 'b') + p + m; M.add(f'lowA{t}', num([r['tpr@fpr0.001'] for r in s], 1)); M.add(f'lowB{t}', num([r['tpr@fpr0.01'] for r in s], 1))
    body.append('MID')
write('tab_lowfpr', booktab(6, body[:-1], ['Dataset, protocol', 'Detector', 'TPR at FPR 0.1\\%', 'TPR at FPR 1\\%', 'Recall at 0.5 threshold', 'FPR at 0.5 threshold'], align='llcccc'))
M.write(f'{OUT}/macros_extra.tex'); print('ok', len(M.d))
