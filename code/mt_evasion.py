from mt_common import *
rows = load('x3_evasion'); M = Macros()
MN = {'lgbm': 'LightGBM', 'xgb': 'XGBoost', 'rf': 'Random forest'}; VN = {'standard': 'standard', 'adv_trained': 'adversarially retrained'}
cols = [('rec_clean', 'Clean'), ('rec_slow0.5', 'Slow $\\times$1.5'), ('rec_slow1', 'Slow $\\times$2'), ('rec_slow2', 'Slow $\\times$3'), ('rec_slow4', 'Slow $\\times$5'), ('rec_pad50', 'Pad 50'), ('rec_pad100', 'Pad 100'), ('rec_pad200', 'Pad 200'), ('rec_pad400', 'Pad 400'), ('rec_slow2+pad100', 'Slow3+P100'), ('rec_slow4+pad400', 'Slow5+P400')]
body = []
for det in ('lgbm', 'xgb', 'rf'):
    for v in ('standard', 'adv_trained'):
        s = [r for r in rows if r['det'] == det and r['variant'] == v]
        if not s: continue
        body.append([MN[det], VN[v], str(len(s))] + [fmt([r[c] for r in s], 1, ci=False) for c, _ in cols] + [fmt([r['fpr'] for r in s], 2, ci=False)])
        for c, n in cols:
            nm = {'rec_clean': 'Clean', 'rec_slow0.5': 'SlowA', 'rec_slow1': 'SlowB', 'rec_slow2': 'SlowC', 'rec_slow4': 'SlowD', 'rec_pad50': 'PadA', 'rec_pad100': 'PadB', 'rec_pad200': 'PadC', 'rec_pad400': 'PadD', 'rec_slow2+pad100': 'CombA', 'rec_slow4+pad400': 'CombB'}[c]
            M.add('ev' + det + ('Adv' if v == 'adv_trained' else 'Std') + nm, num([r[c] for r in s], 1))
        M.add('ev' + det + ('Adv' if v == 'adv_trained' else 'Std') + 'FPR', num([r['fpr'] for r in s], 2)); M.add('ev' + det + ('Adv' if v == 'adv_trained' else 'Std') + 'Fone', num([r['clean_f1'] for r in s], 2))
write('tab_evasion', booktab(15, body, ['Detector', 'Training', 'Seeds'] + [n for _, n in cols] + ['FPR'], align='llc' + 'c' * 12))
# worst family under evasion
fam = {}
for r in rows:
    if r['variant'] == 'standard' and r['det'] == 'lgbm': 
        for f, v in r['fam_worst'].items(): fam.setdefault(f, []).append(v)
for f, v in fam.items(): M.add('evFam' + ''.join(c for c in f if c.isalpha()), f'{np.mean(v):.1f}')
M.write(f'{OUT}/macros_evasion.tex'); print({f: round(float(np.mean(v)), 1) for f, v in fam.items()}); print('ok', len(M.d))
