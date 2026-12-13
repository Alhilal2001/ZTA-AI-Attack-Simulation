from mt_common import *
M = Macros(); ex = load('x5_extra'); x1 = load('x1_indist'); MN = {'lgbm': 'LightGBM', 'xgb': 'XGBoost', 'rf': 'Random forest'}
body = []
for det in ('lgbm', 'xgb', 'rf'):
    r = [x for x in ex if x['key'] == f'LAT|{det}']
    tr = [x['train_s'] for x in x1 if x['model'] == det and x['year'] == '2017' and x['proto'] == 'random']
    if not r: continue
    r = r[0]; body.append([MN[det], num(tr, 0), f"{r['flows_per_s']:,.0f}".replace(',', '\\,'), f"{r['single_ms_median']:.2f} ({r['single_ms_p95']:.2f})", f"{r['auth_ms_median']:.2f} ({r['auth_ms_p95']:.2f})"])
    M.add(f'lat{det}Batch', f"{r['flows_per_s']:,.0f}".replace(',', '\\,')); M.add(f'lat{det}Single', f"{r['single_ms_median']:.2f}"); M.add(f'lat{det}Auth', f"{r['auth_ms_median']:.2f}"); M.add(f'lat{det}AuthP', f"{r['auth_ms_p95']:.2f}"); M.add(f'lat{det}Train', num(tr, 0))
write('tab_lat', booktab(5, body, ['Detector', 'Training time on 272k flows (s)', 'Batch scoring (flows/s)', 'Single-flow scoring, median (p95) ms', 'Scoring plus policy decision, median (p95) ms'], align='lcccc'))
# evasion capture-aware + unseen strengths
rows = load('x3b_evasion_block'); body = []
cols = [('rec_clean', 'Clean'), ('rec_slow2', 'Slow $\\times$3'), ('rec_slow4', 'Slow $\\times$5'), ('rec_pad50', 'Pad 50'), ('rec_pad100', 'Pad 100'), ('rec_pad400', 'Pad 400'), ('rec_slow4+pad400', 'Slow5+P400'), ('rec_unseen_slow3', 'Slow $\\times$4*'), ('rec_unseen_slow8', 'Slow $\\times$9*'), ('rec_unseen_pad75', 'Pad 75*'), ('rec_unseen_pad150', 'Pad 150*'), ('rec_unseen_pad800', 'Pad 800*'), ('rec_unseen_slow3+pad150', 'Slow4+P150*')]
for v, vn in (('standard', 'standard'), ('adv_trained', 'adversarially retrained')):
    s = [r for r in rows if r['variant'] == v]
    if s: body.append([vn, str(len(s))] + [fmt([r[c] for r in s], 1, ci=False) for c, _ in cols] + [fmt([r['fpr'] for r in s], 2, ci=False)])
    tag = 'Std' if v == 'standard' else 'Adv'
    if s:
        for c, nm in (('rec_clean', 'Clean'), ('rec_slow4+pad400', 'CombB'), ('rec_unseen_slow3', 'UnSA'), ('rec_unseen_slow8', 'UnSB'), ('rec_unseen_pad75', 'UnPA'), ('rec_unseen_pad150', 'UnPB'), ('rec_unseen_pad800', 'UnPC'), ('rec_unseen_slow3+pad150', 'UnComb'), ('rec_pad50', 'PadA')):
            M.add(f'evb{tag}{nm}', num([r[c] for r in s], 1))
write('tab_evasion_block', booktab(16, body, ['Training', 'Seeds'] + [n for _, n in cols] + ['FPR'], align='lc' + 'c' * 14))
# SHAP
import os
p = f'{R}/x8_shap.json'
if os.path.exists(p):
    sh = json.load(open(p)); fs = sh['features'][:5]
    for i, f in enumerate(fs): M.add(f'shap{chr(65+i)}', f.replace('_', '\\_'))
    tot = sum(sh['mean_abs_shap']); M.add('shapTopShare', f"{100*sum(sh['mean_abs_shap'][:5])/tot:.0f}")
M.write(f'{OUT}/macros_misc.tex'); print('ok', len(M.d), len(rows))
