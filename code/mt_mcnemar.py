import json
from mt_common import *
J = json.load(open(f'{R}/x9_mcnemar.json')); M = Macros(); body = []
YN = {'2017': 'CIC-IDS2017', '2018': 'CSE-CIC-IDS2018'}; PN = {'random': 'random', 'block': 'capture-aware'}
for y in ('2017', '2018'):
    for p in ('random', 'block'):
        r = J[f'{y}|{p}']; sig = [x for x in r if x['p'] < 0.05]
        lg = sum(1 for x in sig if x['lgbm_only'] > x['xgb_only']); xg = len(sig) - lg
        body.append([f'{YN[y]}, {PN[p]}', f"{sum(x['lgbm_only'] for x in r):,}", f"{sum(x['xgb_only'] for x in r):,}", f'{len(sig)} of 5', f'{lg} / {xg}'])
        k = ('mc' + {'2017': 'A', '2018': 'B'}[y] + p).replace('block', 'blk').replace('random', 'rnd')
        M.add(k + 'Sig', str(len(sig)))
write('tab_mcnemar', booktab(5, body, ['Dataset, protocol', 'LightGBM only correct', 'XGBoost only correct', 'Partitions with $p<0.05$', 'Favoring LightGBM / XGBoost'], align='lrrcc'))
M.write(f'{OUT}/macros_mcnemar.tex'); print(body)
