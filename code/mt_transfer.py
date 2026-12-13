from mt_common import *
rows = load('x6_transfer'); M = Macros()
def S(det, variant, k=None): return [r for r in rows if r.get('det') == det and r.get('variant') == variant and (k is None or r.get('k') == k)]
VN = {'V0':'Vzero','V1':'Vone','V2':'Vtwo','V3':'Vthree','V4':'Vfour','V5':'Vfive'}
VAR = [('V0', 'V0 loop'), ('V1', 'V1 attack-only'), ('V2', 'V2 gate'), ('V3', 'V3 threshold'), ('V4', 'V4 anchor'), ('V5', 'V5 anchor+thr.+gate')]
for det, dn in (('lgbm', 'LightGBM'), ('xgb', 'XGBoost')):
    base = S(det, 'base')
    if not base: continue
    body = [['0 (no feedback)'] + [f"{num([r['rec'] for r in base], 1)} / {num([r['fpr'] for r in base], 2)}"] + ['--'] * 6]
    ks = sorted({r['k'] for r in rows if r.get('det') == det and r.get('variant') == 'V0'})
    for k in ks:
        row = [str(k), '--']
        for v, _ in VAR:
            s = S(det, v, k); row.append(f"{num([r['rec'] for r in s], 1)} / {num([r['fpr'] for r in s], 2)}" if s else '--')
            M.add(f'tr{det}{VN[v]}K{ {10:"A",25:"B",50:"C",100:"D",200:"E"}[k] }Rec', num([r['rec'] for r in s], 1)); M.add(f'tr{det}{VN[v]}K{ {10:"A",25:"B",50:"C",100:"D",200:"E"}[k] }Fpr', num([r['fpr'] for r in s], 2)); M.add(f'tr{det}{VN[v]}K{ {10:"A",25:"B",50:"C",100:"D",200:"E"}[k] }Fone', num([r['f1'] for r in s], 1))
        body.append(row)
    write(f'tab_transfer_{det}', booktab(8, body, ['Feedback flows $k$ per family', 'Base'] + [n for _, n in VAR], align='lc' + 'c' * 6))
    M.add(f'tr{det}BaseRec', num([r['rec'] for r in base], 1)); M.add(f'tr{det}BaseFpr', num([r['fpr'] for r in base], 2)); M.add(f'tr{det}BaseFone', num([r['f1'] for r in base], 1)); M.add(f'tr{det}BaseN', len(base))
# gate acceptance
body = []
for k in (10, 25, 50, 100, 200):
    s2 = S('lgbm', 'V2', k); s5 = S('lgbm', 'V5', k); s0 = S('lgbm', 'V0', k)
    if not s2: continue
    body.append([str(k), num([r['val_fpr'] for r in s0], 2), f"{sum(r['accepted'] for r in s2)}/{len(s2)}", num([r['val_fpr'] for r in s5], 2), f"{sum(r['accepted'] for r in s5)}/{len(s5)}"])
write('tab_gate', booktab(5, body, ['$k$', 'Validation FPR of V0 candidate (\\%)', 'V2: updates accepted', 'Validation FPR of V5 candidate (\\%)', 'V5: updates accepted'], align='lcccc'))
# reference + noise
body = []
for tag, n in (('ref_full', 'Full supervision in the new network (upper bound)'), ('noise0.1', 'V5, 10\\% wrong labels'), ('noise0.2', 'V5, 20\\% wrong labels'), ('noise0.3', 'V5, 30\\% wrong labels'), ('frac0.5', 'V5, 50\\% of labels'), ('frac0.25', 'V5, 25\\% of labels')):
    s = S('lgbm', tag)
    if s: body.append([n, str(len(s)), fmt([r['rec'] for r in s], 1), fmt([r['fpr'] for r in s], 2), fmt([r['f1'] for r in s], 1), f"{sum(r.get('accepted', True) for r in s)}/{len(s)}" if tag != 'ref_full' else '--'])
s = S('lgbm', 'V5', 50)
if s: body.insert(1, ['V5, correct and complete labels ($k=50$)', str(len(s)), fmt([r['rec'] for r in s], 1), fmt([r['fpr'] for r in s], 2), fmt([r['f1'] for r in s], 1), f"{sum(r['accepted'] for r in s)}/{len(s)}"])
write('tab_transfer_noise', booktab(6, body, ['Update', 'Seeds', 'Recall', 'FPR', '$F_1$', 'Accepted'], align='lccccc'))
# trajectories
T = [r for r in rows if r.get('variant', '').startswith('traj_gate') and r['det'] == 'lgbm']
body = []
for g in (0, 1):
    s = [r for r in T if r['variant'] == f'traj_gate{g}']
    if not s: continue
    for rnd in range(1, 6):
        v = [x for r in s for x in r['rounds'] if x['round'] == rnd]
        body.append([('without gate' if g == 0 else 'with gate') if rnd == 1 else '', str(rnd), fmt([x['recall'] for x in v], 1, ci=False), fmt([x['fpr'] for x in v], 2, ci=False), f"{sum(x['accepted'] for x in v)}/{len(v)}"])
    body.append('MID')
if body: write('tab_traj', booktab(5, body[:-1], ['Loop', 'Round', 'Recall (\\%)', 'FPR (\\%)', 'Updates accepted'], align='lcccc'))

# per-family recall after transfer (LightGBM)
FAMS = ['DoS/DDoS', 'BruteForce', 'WebAttack', 'Bot', 'Infiltration']; body = []
for v, k, n in (('base', None, 'No adaptation'), ('V0', 50, 'V0 loop, $k=50$'), ('V5', 50, 'V5, $k=50$'), ('V5', 200, 'V5, $k=200$'), ('ref_full', None, 'Full supervision (upper bound)')):
    s_ = S('lgbm', v, k)
    if s_: body.append([n] + [num([r['fam_recall'][f][0] for r in s_ if f in r['fam_recall']], 1) for f in FAMS])
write('tab_transfer_fam', booktab(6, body, ['Update'] + FAMS, align='lccccc'))
for v, k, t in (('V0', 50, 'VzeroC'), ('V5', 50, 'VfiveC'), ('V5', 200, 'VfiveE'), ('ref_full', None, 'Ref'), ('base', None, 'Base')):
    s_ = S('lgbm', v, k)
    for f in FAMS: M.add(f'trfam{t}{"".join(c for c in f if c.isalpha())}', num([r['fam_recall'][f][0] for r in s_ if f in r['fam_recall']], 1))
s_ = S('lgbm', 'ref_full'); M.add('trRefRec', num([r['rec'] for r in s_], 1)); M.add('trRefFpr', num([r['fpr'] for r in s_], 2)); M.add('trRefFone', num([r['f1'] for r in s_], 1))
for tag, t in (('noise0.2', 'NoiseB'), ('noise0.3', 'NoiseC'), ('frac0.25', 'FracB')):
    s_ = S('lgbm', tag); M.add(f'tr{t}Rec', num([r['rec'] for r in s_], 1)); M.add(f'tr{t}Fpr', num([r['fpr'] for r in s_], 2))
s_ = S('lgbm', 'V5', 50); M.add('trVfiveCRecSD', f"{np.std([r['rec'] for r in s_], ddof=1):.1f}")
T0 = [r for r in rows if r.get('variant') == 'traj_gate0' and r['det'] == 'lgbm']; T1 = [r for r in rows if r.get('variant') == 'traj_gate1' and r['det'] == 'lgbm']
for T, t in ((T0, 'NoGate'), (T1, 'Gate')):
    if T:
        last = [x for r in T for x in r['rounds'] if x['round'] == 5]; M.add(f'trTraj{t}Rec', num([x['recall'] for x in last], 1)); M.add(f'trTraj{t}Fpr', num([x['fpr'] for x in last], 2)); M.add(f'trTraj{t}Acc', f"{sum(x['accepted'] for x in last)}")
M.write(f'{OUT}/macros_transfer.tex'); print('ok', len(M.d), len(rows))
