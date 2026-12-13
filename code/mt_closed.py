from mt_common import *
rows = load('x7_closedloop'); M = Macros()
FAMS = ['DoS/DDoS', 'BruteForce', 'WebAttack', 'PortScan', 'Bot']; KS = [0, 10, 50, 200]
def S(f, k): return [r for r in rows if (f is None or r['fam'] == f) and r['k'] == k]
body = []
for f in FAMS + [None]:
    row = ['Mean over families' if f is None else f]
    for k in KS:
        s = S(f, k)
        if not s: row += ['--', '--']; continue
        row += [num([r['recall'] for r in s], 1), num([r['compromised_full']['attack_success'] for r in s], 1)]
    row.append(num([r['compromised_policies_only']['attack_success'] for r in S(f, 0)], 1))
    body.append(row)
    if f is None:
        for k in KS:
            s = S(None, k); tag = {0: 'Z', 10: 'A', 50: 'C', 200: 'E'}[k]
            M.add(f'clK{tag}Rec', num([r['recall'] for r in s], 1)); M.add(f'clK{tag}CI', num([r['compromised_full']['attack_success'] for r in s], 1)); M.add(f'clK{tag}Neu', num([r['neutral_full']['attack_success'] for r in s], 1))
            M.add(f'clK{tag}Fr', num([r['compromised_full']['benign_friction'] for r in s], 2)); M.add(f'clK{tag}FA', num([r['compromised_full']['false_alarm'] for r in s], 2))
        M.add('clPol', num([r['compromised_policies_only']['attack_success'] for r in S(None, 0)], 1)); M.add('clPolNeu', num([r['neutral_policies_only']['attack_success'] for r in S(None, 0)], 1))
    else:
        tag = f.replace('/', '')
        M.add(f'cl{tag}Z', num([r['compromised_full']['attack_success'] for r in S(f, 0)], 1)); M.add(f'cl{tag}E', num([r['compromised_full']['attack_success'] for r in S(f, 200)], 1)); M.add(f'cl{tag}EC', num([r['compromised_full']['attack_success'] for r in S(f, 50)], 1))
hdr = ['Withheld family'] + sum([[f'Recall $k={k}$', f'Attack succ. $k={k}$'] for k in KS], []) + ['Rules only']
write('tab_closed', booktab(10, body, hdr, align='lcccccccccc'[:10]))
M.write(f'{OUT}/macros_closed.tex'); print('ok', len(M.d), len(rows))
