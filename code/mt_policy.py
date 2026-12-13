from mt_common import *
from scipy.stats import spearmanr
rows = load('x4_policy'); M = Macros()
def sel(pref, **kw): return [r for r in rows if r['key'].split('|')[0] == pref and all(r.get(k) == v for k, v in kw.items())]
SC = {'ci': 'Compromised identity', 'neu': 'Context-neutral'}
RG = [('policies_only', 'Rules R1--R4 only (no detector)'), ('ml_only', 'Detector only (no context rules)'), ('noR6', 'Rules and risk score, no session revocation'), ('full', 'Full engine (R1--R6)')]
# --- Table: regimes with the (non-deployable) completed-flow decision, A
body = []
for det, dn in (('lgbm', 'LightGBM'), ('xgb', 'XGBoost')):
    for sc in ('ci', 'neu'):
        for rg, rn in RG:
            s = sel('A', det=det, scen=sc, regime=rg)
            body.append([f'{dn}, {SC[sc].lower()}' if rg == 'policies_only' else '', rn, fmt([x['attack_success'] for x in s]), fmt([x['containment'] for x in s]), fmt([x['benign_friction'] for x in s]), fmt([x['false_alarm'] for x in s])])
        body.append('MID')
body = body[:-1]
write('tab_regimes', booktab(6, body, ['Detector, scenario', 'Regime', 'Attack success', 'Containment', 'Friction', 'False alarm'], align='llcccc'))
# --- Table: pre-access variants, B (deployable vs oracle)
VN = [('oracle_current_flow', 'Completed-flow oracle (not deployable)'), ('lag_ctx_first', 'Context-first, then lagged score'), ('lag_early_first', 'Early-feature first request, then lagged score'), ('lag_early_first_noR6', 'Same, without session revocation (R6)')]
body = []
for sc in ('ci', 'neu'):
    for v, vn in VN:
        s = sel('B', det='lgbm', scen=sc, regime=v)
        body.append([SC[sc] if v == VN[0][0] else '', vn, fmt([x['attack_success'] for x in s]), fmt([x['containment'] for x in s]), fmt([x['benign_friction'] for x in s]), fmt([x['false_alarm'] for x in s]), num([x['flows_to_revoke'] for x in s if x.get('flows_to_revoke') == x.get('flows_to_revoke')])])
    body.append('MID')
write('tab_predeploy', booktab(7, body[:-1], ['Scenario', 'Decision input', 'Attack success', 'Containment', 'Friction', 'False alarm', 'Flows to revoke'], align='llccccc'))
for sc, tag in (('ci', 'CI'), ('neu', 'Neu')):
    for v, t in (('oracle_current_flow', 'Oracle'), ('lag_ctx_first', 'Ctx'), ('lag_early_first', 'Early'), ('lag_early_first_noR6', 'EarlyNoR')):
        s = sel('B', det='lgbm', scen=sc, regime=v); M.add(f'pol{t}{tag}AS', num([x['attack_success'] for x in s])); M.add(f'pol{t}{tag}Fr', num([x['benign_friction'] for x in s])); M.add(f'pol{t}{tag}FA', num([x['false_alarm'] for x in s]))
for sc, tag in (('ci', 'CI'), ('neu', 'Neu')):
    s = sel('B', det='lgbm', scen=sc, regime='lag_early_first'); M.add(f'polEarly{tag}Flows', num([x['flows_to_revoke'] for x in s])); M.add(f'polEarly{tag}Revoked', num([x['att_sessions_revoked'] for x in s], 1))
for det in ('lgbm', 'xgb'):
    for sc, tag in (('ci', 'CI'), ('neu', 'Neu')):
        for rg, t in (('policies_only', 'Pol'), ('ml_only', 'Ml'), ('noR6', 'NoR'), ('full', 'Full')):
            s = sel('A', det=det, scen=sc, regime=rg); M.add(f'reg{det}{t}{tag}AS', num([x['attack_success'] for x in s])); M.add(f'reg{det}{t}{tag}Fr', num([x['benign_friction'] for x in s]))
# --- Table: friction decomposition D
D = sel('D', det='lgbm'); 
def dv(k): return fmt([r[k] for r in D])
body = [['Detector false positives (benign flow scored $\\geq0.5$)', dv('detector_fp')], ['Requests challenged or denied (friction)', dv('any_challenge')], ['\\quad of which denied or session revoked (policy false alarm)', dv('blocked')], ['\\quad of which denied by rule R1--R4 or R5', dv('hard_deny')], ['\\quad of which challenge failed', dv('failed_challenge')], 'MID',
        ['Requests decided by R1 (entitlement)', dv('rule_R1_entitlement')], ['Requests decided by R2 (device posture)', dv('rule_R2_device')], ['Requests decided by R3 (network)', dv('rule_R3_network')], ['Requests decided by R4 (MFA)', dv('rule_R4_mfa_tier')], ['Requests decided by R5 (risk)', dv('rule_R5_risk')], ['Requests decided by R6 (session)', dv('rule_R6_session')]]
write('tab_fric_rule', booktab(2, body, ['Quantity (share of legitimate requests, \\%)', 'Mean $\\pm$ 95\\% CI'], align='lc'))
TN = [('low', 'Low (e-mail, file share)'), ('medium', 'Medium (CRM, source code)'), ('high', 'High (ERP, HR)'), ('critical', 'Critical (admin)')]
body = [[n, f"{np.mean([r[f'tier_{t}_n'] for r in D]):.0f}", fmt([r[f'tier_{t}_challenged'] for r in D]), fmt([r[f'tier_{t}_blocked'] for r in D])] for t, n in TN]
write('tab_fric_tier', booktab(4, body, ['Tier', 'Requests per seed', 'Challenged or denied (\\%)', 'Denied or revoked (\\%)'], align='lccc'))
RS = [('email', 'E-mail'), ('fileshare', 'File share'), ('crm', 'CRM'), ('source', 'Source code'), ('erp', 'ERP/finance'), ('hr', 'HR/payroll'), ('admin', 'Administration')]
body = [[n, fmt([r[f'res_{k}_challenged'] for r in D]), fmt([r[f'res_{k}_blocked'] for r in D])] for k, n in RS]
write('tab_fric_res', booktab(3, body, ['Resource', 'Challenged or denied (\\%)', 'Denied or revoked (\\%)'], align='lcc'))
for t in ('high', 'critical', 'medium', 'low'):
    M.add(f'fric{t}Ch', num([r[f'tier_{t}_challenged'] for r in D], 1)); M.add(f'fric{t}Bl', num([r[f'tier_{t}_blocked'] for r in D], 1))
M.add('fricDetFP', num([r['detector_fp'] for r in D])); M.add('fricAny', num([r['any_challenge'] for r in D])); M.add('fricBlocked', num([r['blocked'] for r in D]))
# --- Table: context robustness E
body = []
for v, vn in (('paper', 'Reference assumptions'), ('legit_clean', 'Cleaner legitimate context'), ('legit_noisy', 'Noisier legitimate context'), ('att_mild', 'Milder attacker context'), ('att_harsh', 'Harsher attacker context'), ('neutral', 'Attacker context equal to legitimate')):
    cell = []
    for rg in ('policies_only', 'noR6', 'full'):
        s = [r for r in rows if r['key'].startswith('E|') and r['variant'].startswith(v) and r['regime'] == rg]; cell.append(fmt([x['attack_success'] for x in s]))
    s = [r for r in rows if r['key'].startswith('E|') and r['variant'].startswith(v) and r['regime'] == 'full']
    body.append([vn] + cell + [fmt([x['benign_friction'] for x in s]), fmt([x['false_alarm'] for x in s])])
    M.add('ctx' + v.replace('_', '') + 'AS', num([x['attack_success'] for x in s]))
write('tab_context', booktab(6, body, ['Context distribution', 'Attack success: rules only', 'no R6', 'full', 'Friction (full)', 'False alarm (full)'], align='lccccc'))
# --- OAT table
oat = collections.defaultdict(list)
for r in rows:
    if r['key'].startswith('C|oat'): oat[r['param']].append(r)
LAB = {'mfa_legit': 'MFA pass rate, legitimate user', 'mfa_att': 'MFA pass rate, attacker', 'lam': 'Trust memory $\\lambda$', 'theta': 'Revocation threshold $\\theta$', 'w_p': 'Weight of detector in R5', 'tau_shift': 'Shift of all R5 thresholds', 'session_len': 'Session length (flows)', 'legit.mfa': 'Legitimate sessions with MFA', 'legit.off': 'Legitimate off-hours share', 'attack_ci.mfa': 'Attack sessions with MFA', 'attack_ci.oot': 'Attack requests out of entitlement'}
body = []
for p, l in LAB.items():
    rs = oat.get(p, [])
    if not rs: continue
    vals = [r['value'] for r in rs]; a = [r['attack_success'] for r in rs]; fr = [r['benign_friction'] for r in rs]; fa = [r['false_alarm'] for r in rs]
    body.append([l, ', '.join(v.replace('(', '').replace(')', '').replace(', ', '--') for v in vals), f'{min(a):.2f}--{max(a):.2f}', f'{min(fr):.2f}--{max(fr):.2f}', f'{min(fa):.2f}--{max(fa):.2f}'])
write('tab_oat', booktab(5, body, ['Parameter', 'Values tested', 'Attack success range (\\%)', 'Friction range (\\%)', 'False alarm range (\\%)'], align='lcccc'))
# --- LHS Spearman
L = sel('C', ) if False else [r for r in rows if r['key'].startswith('C|lhs')]
if L:
    ps = list(L[0]['params'].keys()); body = []
    for p in ps:
        x = [r['params'][p] for r in L]
        row = [LAB.get(p, p)]
        for m in ('attack_success', 'benign_friction', 'false_alarm'):
            rho, pv = spearmanr(x, [r[m] for r in L]); row.append(f'{rho:+.2f}')
        body.append(row)
    write('tab_lhs', booktab(4, body, ['Parameter', '$\\rho$ attack success', '$\\rho$ friction', '$\\rho$ false alarm'], align='lccc'))
    a = np.array([r['attack_success'] for r in L]); fa = np.array([r['false_alarm'] for r in L]); fr = np.array([r['benign_friction'] for r in L])
    M.add('lhsN', len(L)); M.add('lhsASmed', f'{np.median(a):.2f}'); M.add('lhsASmax', f'{a.max():.2f}'); M.add('lhsASltone', f'{100*(a<=1).mean():.0f}'); M.add('lhsFAltone', f'{100*(fa<=1).mean():.0f}'); M.add('lhsFrltfive', f'{100*(fr<=5).mean():.0f}'); M.add('lhsAll', f'{100*((a<=1)&(fa<=1)&(fr<=5)).mean():.0f}')
for sc, tag in (('ci', 'CI'), ('neu', 'Neu')):
    a = np.mean([x['attack_success'] for x in sel('A', det='lgbm', scen=sc, regime='policies_only')]); b = np.mean([x['attack_success'] for x in sel('B', det='lgbm', scen=sc, regime='lag_early_first')])
    M.add(f'polFactor{tag}', f'{a/b:.0f}')
M.write(f'{OUT}/macros_policy.tex'); print('policy tables ok', len(M.d))
