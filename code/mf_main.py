from mf_common import *
# ---- Fig: in-distribution detection, random vs capture-aware
rows = load('x1_indist')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for a, (met, lab) in zip(ax, (('f1', '$F_1$ (%)'), ('fpr', 'False-positive rate (%)'))):
    x = 0; ticks = []; labs = []
    for y, yn in (('2017', 'CIC-IDS2017'), ('2018', 'CSE-CIC-IDS2018')):
        for mdl, mn, col in (('lgbm', 'LightGBM', C['blue']), ('xgb', 'XGBoost', C['orange']), ('rf', 'RF', C['green'])):
            for p, hatch in (('random', ''), ('block', '//')):
                v = [r[met] for r in rows if r['year'] == y and r['proto'] == p and r['model'] == mdl]
                if not v: continue
                m, h = ms(v); a.bar(x, m, 0.8, yerr=h, color=col, hatch=hatch, edgecolor='white', capsize=1.5, error_kw={'lw': .7}); x += 1
            x += 0.4
        ticks.append(x - 4.2); labs.append(yn); x += 1
    a.set_xticks(ticks); a.set_xticklabels(labs); a.set_ylabel(lab)
    if met == 'fpr': a.axhline(1, color=C['red'], lw=.8, ls='--'); a.text(0, 1.08, '1% target', color=C['red'], fontsize=6.5)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C['blue'], label='LightGBM'), Patch(color=C['orange'], label='XGBoost'), Patch(color=C['green'], label='Random forest'), Patch(facecolor='white', edgecolor='k', label='random split'), Patch(facecolor='white', edgecolor='k', hatch='//', label='capture-aware')], loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=False)
ax[0].set_ylim(60, 101)
fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, 'f_detect')
# ---- Fig: policy regimes (log attack success) and deployable variants
rows = load('x4_policy')
def AS(pref, **kw):
    s = [r for r in rows if r['key'].split('|')[0] == pref and all(r.get(k) == v for k, v in kw.items())]; return ms([r['attack_success'] for r in s])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
labs = ['Rules only', 'Detector only', 'No R6', 'Full engine']; regs = ['policies_only', 'ml_only', 'noR6', 'full']
for i, (sc, scn, col) in enumerate((('ci', 'Compromised identity', C['blue']), ('neu', 'Context-neutral', C['orange']))):
    m = [AS('A', det='lgbm', scen=sc, regime=r)[0] for r in regs]; ax[0].bar(np.arange(4) + (i - .5) * .38, m, .38, color=col, label=scn)
    for j, v in enumerate(m): ax[0].text(j + (i - .5) * .38, v * 1.15, f'{v:.2f}' if v < 10 else f'{v:.0f}', ha='center', fontsize=6)
ax[0].set_yscale('log'); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labs, fontsize=7); ax[0].set_ylabel('Attack success (%), log scale'); ax[0].axhline(1, color=C['red'], lw=.8, ls='--'); ax[0].legend(frameon=False, loc='upper right'); ax[0].set_ylim(0.03, 400); ax[0].set_title('(a) Completed-flow reference', loc='left')
vs = [('oracle_current_flow', 'Oracle\n(not deployable)'), ('lag_ctx_first', 'Context first,\nlagged score'), ('lag_early_first', 'Early score,\nlagged score'), ('lag_early_first_noR6', 'Early score,\nno R6')]
for i, (sc, scn, col) in enumerate((('ci', 'Compromised identity', C['blue']), ('neu', 'Context-neutral', C['orange']))):
    m = [AS('B', det='lgbm', scen=sc, regime=r)[0] for r, _ in vs]; ax[1].bar(np.arange(4) + (i - .5) * .38, m, .38, color=col)
    for j, v in enumerate(m): ax[1].text(j + (i - .5) * .38, v + .15, f'{v:.2f}', ha='center', fontsize=6)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([n for _, n in vs], fontsize=6.5); ax[1].set_ylabel('Attack success (%)'); ax[1].axhline(1, color=C['red'], lw=.8, ls='--'); ax[1].set_title('(b) Information available before the request', loc='left')
fig.tight_layout(); save(fig, 'f_zta')
# ---- Fig: friction by tier
D = [r for r in rows if r['key'].startswith('D|') and r['det'] == 'lgbm']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={'width_ratios': [1, 1.4]})
tiers = ['low', 'medium', 'high', 'critical']
for i, (k, n, col) in enumerate((('challenged', 'Challenged or denied', C['orange']), ('blocked', 'Denied or revoked', C['red']))):
    m = [ms([r[f'tier_{t}_{k}'] for r in D]) for t in tiers]; ax[0].bar(np.arange(4) + (i - .5) * .38, [a for a, _ in m], .38, yerr=[b for _, b in m], color=col, label=n, capsize=1.5, error_kw={'lw': .7})
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(tiers); ax[0].set_ylabel('Legitimate requests (%)'); ax[0].legend(frameon=False); ax[0].set_title('(a) By sensitivity tier', loc='left')
res = ['email', 'fileshare', 'crm', 'source', 'erp', 'hr', 'admin']
for i, (k, n, col) in enumerate((('challenged', 'Challenged or denied', C['orange']), ('blocked', 'Denied or revoked', C['red']))):
    m = [ms([r[f'res_{t}_{k}'] for r in D]) for t in res]; ax[1].bar(np.arange(7) + (i - .5) * .38, [a for a, _ in m], .38, yerr=[b for _, b in m], color=col, capsize=1.5, error_kw={'lw': .7})
ax[1].set_xticks(range(7)); ax[1].set_xticklabels(['e-mail', 'file share', 'CRM', 'source', 'ERP', 'HR', 'admin'], rotation=20); ax[1].set_title('(b) By resource', loc='left')
fig.tight_layout(); save(fig, 'f_fric')
# ---- Fig: evasion
rows = load('x3_evasion')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
sl = [('rec_clean', '1'), ('rec_slow0.5', '1.5'), ('rec_slow1', '2'), ('rec_slow2', '3'), ('rec_slow4', '5')]; pd_ = [('rec_clean', '0'), ('rec_pad50', '50'), ('rec_pad100', '100'), ('rec_pad200', '200'), ('rec_pad400', '400')]
for a, tr, xl, tt in ((ax[0], sl, 'Slowdown factor', '(a) Slowing down'), (ax[1], pd_, 'Padding bytes per forward packet', '(b) Padding')):
    for det, col in (('lgbm', C['blue']), ('xgb', C['orange']), ('rf', C['green'])):
        for var, ls, mk in (('standard', '-', 'o'), ('adv_trained', '--', 's')):
            s = [r for r in rows if r['det'] == det and r['variant'] == var]
            if s: a.plot(range(5), [np.mean([r[c] for r in s]) for c, _ in tr], ls, marker=mk, ms=3, color=col, lw=1, label=f"{ {'lgbm':'LightGBM','xgb':'XGBoost','rf':'RF'}[det]}, {'standard' if var=='standard' else 'retrained'}")
    a.set_xticks(range(5)); a.set_xticklabels([x for _, x in tr]); a.set_xlabel(xl); a.set_title(tt, loc='left')
ax[0].set_ylabel('Recall on evasive attacks (%)'); ax[0].set_ylim(55, 101); ax[1].legend(frameon=False, ncol=2, loc='lower right', fontsize=6)
fig.tight_layout(); save(fig, 'f_evasion')
