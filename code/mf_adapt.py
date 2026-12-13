from mf_common import *
import json
# ---- f_adapt: recall vs k per family (hard) and strategies
rows = load('x2_loafo')
FAMS = ['DoS/DDoS', 'BruteForce', 'WebAttack', 'PortScan', 'Bot']; cols = [C['blue'], C['orange'], C['green'], C['red'], C['purple']]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
KS = [0, 10, 25, 50, 100, 200]
for f, c in zip(FAMS, cols):
    m = [np.mean([r['recall'] for r in rows if r['strategy'] == 'hard' and r['det'] == 'lgbm' and r['fam'] == f and r['k'] == k]) for k in KS]
    ax[0].plot(range(6), m, '-o', ms=3, lw=1, color=c, label=f)
m = [np.mean([r['recall'] for r in rows if r['strategy'] == 'hard' and r['det'] == 'lgbm' and r['k'] == k]) for k in KS]; ax[0].plot(range(6), m, '-', lw=2.2, color='k', label='Mean')
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(KS); ax[0].set_xlabel('Labeled attack flows per family, $k$'); ax[0].set_ylabel('Recall on withheld campaign (%)'); ax[0].legend(frameon=False, fontsize=6, ncol=2); ax[0].set_title('(a) Hard-positive feedback', loc='left'); ax[0].set_ylim(-3, 103)
ST = [('hard', 'Hard positives', C['red']), ('random', 'Random', C['blue']), ('uncertainty', 'Uncertainty', C['grey']), ('coreset', 'Core-set', C['green']), ('cluster_hard', 'Cluster-hard', C['orange']), ('density', 'Cluster-center', C['purple'])]
for st, n, c in ST:
    ks = [10, 50, 200]; m = [np.mean([r['recall'] for r in rows if r['strategy'] == st and r['det'] == 'lgbm' and r['k'] == k and r['seed'] in (1, 2)]) for k in ks]
    ax[1].plot(range(3), m, '-o', ms=3, lw=1.2, color=c, label=n)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([10, 50, 200]); ax[1].set_xlabel('Labeled attack flows per family, $k$'); ax[1].set_ylabel('Mean recall (%)'); ax[1].legend(frameon=False, fontsize=6); ax[1].set_title('(b) Selection strategy (seeds 1-2)', loc='left'); ax[1].set_ylim(0, 100)
fig.tight_layout(); save(fig, 'f_adapt')
# ---- f_unseen: baseline recall of withheld families, LGBM vs XGB
fig, ax = plt.subplots(figsize=(3.5, 2.4)); w = .38
l = [ms([r['recall'] for r in rows if r['strategy'] == 'hard' and r['det'] == 'lgbm' and r['fam'] == f and r['k'] == 0]) for f in FAMS]
x = [np.mean([r['recall'] for r in rows if r['strategy'] == 'hard' and r['det'] == 'xgb' and r['fam'] == f and r['k'] == 0]) for f in FAMS]
ax.bar(np.arange(5) - w / 2, [a for a, _ in l], w, yerr=[b for _, b in l], color=C['blue'], capsize=1.5, error_kw={'lw': .7}, label='LightGBM (5 seeds)'); ax.bar(np.arange(5) + w / 2, x, w, color=C['orange'], label='XGBoost (seed 1)')
ax.axhline(50, color=C['red'], lw=.8, ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels(['DoS/\nDDoS', 'Brute\nForce', 'Web\nAttack', 'Port\nScan', 'Bot'], fontsize=6.5); ax.set_ylabel('Recall on unseen family (%)'); ax.legend(frameon=False, fontsize=6); ax.set_ylim(0, 100)
fig.tight_layout(); save(fig, 'f_unseen')
# ---- f_newenv: transfer variants
tr = load('x6_transfer')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7)); VS = [('V0', 'V0 earlier loop', C['red']), ('V1', 'V1 attack-only', C['orange']), ('V2', 'V2 gate', C['grey']), ('V3', 'V3 threshold', C['sky']), ('V4', 'V4 anchor', C['green']), ('V5', 'V5 anchor+thr.+gate', C['blue'])]
KS = [10, 25, 50, 100, 200]
for v, n, c in VS:
    for a, met in ((ax[0], 'rec'), (ax[1], 'fpr')):
        m = [np.mean([r[met] for r in tr if r.get('det') == 'lgbm' and r.get('variant') == v and r.get('k') == k]) for k in KS]; a.plot(range(5), m, '-o', ms=3, lw=1.2, color=c, label=n)
ax[1].set_yscale('log'); ax[1].axhline(1, color='k', lw=.8, ls='--'); ax[1].text(0, 1.15, '1% target', fontsize=6.5)
b = [r for r in tr if r.get('det') == 'lgbm' and r.get('variant') == 'base']
ax[0].axhline(np.mean([r['rec'] for r in b]), color='k', lw=.8, ls=':'); ax[1].axhline(np.mean([r['fpr'] for r in b]), color='k', lw=.8, ls=':')
for a in ax: a.set_xticks(range(5)); a.set_xticklabels(KS); a.set_xlabel('Labeled attack flows per family, $k$')
ax[0].set_ylabel('Recall (%)'); ax[1].set_ylabel('False-positive rate (%), log scale'); ax[0].set_title('(a) Recall (dotted: no adaptation)', loc='left'); ax[1].set_title('(b) False-positive rate', loc='left'); ax[0].legend(frameon=False, fontsize=6, ncol=1, loc='upper left')
fig.tight_layout(); save(fig, 'f_newenv')
# ---- f_shap
sh = json.load(open('/tmp/zta/results/x8_shap.json')); n = 12
fig, ax = plt.subplots(figsize=(3.5, 2.9)); ax.barh(range(n)[::-1], sh['mean_abs_shap'][:n], color=C['blue']); ax.set_yticks(range(n)[::-1]); ax.set_yticklabels(sh['features'][:n], fontsize=6.5); ax.set_xlabel('Mean |SHAP value| (log-odds)')
fig.tight_layout(); save(fig, 'f_shap')
# ---- f_closed
cl = load('x7_closedloop'); fig, ax = plt.subplots(figsize=(3.5, 2.6)); KS = [0, 10, 50, 200]
for f, c in zip(FAMS, cols):
    m = [np.mean([r['compromised_full']['attack_success'] for r in cl if r['fam'] == f and r['k'] == k]) for k in KS]; ax.plot(range(4), m, '-o', ms=3, lw=1, color=c, label=f)
m = [np.mean([r['compromised_full']['attack_success'] for r in cl if r['k'] == k]) for k in KS]; ax.plot(range(4), m, '-', lw=2.2, color='k', label='Mean')
ax.axhline(1, color=C['red'], lw=.8, ls='--'); ax.set_xticks(range(4)); ax.set_xticklabels(KS); ax.set_xlabel('Labeled attack flows per family, $k$'); ax.set_ylabel('Attack success (%), compromised identity'); ax.legend(frameon=False, fontsize=6)
fig.tight_layout(); save(fig, 'f_closed')
