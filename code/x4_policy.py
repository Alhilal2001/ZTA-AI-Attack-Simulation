"""X4: Zero Trust policy-engine experiments on CIC-IDS2017 test flows (items 9,10,11,24,25).
A regimes (full / no-R6 / policies-only / neutral...), B pre-access redesign (lagged decisions, context-only / early-feature first request),
C one-at-a-time sensitivity + Latin-hypercube global sensitivity, D friction decomposition, E robustness to the assumed context distributions."""
import copy, sys, time
from emulate import *
import policy as P_
from scipy import stats
store = JL('x4_policy')
fam_all = pd.read_parquet(f'{D}/working_2017.parquet', columns=['family'])['family'].values
EARLY = ['Init Fwd Win Byts', 'Init Bwd Win Byts', 'Fwd Seg Size Min', 'SYN Flag Cnt']
SEEDS = [int(x) for x in os.environ.get('SEEDS','1,2,3,4,5').split(',')]
QUICK = bool(os.environ.get('QUICK'))
def load_scores(seed, det):
    z = np.load(f'{R}/preds/2017_random_{seed}_{det}.npz'); te = z['te']; P = np.zeros(len(fam_all), np.float32); P[te] = z['p']
    y = (fam_all != 'BENIGN').astype(int)[te]; return te, P, y
def sess(seed, te, y, cfg, scen='compromised', kmin=5, kmax=30):
    Sl, att = P_.build_sessions(y, seed, cfg, scen, kmin, kmax); S = np.where(Sl >= 0, te[np.where(Sl >= 0, Sl, 0)], -1)
    ctx = P_.draw_context(Sl, att, seed, cfg, scen); return S, att, ctx
def go(P, S, att, ctx, **kw):
    o = P_.run(P, S, att, ctx, **kw); return P_.summarize(o), o
def rec(key, **kw): 
    if not store.has(key): store.add(key, **kw)

early_cache = {}
def early_scores(seed):
    if seed in early_cache: return early_cache[seed]
    d = Data('2017', split_seed=seed); ci = [d.fi[c] for c in EARLY]
    m = fit('lgbm', d.X[d.tr][:, ci], d.y[d.tr], seed=seed); Pe = np.zeros(len(d.y), np.float32); Pe[d.te] = proba(m, d.X[d.te][:, ci])
    q = metrics(d.y[d.te], Pe[d.te]); q.update(tpr_at_fpr(d.y[d.te], Pe[d.te])); early_cache[seed] = (Pe, q); return early_cache[seed]

for seed in SEEDS:
    for det in ('lgbm', 'xgb'):
        te, P, y = load_scores(seed, det)
        # ---- A regimes
        for scen, tag in (('compromised', 'ci'), ('neutral', 'neu')):
            S, att, ctx = sess(seed, te, y, P_.CFG, scen)
            for name, kw in (('full', {}), ('noR6', dict(use_r6=False)), ('policies_only', dict(use_ml=False, use_r6=False)),
                             ('ml_only', dict(use_context=False)), ('ml_only_noR6', dict(use_context=False, use_r6=False))):
                rec(f'A|{det}|{tag}|{name}|{seed}', det=det, scen=tag, regime=name, seed=seed, **go(P, S, att, ctx, **kw)[0])
        # ---- B pre-access redesign (compromised + neutral)
        Pe, q = early_scores(seed); rec(f'Bq|{seed}', seed=seed, **q)
        for scen, tag in (('compromised', 'ci'), ('neutral', 'neu')):
            S, att, ctx = sess(seed, te, y, P_.CFG, scen)
            for name, kw in (('oracle_current_flow', {}), ('lag_ctx_first', dict(lag=True)), ('lag_early_first', dict(lag=True, P0=Pe)),
                             ('lag_ctx_first_noR6', dict(lag=True, use_r6=False)), ('lag_early_first_noR6', dict(lag=True, P0=Pe, use_r6=False))):
                rec(f'B|{det}|{tag}|{name}|{seed}', det=det, scen=tag, regime=name, seed=seed, **go(P, S, att, ctx, **kw)[0])
        # ---- D friction decomposition (compromised, full policy, lagged = deployable)
        S, att, ctx = sess(seed, te, y, P_.CFG, 'compromised'); s_, o = go(P, S, att, ctx, lag=True, P0=Pe)
        v, b = o['valid'], (~o['is_att'])[:, None] & o['valid']; ch = o['dec'] >= 1; blocked = ~o['granted']
        pdet = np.where(v, P[np.where(S >= 0, S, 0)], 0) >= 0.5          # detector alarm on the flow itself
        out = dict(det=det, seed=seed, n_ben_req=int(b.sum()),
                   detector_fp=100 * float((pdet & b).sum() / b.sum()), any_challenge=100 * float((ch & b).sum() / b.sum()), blocked=100 * float((blocked & b).sum() / b.sum()),
                   hard_deny=100 * float(((o['dec'] == 2) & b).sum() / b.sum()), failed_challenge=100 * float(((o['dec'] == 1) & ~o['granted'] & b).sum() / b.sum()))
        for r, nm in enumerate(['R1_entitlement', 'R2_device', 'R3_network', 'R4_mfa_tier', 'R5_risk', 'R6_session']):
            out[f'rule_{nm}'] = 100 * float((o['rule'][:, :, r] & b).sum() / b.sum())
        for t, nm in enumerate(['low', 'medium', 'high', 'critical']):
            m = b & (o['tier'] == t); out[f'tier_{nm}_n'] = int(m.sum()); out[f'tier_{nm}_challenged'] = 100 * float((ch & m).sum() / max(m.sum(), 1)); out[f'tier_{nm}_blocked'] = 100 * float((blocked & m).sum() / max(m.sum(), 1))
        for r, nm in enumerate(P_.RES):
            m = b & (o['tier'] == P_.TIER[r]) & (ctx['res'] == r); out[f'res_{nm}_challenged'] = 100 * float((ch & m).sum() / max(m.sum(), 1)); out[f'res_{nm}_blocked'] = 100 * float((blocked & m).sum() / max(m.sum(), 1))
        out['sensitive_ci_attack_success'] = {t: 100 * float((o['granted'] & (o['tier'] == i) & (o['is_att'][:, None] & v)).sum() / max(((o['tier'] == i) & (o['is_att'][:, None] & v)).sum(), 1)) for i, t in enumerate(['low', 'medium', 'high', 'critical'])}
        rec(f'D|{det}|{seed}', **out)
        # ---- E context-distribution robustness (lgbm, lag)
        if det == 'lgbm':
            def variant(**ch):
                c = copy.deepcopy(P_.CFG)
                for k, vv in ch.items():
                    sec, key = k.split('.'); c[sec][key] = vv
                c['attack_neutral'] = c['legit']; return c
            V = {'paper': {}, 'att_mild(25%unm,30%ext,20%off,50%mfa,15%oot)': {'attack_ci.dev': [.55, .20, .25], 'attack_ci.net': [.40, .25, .35], 'attack_ci.off': .20, 'attack_ci.mfa': .50, 'attack_ci.oot': .15},
                 'att_harsh(70%unm,80%ext,60%off,10%mfa,60%oot)': {'attack_ci.dev': [.10, .20, .70], 'attack_ci.net': [.05, .15, .80], 'attack_ci.off': .60, 'attack_ci.mfa': .10, 'attack_ci.oot': .60},
                 'legit_noisy(60/20/20 dev,40/30/30 net,30%off,50%mfa,3%oot)': {'legit.dev': [.60, .20, .20], 'legit.net': [.40, .30, .30], 'legit.off': .30, 'legit.mfa': .50, 'legit.oot': .03},
                 'legit_clean(95/4/1,80/18/2,5%off,90%mfa,0.2%oot)': {'legit.dev': [.95, .04, .01], 'legit.net': [.80, .18, .02], 'legit.off': .05, 'legit.mfa': .90, 'legit.oot': .002},
                 'neutral(att=legit)': 'neutral'}
            for vn, ch in V.items():
                scen = 'neutral' if ch == 'neutral' else 'compromised'; cfg = P_.CFG if ch == 'neutral' else variant(**ch)
                S, att, ctx = sess(seed, te, y, cfg, scen)
                for nm, kw in (('full', dict(lag=True, P0=Pe)), ('noR6', dict(lag=True, P0=Pe, use_r6=False)), ('policies_only', dict(use_ml=False, use_r6=False))):
                    rec(f'E|{vn}|{nm}|{seed}', variant=vn, regime=nm, seed=seed, **go(P, S, att, ctx, cfg=cfg, **kw)[0])
    print('A,B,D,E seed', seed, flush=True)

if QUICK: sys.exit(0)
# ---- C sensitivity (lgbm, seeds 1..3 for OAT; LHS on seed 1) – deployable (lagged) configuration
te, P, y = load_scores(1, 'lgbm'); Pe, _ = early_scores(1)
def cfg_with(**ch):
    c = copy.deepcopy(P_.CFG)
    for k, v in ch.items():
        if '.' in k: sec, key = k.split('.'); c[sec][key] = v
        else: c[k] = v
    c['attack_neutral'] = c['legit']; return c
def eval_cfg(cfg, w=None, tau_shift=0.0, seeds=(1, 2, 3), kmin=5, kmax=30):
    rs = []
    for sd in seeds:
        te_, P_s, y_ = load_scores(sd, 'lgbm'); Pe_s, _ = early_scores(sd)
        S, att, ctx = sess(sd, te_, y_, cfg, 'compromised', kmin, kmax)
        rs.append(go(P_s, S, att, ctx, cfg=cfg, w=w or P_.W, tau_shift=tau_shift, lag=True, P0=Pe_s)[0])
    return {k: float(np.mean([r[k] for r in rs])) for k in ('attack_success', 'containment', 'benign_friction', 'benign_blocked', 'false_alarm', 'flows_to_revoke')}
OAT = {'mfa_legit': [.90, .94, .98, 1.0], 'mfa_att': [0.0, .05, .10, .20, .30], 'lam': [.5, .6, .7, .8, .9], 'theta': [.3, .4, .5, .6, .7],
       'w_p': [.35, .5, .7, .85], 'tau_shift': [-.10, -.05, 0, .05, .10], 'session_len': [(2, 10), (5, 30), (20, 60)],
       'legit.mfa': [.5, .6, .7, .8, .9], 'legit.off': [.05, .15, .30], 'attack_ci.mfa': [.0, .1, .2, .4, .6], 'attack_ci.oot': [.1, .2, .4, .6]}
for par, vals in OAT.items():
    for v in vals:
        key = f'C|oat|{par}|{v}'
        if store.has(key): continue
        kw = {}; w = None; ts = 0.0; kmin, kmax = 5, 30; ch = {}
        if par == 'w_p':
            rest = (1 - v) / (1 - P_.W['p']); w = {k: (v if k == 'p' else P_.W[k] * rest) for k in P_.W}
        elif par == 'tau_shift': ts = v
        elif par == 'session_len': kmin, kmax = v
        else: ch[par] = v
        store.add(key, param=par, value=str(v), **eval_cfg(cfg_with(**ch), w, ts, kmin=kmin, kmax=kmax))
    print('OAT', par, flush=True)
# Latin hypercube over 9 parameters, 200 samples (single session seed, split seed 1)
from scipy.stats import qmc
rngs = qmc.LatinHypercube(d=9, seed=11).random(200)
lo = np.array([.90, .0, .5, .3, .35, -.1, .5, .05, .0]); hi = np.array([1.0, .30, .9, .7, .85, .1, .9, .30, .6])
names = ['mfa_legit', 'mfa_att', 'lam', 'theta', 'w_p', 'tau_shift', 'legit.mfa', 'legit.off', 'attack_ci.mfa']
for i, u in enumerate(rngs):
    key = f'C|lhs|{i}'
    if store.has(key): continue
    x = lo + u * (hi - lo); a = dict(zip(names, x)); rest = (1 - a['w_p']) / (1 - P_.W['p']); w = {k: (a['w_p'] if k == 'p' else P_.W[k] * rest) for k in P_.W}
    ch = {k: float(a[k]) for k in ('mfa_legit', 'mfa_att', 'lam', 'theta', 'legit.mfa', 'legit.off', 'attack_ci.mfa')}
    store.add(key, params={k: float(v) for k, v in a.items()}, **eval_cfg(cfg_with(**ch), w, float(a['tau_shift']), seeds=(1,)))
print('X4 DONE')
