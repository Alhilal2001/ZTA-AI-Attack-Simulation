"""Zero Trust policy engine and request/session simulator (paper Sec. III-D, Table 5, Eq. (1)-(3)). Vectorised over sessions."""
import numpy as np
RES = ['email', 'fileshare', 'crm', 'source', 'erp', 'hr', 'admin']
TIER = np.array([0, 0, 1, 1, 2, 2, 3])                      # 0 low, 1 medium, 2 high, 3 critical
BASE_W = np.array([.35, .35, .12, .09, .04, .027, .024])
ROLES = ['staff', 'engineer', 'finance', 'hr', 'contractor', 'it_admin']
ROLE_P = np.array([.35, .20, .10, .08, .10, .17 - .0]); ROLE_P = ROLE_P / ROLE_P.sum()
ENT = np.array([[1,1,1,0,0,0,0],[1,1,0,1,0,0,0],[1,1,1,0,1,0,0],[1,1,0,0,0,1,0],[1,1,0,0,0,0,0],[1,1,1,1,1,1,1]], bool)
TAU = np.array([[.50, .75], [.40, .65], [.30, .55], [.20, .45]])   # (tau1, tau2) per tier
W = dict(p=.70, d=.10, n=.08, o=.04, s=.08); SENS = np.array([0, .33, .66, 1.0])
CFG = dict(lam=.7, theta=.5, mfa_legit=.98, mfa_att=.10,
           legit=dict(dev=[.80, .10, .10], net=[.60, .30, .10], off=.15, mfa=.70, oot=.01),
           attack_ci=dict(dev=[.25, .25, .50], net=[.20, .20, .60], off=.40, mfa=.20, oot=.40))
CFG['attack_neutral'] = CFG['legit']

def build_sessions(y, seed, cfg=CFG, scenario='compromised', kmin=5, kmax=30):
    """group test flows into sessions: benign flows -> legitimate sessions, attack flows -> attack sessions.
    returns S (n_sess x kmax) index matrix into the flow array (-1 pad), is_attack per session."""
    rng = np.random.default_rng(seed); sess = []; att = []
    for label in (0, 1):
        idx = np.where(y == label)[0]; idx = idx[rng.permutation(len(idx))] if label == 0 else idx   # attack flows keep their (time) order
        i = 0
        while i < len(idx):
            L = int(rng.integers(kmin, kmax + 1)); sess.append(idx[i:i + L]); att.append(label); i += L
    S = -np.ones((len(sess), kmax), dtype=np.int64)
    for j, s in enumerate(sess): S[j, :len(s)] = s
    return S, np.array(att, bool)

def draw_context(S, is_att, seed, cfg=CFG, scenario='compromised'):
    rng = np.random.default_rng(seed + 7); n, K = S.shape
    prof = cfg['attack_ci'] if scenario == 'compromised' else cfg['attack_neutral']
    c = {}
    pr = lambda key: np.where(is_att[:, None], np.array(prof[key]), np.array(cfg['legit'][key]))
    def cat(P): u = rng.random(n)[:, None]; return (u > np.cumsum(P, 1)[:, :-1]).sum(1)
    c['dev'] = cat(pr('dev')); c['net'] = cat(pr('net'))                       # dev: 0 compliant 1 non-compliant 2 unmanaged; net: 0 corp 1 vpn 2 external
    c['off'] = rng.random(n) < np.where(is_att, prof['off'], cfg['legit']['off'])
    c['mfa'] = rng.random(n) < np.where(is_att, prof['mfa'], cfg['legit']['mfa'])
    c['role'] = rng.choice(len(ROLES), n, p=ROLE_P)
    # resource per request: tier-weighted choice among entitled resources, or among non-entitled ones with prob oot
    oot = rng.random((n, K)) < np.where(is_att, prof['oot'], cfg['legit']['oot'])[:, None]
    res = np.zeros((n, K), dtype=int)
    for r in range(len(ROLES)):
        m = c['role'] == r
        if not m.any(): continue
        for out, mask in ((False, ENT[r]), (True, ~ENT[r])):
            if not mask.any(): continue
            w = BASE_W * mask; w = w / w.sum(); sel = m[:, None] & (oot == out)
            res[sel] = rng.choice(len(RES), int(sel.sum()), p=w)
    c['res'] = res; c['u_step'] = rng.random((n, K))
    return c

def risk(p, dev, net, off, tier, cfg_w=W):
    d = np.array([0, .5, 1.0])[dev]; nn = np.array([0, .3, 1.0])[net]
    return cfg_w['p'] * p + cfg_w['d'] * d + cfg_w['n'] * nn + cfg_w['o'] * off + cfg_w['s'] * SENS[tier]

def run(P, S, is_att, ctx, cfg=CFG, use_r6=True, use_context=True, use_ml=True, tau=TAU, w=W, tau_shift=0.0, enforce=True, lag=False, P0=None):
    """P: attack probability per flow (array over the flow array S indexes into). Returns per-request outcome arrays (n x K)."""
    n, K = S.shape; valid = S >= 0
    p = np.where(valid, P[np.where(valid, S, 0)], 0.0) if use_ml else np.zeros((n, K))
    if lag:   # pre-access redesign: request t is decided from flows completed BEFORE it (flow t-1); request 0 uses only the early-feature score P0 (or none)
        p0 = np.zeros(n) if P0 is None else np.where(valid[:, 0], P0[np.where(valid[:, 0], S[:, 0], 0)], 0.0)
        p = np.concatenate([p0[:, None], p[:, :-1]], axis=1)
    res = ctx['res']; tier = TIER[res]; dev = ctx['dev'][:, None] * np.ones((1, K), int); net = ctx['net'][:, None] * np.ones((1, K), int)
    off = ctx['off'][:, None] * np.ones((1, K)); ent = ENT[ctx['role'][:, None], res]
    pass_p = np.where(is_att, cfg['mfa_att'], cfg['mfa_legit'])[:, None]
    taus = tau + tau_shift
    T = np.zeros(n); elevated = np.zeros(n, bool); revoked = np.zeros(n, bool); mfa = ctx['mfa'].copy()
    dec = np.zeros((n, K), int)          # 0 allow 1 stepup 2 deny
    granted = np.zeros((n, K), bool); r5hit = np.zeros((n, K), bool); r6hit = np.zeros((n, K), bool); stepped = np.zeros((n, K), bool)
    rule = np.zeros((n, K, 6), bool); revoke_t = -np.ones(n, int)
    Rscore = risk(p, ctx['dev'][:, None], ctx['net'][:, None], off, tier, w)
    for t in range(K):
        v = valid[:, t]; pt = p[:, t]
        T = np.where(v, cfg['lam'] * T + (1 - cfg['lam']) * pt, T)
        if use_r6:
            newrev = v & ~revoked & (T >= cfg['theta']); revoke_t = np.where(newrev & (revoke_t < 0), t, revoke_t); revoked |= newrev
        d_ctx = np.zeros(n, int); r = np.zeros((n, 6), bool)
        tt = tier[:, t]; dv = ctx['dev']; nt = ctx['net']
        r1 = ~ent[:, t]
        r2d = (dv == 2) & (tt >= 2); r2s = (dv == 2) & (tt == 1)
        r3d = (nt == 2) & (tt == 3); r3s = (nt == 2) & (tt == 2)
        r4s = (tt >= 2) & ~mfa
        ctx_deny = r1 | (use_context & (r2d | r3d)) if use_context else r1
        ctx_step = use_context & (r2s | r3s | r4s) & ~elevated
        Rt = Rscore[:, t]; thr1 = taus[tt, 0]; thr2 = taus[tt, 1]
        r5d = Rt >= thr2 if use_ml else np.zeros(n, bool); r5s = (Rt >= thr1) & ~r5d if use_ml else np.zeros(n, bool)
        r5s = r5s if use_ml else r5s
        deny = ctx_deny | r5d | (revoked & enforce if use_r6 else False)
        step = ~deny & (ctx_step | r5s)
        decision = np.where(deny, 2, np.where(step, 1, 0))
        passed = step & (ctx['u_step'][:, t] < pass_p[:, 0])
        # a passed challenge elevates the session (context step-ups are not repeated) and grants the request
        elevated = np.where(v & passed, True, elevated); mfa = np.where(v & passed, True, mfa)
        granted[:, t] = v & ((decision == 0) | passed)
        dec[:, t] = np.where(v, decision, 0); stepped[:, t] = v & step
        r5hit[:, t] = v & (r5d | r5s); r6hit[:, t] = v & revoked
        rule[:, t, 0] = v & r1; rule[:, t, 1] = v & (use_context & (r2d | r2s)); rule[:, t, 2] = v & (use_context & (r3d | r3s)); rule[:, t, 3] = v & r4s
        rule[:, t, 4] = v & (r5d | r5s); rule[:, t, 5] = v & revoked
    return dict(valid=valid, dec=dec, granted=granted, r5hit=r5hit, r6hit=r6hit, stepped=stepped, tier=tier, rule=rule, revoked=revoked, revoke_t=revoke_t, is_att=is_att)

def summarize(o):
    v = o['valid']; a = o['is_att'][:, None] & v; b = (~o['is_att'])[:, None] & v
    ch = o['dec'] >= 1                                   # challenged or denied (before the challenge outcome)
    blocked = ~o['granted']                              # finally not granted (denied or failed challenge)
    risk_trig = o['r5hit'] | o['r6hit']                  # triggered by detector-driven rules R5-R6
    out = dict(attack_success=100 * o['granted'][a].mean(), containment=100 * ch[a].mean(),
               benign_friction=100 * ch[b].mean(), benign_blocked=100 * blocked[b].mean(), false_alarm=100 * (ch & risk_trig)[b].mean(),
               hard_block_att=100 * (o['dec'] == 2)[a].mean(),
               att_sessions_revoked=100 * o['revoked'][o['is_att']].mean() if o['is_att'].any() else float('nan'),
               benign_sessions_revoked=100 * o['revoked'][~o['is_att']].mean(),
               flows_to_revoke=float(np.mean(o['revoke_t'][o['is_att'] & (o['revoke_t'] >= 0)] + 1)) if (o['is_att'] & (o['revoke_t'] >= 0)).any() else float('nan'),
               n_att=int(a.sum()), n_ben=int(b.sum()))
    return out
