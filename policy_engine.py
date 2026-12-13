"""Reference implementation of the policy engine described in Section 3.3.
Inputs are the request context plus the detector's attack probability p in [0,1].
NOTE: the resource and role tables of the experiments must be copied from the notebook."""
import yaml, pathlib
CFG = yaml.safe_load(open(pathlib.Path(__file__).with_name("policy_rules.yaml")))
ORDER = {"ALLOW": 0, "STEP-UP": 1, "DENY": 2}
W = CFG["risk_weights"]; TH = CFG["thresholds"]; ST = CFG["session_trust"]

def risk(p, d, n, a, s):
    return W["p"]*p + W["d"]*d + W["n"]*n + W["a"]*a + W["s"]*s

def update_trust(prev, p):
    return ST["decay"]*prev + ST["gain"]*p

def decide(req, p, trust_prev=0.0):
    """req: dict(tier, entitled, device in {compliant,non_compliant,unmanaged}, network in
    {corporate,vpn,external}, mfa bool, off_hours 0/1, device_risk, network_risk, sensitivity)"""
    tier = req["tier"]; hi = tier in ("high", "critical"); out = ["ALLOW"]
    if not req["entitled"]: out.append("DENY")                                   # R1
    if hi and req["device"] == "unmanaged": out.append("DENY")                   # R2
    elif hi and req["device"] == "non_compliant": out.append("STEP-UP")
    if req["network"] == "external":                                             # R3
        if tier == "critical": out.append("DENY")
        elif tier == "high": out.append("STEP-UP")
    if hi and not req["mfa"]: out.append("STEP-UP")                              # R4
    R = risk(p, req["device_risk"], req["network_risk"], req["off_hours"], req["sensitivity"])
    su, dn = TH[tier]                                                            # R5
    if R >= dn: out.append("DENY")
    elif R >= su: out.append("STEP-UP")
    trust = update_trust(trust_prev, p)                                          # R6
    revoke = trust >= ST["revoke_at"]
    return max(out, key=ORDER.get), trust, revoke

if __name__ == "__main__":
    print(decide(dict(tier="critical", entitled=True, device="unmanaged", network="external",
                      mfa=False, off_hours=1, device_risk=1, network_risk=1, sensitivity=1), p=0.9))
