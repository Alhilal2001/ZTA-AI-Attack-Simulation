# ZTA + AI attack simulation and adaptive defense

Code, policy-as-code rules and raw results for the paper "Integrating Zero Trust Architecture with AI-Driven Attack Simulation and Adaptive Machine-Learning Defense for Private Companies" (N. A. Alhilal, King Faisal University, IS 611).

## Contents

| Files | What they are |
|---|---|
| `policy_rules.yaml`, `policy_engine.py` | Policy-as-code: rules R1-R6, risk weights, tier thresholds, session-trust constants, and a reference policy decision point. Run: `pip install pyyaml && python policy_engine.py` |
| `code/core.py`, `code/emulate.py`, `code/policy.py` | Shared library: data loading, detectors (Random Forest, XGBoost, LightGBM, rule baseline), leave-one-attack-family-out campaigns, feedback loop, Zero Trust simulation. |
| `code/x1_indist.py` ... `code/x9_mcnemar.py`, `code/x3b_evasion_block.py` | Experiments: in-distribution detection, unseen attack families, evasion, policy engine, transfer 2017 to 2018, closed loop, TreeSHAP. |
| `code/x10_iot2023.py` | Check on a derived copy of CICIoT2023 (random split and leave-one-family-out, 5 seeds). The copy has no capture order, so the capture-aware split was not run. |
| `code/mt_*.py`, `code/mf_*.py` | Scripts that build tables and figures from the results (they are not needed to rerun the experiments). |
| `results/x*.jsonl`, `results/x8_shap.json`, `results/x9_mcnemar.json`, `results/iot2023_results.jsonl` | Raw per-seed results, one line per experiment, seed, detector and configuration. |
| `code/README_reproduction.md` | Detailed run order from the author's earlier course package. The data-preparation scripts (`prep/`) are not included; set `ZTA_DATA` and `ZTA_RES` to your own data and results folders. |

## Data

The datasets are public and are not redistributed: CIC-IDS2017 and CSE-CIC-IDS2018 (Canadian Institute for Cybersecurity, University of New Brunswick) and CICIoT2023 (Neto et al., Sensors 2023). Download them from their official sources.

## Notes

Part of these experiments also appear in the author's IS 614 course paper (same code base). Results are means over 5 seeds unless stated; the closed-loop and new-network experiments use 3 seeds.

License: MIT.
