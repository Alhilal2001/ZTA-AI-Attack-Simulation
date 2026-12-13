# Reproducibility package — "Integrating Zero Trust Architecture with Scenario-Based Attack Emulation and Adaptive Machine-Learning Defense for Private Companies: An Offline Simulation Study"

Author: Nassir Ali Alhilal (IS 614, King Faisal University).
Everything in the paper's tables, figures and numbers is generated from the raw per-seed result files in `results/` by the scripts in `code/`.

## 1. Contents

| Folder / file | Content |
|---|---|
| `prep/prep_data.py`, `prep/merge_data.py` | Step 1–2: per-file cleaning, exact de-duplication, capped sampling (40,000 benign / 30,000 per attack family per file, seed 42) and cross-file de-duplication of the public CIC-IDS2017 and CSE-CIC-IDS2018 CSV files. Produces `working_2017.parquet`, `working_2018.parquet` (388,746 and 631,880 flows, 76 common features; 68 non-constant). `working_sets_report.json` records the counts. |
| `code/core.py` | Data loading (median imputation on the training part only, constant-feature removal), detectors (RF, XGBoost, LightGBM, rule baseline), metrics, capture-aware block split, JSONL result store. |
| `code/emulate.py` | LOAFO campaigns (capture-aware), feedback-selection strategies (hard, random, uncertainty, core-set, cluster-hard, density), evasion transforms (slow-down, padding), retraining loop. |
| `code/policy.py` | Zero Trust policy engine (roles, entitlements, rules R1–R6, risk score, trust deficit, session revocation, pre-access and reassessment variants), context generator. |
| `code/x1_indist.py` … `x8_shap.py`, `x3b_evasion_block.py` | Experiments E1–E6 (see paper Table "Experiments"). |
| `paper/` | LaTeX sources of the paper (`parts/`, generated `tables/`, `figures/`, `references.bib`, `build.sh`) and the compiled `draft.pdf`. |
| `code/mt_*.py`, `code/mf_*.py` | Generate every LaTeX table / macro (`tables/`) and every figure (`figures/`) from `results/`. |
| `results/*.jsonl` | Append-only raw results, one line per (experiment, seed, detector, configuration). |
| `results/preds/*.npz` | Test-set scores (seeds 1–5) used by the later analyses. |
| `logs/` | Execution logs. |
| `environment.txt` | Python 3.13.18 and package versions used (2 vCPU, 7 GB RAM cloud container). |
| `partitions/` | Index arrays of every capture-aware train/test split (seed 1–5) for both datasets. |

## 2. Data

The CSV files are public (Canadian Institute for Cybersecurity, University of New Brunswick): the "CICIDS2017 MachineLearningCSV" files (8 CSVs) and the "CSE-CIC-IDS2018 Processed Traffic Data for ML Algorithms" files (10 CSVs). They are not redistributed here. Put them in one folder and run `python prep/prep_data.py <csv> <2017|2018>` for each file (resumable), then `python prep/merge_data.py`.

## 3. Running (order used for the paper)

```
export ZTA_DATA=<folder with working_*.parquet and split_*.npz>   # default /tmp/zta/data
export ZTA_RES=<output folder>                                    # default /tmp/zta/results
cd code
python x1_indist.py        # E1  in-distribution detection, random + capture-aware
python x4_policy.py        # E4  policy engine, regimes, pre-access, friction, sensitivity
python x3_evasion.py ; python x3b_evasion_block.py   # E3 evasion
python x5_extra.py         # cluster bootstrap, near-duplicates, MMD, calibration, one-class
python x5_extra.py lat     # latency / throughput (run on an otherwise idle machine)
python x6_transfer.py      # E5  transfer 2017 -> 2018 with variants V0..V5
python x2_loafo.py         # E2  unseen campaigns, strategies, noise
python x7_closedloop.py    # E6  adaptive detector inside the policy engine
python x8_shap.py
python x9_mcnemar.py        # McNemar test LightGBM vs XGBoost (needs results/preds from x1)
python mt_indist.py ; python mt_policy.py ; python mt_evasion.py ; python mt_extra.py ; python mt_transfer.py ; python mt_loafo.py ; python mt_closed.py ; python mt_misc.py ; python mt_mcnemar.py
python mf_main.py ; python mf_adapt.py ; python check_macros.py   # tables, macros and figures -> paper/tables, paper/figures
cd ../paper && ./build.sh   # LaTeX (IEEE Access class file required)
```
All stochastic components are seeded (seed is part of every record key). Runs are resumable.

## 4a. Independent verification script
`verify/verify_independent.py <data> <results> <paper/tables> [retrain]` re-checks partitions, metrics, Eq. 1–3, paired tests/Holm and (with `retrain`) retrains one LightGBM from the raw working set. Log of the author's run: `verify/Independent_Verification_Log.txt` (66 checks, all passed). See also `Verification_Session_Plan_AR.md`.

## 4. Independent verification checklist (what the author must do before submission)

1. `python x1_indist.py` for seed 1 only (edit the seed list) and compare `2017|random|1|lgbm` with `results/x1_indist.jsonl` (F1 = 99.51, FPR = 0.119).
2. Re-run `x4_policy.py` and check that Table "pre-access variants" (LightGBM) gives attack success ≈ 0.19 % (compromised identity) and ≈ 0.75 % (context-neutral).
3. Open `partitions/` and check that no index appears both in a train and a test array, and that blocks adjacent to a test block are absent from the training set.
4. Re-compute three numbers by hand from `results/*.jsonl` (e.g. mean F1 over the five capture-aware seeds) and compare with the tables.
5. For every cited reference, open the publisher/arXiv page and compare title, authors, venue and year with `references.bib` (see the verification report).
6. Be able to explain, without the assistant, every equation of Section III, why the capture-aware split is used, what each variant V0–V5 does, and why the results contradict the first-draft numbers (see `Defense_Guide_AR.md`).
