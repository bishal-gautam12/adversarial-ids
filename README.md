# Adversarial Robustness of ML-Based Network Intrusion Detection


Code for the project *"Evaluating and Improving the Adversarial Robustness of
ML-Based Network Intrusion Detection Under Realistic Attacker Constraints."*

This repository trains baseline IDS models, attacks them with constrained
adversarial evasion, defends them, and reports an honest before/after
comparison — across two datasets, with a monitoring dashboard.

---

## Read this first (scope, honestly)

This is a **correct, runnable, tunable skeleton** — not a tuned, "maximum
accuracy" system. Accuracy comes from the real datasets plus hyperparameter
tuning on your own hardware, neither of which can be done in a sandbox. What
this code gives you:

- A clean, modular implementation of all ten proposal stages.
- The realistic-attacker **constraint model**, which is the methodological
  core of the project.
- Sensible, defensible defaults you will need to **justify and tune**, not
  accept blindly.
  

Three things you must own, because your supervisor and examiners will push on
them:

1. **The mutable/immutable feature map (`src/constraints.py`) is a defensible
   default, not ground truth.** Which traffic features an attacker can actually
   control is itself a research judgement. Defend your choices. The shortcut
   ablation shows how much rides on it: without 16 Tier C features
   (destination port, TCP initial windows, flag counts) the trees detect
   attacks as well as before, but random search evades the Random Forest on
   53.5% instead of 5.2% of flows at k = 1.5 (`shortcut_ablation.json`).
   Adversarial training brings that back down to 1.4% (`shortcut_defense.json`).
   Freezing the Subflow features matters too: when the forward Subflow
   features follow the attacker's padding, the hardened XGBoost without the
   shortcut features is evaded on 17.9-41.7% instead of 3.4-6.8% of flows
   (`subflow_attacker_check.json`). Re-hardening it with evasions found under
   the same rule brings that back to 3.7-8.0% (`subflow_defense.json`).
2. **Numbers in the report must come from real runs on CICIDS2017 / UNSW-NB15**,
   not from the synthetic demo, which only proves the pipeline works.
3. **Constrained attacks may produce weak adversarial examples.** If the attack
   success rate is low under constraints, that is a valid empirical finding —
   constraints make evasion harder — not a failure. Report it as such.

---

## What was verified, and what was not

- Verified by running the actual code: the metric formulas (ASR, Robustness
  Score, Defense Recovery Rate) and the constraint projection (freeze /
  in-range / increase-only). The full non-torch dependency stack (numpy,
  scipy, pandas, scikit-learn, xgboost, imbalanced-learn) installs and imports.
- **Not executed in the build sandbox:** the torch-backed white-box path
  (MLP + ART FGSM/PGD/JSMA). The CPU-only PyTorch wheel lives on an index the
  sandbox could not reach, and the CUDA wheel exceeds its disk quota. The ART
  calls in `src/attacks.py` follow standard ART 1.18 signatures and were
  reviewed, but you should run `python tests/smoke_test.py` on your own machine
  as the first thing you do (see below) to confirm the whole stack end-to-end.

---

## Setup

Requires **Python 3.10–3.12**.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins `numpy<2.0` and `adversarial-robustness-toolbox<1.19`
on purpose — newer numpy breaks this ART release. Keep the pins.

PyTorch: `pip install -r requirements.txt` installs a CPU build, which is fine.
If you have an NVIDIA GPU and want speed for adversarial training, install the
matching CUDA build of torch from pytorch.org instead.

### Confirm the install works (do this before anything else)

```bash
python tests/smoke_test.py
```

This runs the entire pipeline on tiny synthetic data in under a minute and
checks the metrics and constraints. If it passes, your environment is good. It
is **not** an experiment — it proves plumbing, nothing more.

---

## Get the datasets

The datasets are not included (too large — CICIDS2017 is ~1.1GB, UNSW-NB15
~380MB as CSVs) and must be downloaded. `data/raw/` and `results/` are both
git-ignored: GitHub hard-rejects files over 100MB, and the CICFlowMeter CSVs
blow well past that, so never commit them, even by accident with `git add -A`.

- **CICIDS2017 (primary).** Use the **corrected** release (Engelen et al. 2021),
  not the original — the original has labelling errors, infinity values, and
  duplicates. Put the CSV files in `data/raw/cicids2017/`.
- **UNSW-NB15 (secondary, cross-validation).** Put its CSV files in
  `data/raw/unsw_nb15/`.

See `data/README.md` for details. Then point `config.yaml` at them and set
`dataset: cicids2017`.

---

## File structure

```
adversarial-ids/
├── config.yaml              # tunable settings for stages 1-5 (seed, split, models)
├── requirements.txt
├── kaggle_train.py          # stages 1-5 on Kaggle (the full data needs >8 GB RAM)
│
├── data/README.md           # how/where to download the datasets
│
├── src/                     # the library — importable, no side effects on import
│   ├── config.py            # loads config.yaml; resolves results/<dataset>/... paths
│   ├── utils.py             # seeding, logging, JSON IO, reserved key-column names
│   ├── schema.py            # *** three-tier constraint model: Tier A/B/C, formulas, inequalities (CICIDS2017 + UNSW-NB15) ***
│   ├── constraints.py       # *** projections (naive / consistent), sanitize, validate, budgets ***
│   ├── attacks.py           # hand-rolled constrained PGD/FGSM/JSMA, ART black-box wrappers, ASR
│   ├── data_loaders.py      # CICIDS2017 / UNSW-NB15 (original files) / synthetic loaders
│   ├── preprocess.py        # clean, session split, MinMax-scale, families; (optional SMOTE)
│   ├── models_classical.py  # Random Forest, XGBoost, SVM
│   ├── models_neural.py     # MLP (white-box target and transfer surrogate)
│   ├── metrics.py           # clean metrics, ASR (3.1), Robustness Score (3.2), DRR (3.3)
│   └── pipeline.py          # stages 1-5 only: preprocess, train, clean eval
│
├── scripts/
│   ├── 00_make_session_split.py  # an ALTERNATIVE split generator (not the saved split; see below)
│   ├── 00_make_unsw_split.py     # UNSW-NB15 split: by time within each capture day; test rows seen in train dropped
│   ├── 01_preprocess.py          # stage 1-2
│   ├── 02_train_baseline.py      # stage 3-4 (--dataset, --only <model>)
│   ├── 03_evaluate_clean.py      # stage 5 (--dataset) -> summary.json, clean_summary.json
│   ├── run_all.py                # stages 1-5 in one command
│   ├── build_eval_artifacts.py   # bounds, novelty, families, clean_per_family (+ checks)
│   ├── export_dashboard_summary.py  # experiment JSONs -> results/<dataset>/summary.json
│   ├── verify_results.py         # re-derives every dashboard number; exits non-zero on mismatch
│   ├── validate_constraints.py   # checks every formula/inequality on raw CSV rows
│   ├── validate_constraints_unsw.py  # the same for UNSW-NB15, plus a projection self-test
│   ├── plot_evaluation.py        # confusion / ROC / PR / metric-bar figures
│   ├── plot_cross_dataset.py     # cross-dataset figures from comparison.json -> results/cross_dataset/figures/
│   └── infer.py                  # score an external flow CSV (WIP — see Status)
│
├── experiments/             # stages 6-8: every attack/defence number comes from here
│   ├── run_attacks.py            # white-box FGSM/PGD/JSMA, naive vs consistent, budget sweep (--dataset)
│   ├── run_blackbox.py           # transfer, HopSkipJump, ZOO against RF/XGB/SVM (--dataset)
│   ├── run_oracle.py             # feasible-box random-search oracle, all four models (--dataset)
│   ├── check_eps_vs_k.py         # oracle validity + is eps or k the binding budget?
│   ├── run_defense.py            # adversarial training: RandomForest, XGBoost
│   ├── run_control.py            # control: same data, no adversarial rows (trees)
│   ├── eval_hardened.py          # hardened trees at larger budgets, second evaluation sample
│   ├── run_defense_svm_mlp.py    # adversarial training: MLP, SVM (+ MLP control)
│   ├── run_svm_control.py        # control for the hardened SVM
│   ├── compare_svm_seeds.py      # SVM defence across training seeds -> svm_seed_summary.json
│   ├── compare_tree_mlp_seeds.py # tree and MLP defences across training seeds -> tree_mlp_seed_summary.json
│   ├── run_shortcut_ablation.py  # retrain without 16 shortcut features -> shortcut_ablation.json
│   ├── run_shortcut_defense.py   # adversarial training of the ablated trees -> shortcut_defense.json
│   ├── check_subflow_attacker.py # re-test the trees with forward Subflow features attacker-influenced
│   ├── run_subflow_defense.py    # re-harden the ablated XGBoost under the Subflow rule -> subflow_defense.json
│   ├── check_increase_only.py    # does evasion depend on SHRINKING flows? -> increase_only_check.json
│   ├── audit_unsw.py             # audit of the original UNSW-NB15 files -> results/unsw_nb15/audit.json
│   ├── unsw_clean_breakdown.py   # UNSW-NB15 clean errors by source TTL -> clean_breakdown.json
│   ├── run_ttl_ablation.py       # UNSW-NB15: retrain without the TTL (and TCP header) features -> ttl_ablation.json
│   ├── check_attacker_models.py  # UNSW-NB15: increase-only attacker; attacker that sets its TTL -> attacker_checks.json
│   ├── run_unsw_defense.py       # UNSW-NB15: adversarial training of the trees, with control -> defense_summary.json
│   ├── check_unsw_rf_threshold.py  # UNSW-NB15: control Random Forest at the hardened one's false alarms -> rf_threshold_check.json
│   ├── check_unsw_formulas.py    # derived-feature checks on UNSW-NB15 (exploratory)
│   └── compare_datasets.py       # CICIDS2017 vs UNSW-NB15 side by side, from recorded results -> results/cross_dataset/comparison.json
│
├── dashboard/app.py         # Streamlit dashboard (reads results/<dataset>/summary.json and
│                            #   results/cross_dataset/comparison.json)
├── notebooks/               # scratch notebooks
├── tests/smoke_test.py      # stages 1-5 on synthetic data + metric formula checks
│
└── results/<dataset>/       # *.json and figures/*.png are tracked in git;
                             # models/, models_adv/, processed/ and the split parquet are not
```

---

## Execution sequence (how to run it)

All commands are run from the repository root with the venv active
(experiment drivers also work from any directory).

**Stages 1-5 — data and baseline models.** On a machine with enough RAM:

```bash
python tests/smoke_test.py              # synthetic, ~1 min: proves the install works
python scripts/01_preprocess.py         # Stage 1-2: load, clean, session split, scale
python scripts/02_train_baseline.py     # Stage 3-4: train RF, XGBoost, SVM, MLP
python scripts/03_evaluate_clean.py     # Stage 5:   clean metrics -> summary.json
```

The full CICIDS2017 frame needs well over 8 GB of RAM, so in practice stages
1-5 run on Kaggle with `kaggle_train.py` (see `KAGGLE_SETUP.md`); copy its
`run/<dataset>/{processed,models}` into `results/<dataset>/`.

Preprocessing uses the session split in
`results/<dataset>/split_assignment.parquet` when that file exists. **The saved
file for CICIDS2017 is the split every reported number uses.** It was made by
code that is not in this repository (key `(Src IP, Dst IP, Dst Port, Protocol)`
with a 30 s window, 'Attempted' rows dropped, families under 200 rows grouped as
`rare`; see `split_report.json`). `scripts/00_make_session_split.py` makes a
*different* split and refuses to overwrite the saved one.

**Evaluation artifacts.** Then build (or check) what the experiments read:

```bash
python scripts/build_eval_artifacts.py            # compare rebuilt vs saved; writes nothing
python scripts/build_eval_artifacts.py --write    # write only the ones that are missing
```

**UNSW-NB15 (in progress)** — data, split, preprocessing and constraint model:

```bash
python experiments/audit_unsw.py                    # -> results/unsw_nb15/audit.json (~1 min)
python scripts/00_make_unsw_split.py                # -> results/unsw_nb15/split_assignment.parquet, split_report.json
python scripts/01_preprocess.py --dataset unsw_nb15 # -> results/unsw_nb15/processed/ (~1 min)
python scripts/build_eval_artifacts.py --dataset unsw_nb15 --only bounds --write
python scripts/validate_constraints_unsw.py         # -> results/unsw_nb15/constraint_validation.json
python scripts/02_train_baseline.py --dataset unsw_nb15   # -> results/unsw_nb15/models/ (--only SVM etc. trains one model)
python scripts/03_evaluate_clean.py --dataset unsw_nb15   # -> clean_summary.json, summary.json
python scripts/build_eval_artifacts.py --dataset unsw_nb15 --only clean_per_family --write
python experiments/unsw_clean_breakdown.py         # -> results/unsw_nb15/clean_breakdown.json (~6 min)
python scripts/build_eval_artifacts.py --dataset unsw_nb15 --only novelty --write   # (~1 min)
python experiments/run_attacks.py  --dataset unsw_nb15   # -> results/unsw_nb15/attack_summary.json
python experiments/run_oracle.py   --dataset unsw_nb15   # -> feasible_box_oracle.json
python experiments/run_blackbox.py --dataset unsw_nb15   # -> blackbox_summary.json (~70 min)
python experiments/run_ttl_ablation.py                   # -> models_ablation/, ttl_ablation.json (~45 min)
python experiments/check_attacker_models.py              # -> attacker_checks.json (~40 min; needs models_ablation/)
python experiments/run_unsw_defense.py                   # -> models_adv/, defense_summary.json (~3 h; needs models_ablation/)
python experiments/check_unsw_rf_threshold.py            # -> rf_threshold_check.json (~20 min; needs models_adv/)
python scripts/export_dashboard_summary.py --dataset unsw_nb15   # -> summary.json (dashboard input)
python scripts/verify_results.py --dataset unsw_nb15             # checks it (~5 min; --fast skips re-predicting)

# both datasets: compare the recorded results (seconds; runs no model)
python experiments/compare_datasets.py                   # -> results/cross_dataset/comparison.json
python scripts/plot_cross_dataset.py                     # -> results/cross_dataset/figures/*.png
streamlit run dashboard/app.py                           # pick the dataset in the sidebar; the Cross-Dataset
                                                         #   tab reads comparison.json
```

`run_attacks.py`, `run_oracle.py` and `run_blackbox.py` default to CICIDS2017, take `--smoke DIR`
for a tiny test run, and refuse to overwrite their result file without `--force`.
`check_attacker_models.py` (UNSW-NB15 only) takes the same two options. `run_unsw_defense.py`
(UNSW-NB15 only) takes `--smoke DIR` and `--seed`, reuses saved pools and models, and never
overwrites its summary; `check_unsw_rf_threshold.py` takes `--smoke DIR` and never overwrites either.

**Stages 6-8 — attacks and defences**, in dependency order:

```bash
python experiments/run_attacks.py          # -> attack_summary.json
python scripts/validate_constraints.py     # -> constraint_validation.json (needs the raw CSVs)
python experiments/run_blackbox.py         # -> blackbox_summary.json
python experiments/run_oracle.py           # -> feasible_box_oracle.json
python experiments/check_eps_vs_k.py       # -> eps_vs_k_check.json (reads the oracle file)
python experiments/check_increase_only.py  # -> increase_only_check.json
python experiments/run_defense.py          # -> models_adv/{RandomForest,XGBoost}.joblib, defense_summary.json
python experiments/run_control.py          # -> models_adv/*_control.joblib, control_ablation.json
python experiments/eval_hardened.py        # -> hardened_budget_sweep.json
python experiments/run_defense_svm_mlp.py  # -> models_adv/{MLP,SVM}*, processed/adv_train_*.npy, defense_svm_mlp_summary.json
python experiments/run_svm_control.py      # -> svm_control_summary.json
# optional: repeat the SVM defence with other training seeds (each ~2.5-3 h), then compare
python experiments/run_defense_svm_mlp.py --seed 7   --only svm --svm-control   # -> defense_svm_mlp_summary_s7.json
python experiments/run_defense_svm_mlp.py --seed 123 --only svm --svm-control   # -> defense_svm_mlp_summary_s123.json
python experiments/compare_svm_seeds.py    # -> svm_seed_summary.json
# optional: the same for the tree and MLP defences (per seed: trees ~2.5 h, control ~25 min, MLP ~10 min)
python experiments/run_defense.py --seed 7                # -> models_adv/*_s7.joblib, defense_summary_s7.json
python experiments/run_control.py --seed 7                # -> models_adv/*_control_s7.joblib, control_ablation_s7.json
python experiments/run_defense_svm_mlp.py --seed 7 --only mlp   # -> defense_mlp_summary_s7.json
#   (repeat the three lines with --seed 123)
python experiments/compare_tree_mlp_seeds.py   # -> tree_mlp_seed_summary.json
python experiments/run_shortcut_ablation.py    # -> models_ablation/, shortcut_ablation.json (~70 min)
python experiments/run_shortcut_defense.py     # -> models_ablation/*_control, *_hardened, shortcut_defense.json (~70 min)
python experiments/check_subflow_attacker.py   # -> subflow_attacker_check.json (~30 min)
python experiments/run_subflow_defense.py      # -> models_ablation/XGBoost_ablated_hardened_subflow, subflow_defense.json (~65 min)
python scripts/export_dashboard_summary.py # -> summary.json (dashboard input; reformats the files above,
                                           #    incl. the "Attack Simulation" tab from increase_only_check.json)
python scripts/verify_results.py           # checks summary.json against y_test, the saved models and its sources
streamlit run dashboard/app.py             # Stage 10
```

The experiment drivers read their settings from constants at the top of each
file, not from `config.yaml`.

### Status: what is and is not reproducible from this repository

- Reproducible: stages 1-5 (given the raw CSVs and the saved split), the
  evaluation artifacts (checked by `build_eval_artifacts.py`), and every
  `experiments/` output listed above.
- `feasible_box_oracle.json` is produced by `experiments/run_oracle.py` and
  `constraint_validation.json` by `scripts/validate_constraints.py` (both
  rewritten after the original scripts were lost, and re-run under the current
  constraint model: 11 Tier A / 14 Tier B features, 11 inequalities).
  `experiments/check_eps_vs_k.py` reads the oracle's MLP value from
  `feasible_box_oracle.json`, so run the oracle first.
- **No producer in the repository** (made by code that was not kept): the
  figures `novelty.png`, `per_family_detection.png`, `split_composition.png`,
  `feature_importance_tiers.png`.
- UNSW-NB15 is in progress. Done: the loader for the four original files,
  the audit (`experiments/audit_unsw.py`), the split
  (`scripts/00_make_unsw_split.py`), preprocessing, the constraint model
  (the UNSW_NB15 profile in `schema.py`, checked by
  `scripts/validate_constraints_unsw.py`) and the four baseline models with
  their clean evaluation (`clean_summary.json`, `clean_per_family.json`,
  `experiments/unsw_clean_breakdown.py` -> `clean_breakdown.json`). Clean
  accuracy is 98.9-99.4%, but unlike CICIDS2017 the models raise false
  alarms (0.26-1.13% of benign flows). All errors but at most 20 per model
  fall on flows whose source TTL (sttl) is 62, 254 or 255, the slice that
  holds 99.98% of the test attacks; inside it ROC-AUC is 0.81-0.94 and
  XGBoost, SVM and MLP flag 65-76% of its benign flows. XGBoost puts 97% of
  its importance on sttl, dttl and ct_state_ttl. Attacks (`run_attacks.py`,
  `run_oracle.py`, `run_blackbox.py` with `--dataset unsw_nb15`): naive
  attacks give no valid flow; consistent white-box attacks evade the MLP on
  0-0.74% of flows at k = 1.5-20 (40% without a budget); random search at
  k = 1.5 evades the Random Forest on 43.1% of flows, XGBoost on 8.8% and
  the MLP and SVM on none; transfer from the MLP evades the Random Forest on
  8.2% (k = 1.5) and 48.2% (k = 20); HopSkipJump and ZOO evade at most 8.0%.
  TTL ablation (`experiments/run_ttl_ablation.py` -> `ttl_ablation.json`):
  retrained without sttl, dttl and ct_state_ttl, the Random Forest, XGBoost
  and MLP keep almost the same recall and false alarms, but random search at
  k = 1.5 then evades the Random Forest on 61.3% of flows (43.2% with them),
  XGBoost on 24.9% (8.3%) and the MLP on 10.1% (0%); also dropping swin,
  dwin, stcpb and dtcpb changes little. Attacker checks
  (`experiments/check_attacker_models.py` -> `attacker_checks.json`): an
  attacker that sets its own TTL evades the saved Random Forest on 98.8% of
  flows, XGBoost on 100% and the MLP on 30.8% by changing sttl alone (about
  30% each if it keeps to (state, sttl, dttl) combinations seen in
  training). An attacker that may not shrink any Tier A feature evades the
  Random Forest by random search on 21.0% of flows at k = 1.5 (43.2%
  two-sided) but on 69.0% at k = 20 (65.5%), and PGD on the MLP as often as
  before (1,497 vs 1,460 flows without a budget). Defences
  (`experiments/run_unsw_defense.py` -> `defense_summary.json`): adversarial
  training on random-search evasions found at k = 5 (a search that reaches
  both ends of the budget), against a control fitted on the same 100,000
  clean rows. At k = 20 it cuts random-search evasion of XGBoost from 21.8%
  to 6.9% (no-TTL model: 78.4% to 7.1%) with no rise in false alarms, and of
  the Random Forest from 81.7% to 1.2% (no-TTL: 99.5% to 4.8%); transfer
  from the MLP falls to at most 2 flows. The control does not help (XGBoost
  26.6% at k = 20). The Random Forest's gain is not free: its false alarms
  rise from 0.26% to 1.03% of benign flows, and in the mixed-TTL slice from
  17% to 69%, about where XGBoost already was. Flagging that much explains
  part of the gain (`experiments/check_unsw_rf_threshold.py` ->
  `rf_threshold_check.json`): the control with its threshold lowered to the
  same false alarms is evaded on 4.0% of flows at k = 1.5 (hardened 1.2%)
  but on 24.0% at k = 20 (1.2%), and without the TTL features on 11.3% and
  68.6% (1.3% and 4.8%). Only the search the models were trained on and MLP
  transfer are tested; an attacker who adapts to the hardened model is not.
- **Cross-dataset comparison** (`experiments/compare_datasets.py` ->
  `results/cross_dataset/comparison.json`; figures from
  `scripts/plot_cross_dataset.py`). It puts the recorded results of both
  datasets side by side and runs nothing new; `--check` reports whether the
  file is out of date. Each pair of results carries Wilson intervals, the
  difference between the datasets with a Newcombe interval, and a note saying
  whether the two experiments used the same protocol. Holds on both datasets:
  naive FGSM and PGD never produce a valid flow; query-based attacks find far
  fewer evasions of the trees than random search; dropping the shortcut
  features (CICIDS2017: destination port, TCP window and flag features;
  UNSW-NB15: the TTLs) costs at most 0.2 points of clean accuracy but makes
  both trees much easier to evade; adversarial training holds both trees to
  at most 7.0%. Does not hold: the robustness ranking. The random-search oracle
  at k = 1.5 evades the CICIDS2017 MLP most (47.9%) and its Random Forest
  least (10.6%); on UNSW-NB15 it evades the Random Forest most (43.1%) and the
  MLP and SVM not at all. The tree defences used different searches (one-sided
  on CICIDS2017, two-sided on UNSW-NB15), so they are compared at k = 1.5,
  where the search changes UNSW-NB15 results by at most 1.8 points.
- **The dashboard covers both datasets.** `scripts/export_dashboard_summary.py
  --dataset unsw_nb15` builds the UNSW-NB15 summary from that dataset's files:
  white-box and black-box rows as for CICIDS2017, random search from
  `ttl_ablation.json` (the same one-sided step), the tree defence from
  `defense_summary.json` (rows named `random_search_two_sided`, because that
  run used the two-sided step) and the Attack Simulation tab from
  `attacker_checks.json`, including the attacker that sets its own TTL.
  `scripts/verify_results.py --dataset unsw_nb15` passes all three levels. A
  Cross-Dataset tab shows `comparison.json`: the rates side by side with
  their intervals, the model rankings, the shortcut ablation and the tree
  defence. No MLP, SVM or multi-seed defence was run on UNSW-NB15, so those
  sections stay empty there.
- **Random search understates evasion at k = 5 and 20.** Its step
  (x * (1 + n), n ~ N(0, 0.02-0.6)), shared by the experiments/ scripts,
  reaches x/k but rarely scales a feature up by more than about 3x, so at
  large budgets it mostly explores decreases. Its ASR there is a lower bound
  (comparisons within one script use the same search). On UNSW-NB15 the
  increase-only search of `check_attacker_models.py`, which reaches x*k,
  evades the no-TTL MLP on 63.4% of flows at k = 20 against 15.1% for the
  two-sided search. `run_oracle.py` (k = 1.5, with corner and axis draws)
  is not affected.
- **All results use the budget-keeping projector.** Before commit
  f935ee2 the projection's last repair could move a Tier A feature outside
  the relative budget (on CICIDS2017, adding packets forced Flow Duration
  up), and `validate()` did not check the budget, so such flows were counted:
  CICIDS2017 PGD on the MLP at k = 1.5 was 44.6% then and is 36.0% now.
  `make_projector` now keeps every flow inside the budget and
  `validate(..., budget=)` checks it. Every CICIDS2017 result is re-run
  with it, the defences (`run_defense.py` onwards) included. The seed-42
  defence results moved by at most 11 points, mostly at k = 1.5, and none
  of their conclusions changed; the seed 7 and 123 results moved more (see
  the seed bullet below). On UNSW-NB15 the leak
  was rare: the re-run attack, oracle, TTL-ablation, attacker-check and
  black-box results differ from the old ones by at most two flows.
- `scripts/infer.py` does not scale its input and expects a 77-feature layout;
  do not report its predictions yet.

---

## Key design decisions (and their trade-offs)

- **MinMax scaling, not standardization.** Keeps every feature in `[0,1]` so an
  L-infinity epsilon is a fixed fraction of each feature's range — directly
  interpretable. Standardization would make epsilon mean different things per
  feature.
- **Class weighting on by default; SMOTE off.** SMOTE interpolates new "flows"
  that may be physically invalid and, done wrong, leaks across the split. It is
  available (`preprocess.use_smote: true`) but train-split only — use with care.
- **The relative budget is two-sided** (each Tier A feature may move within
  [x/k, x·k]), so it lets an attacker shrink a flow. `check_increase_only.py`
  tests stricter attacker models on the white-box attacks against the MLP. With
  **add-only** (totals and maxima may only grow; minima may move either way,
  since injected packets or gaps can lower them), PGD ASR changes by at most
  3 points (36.0% -> 35.0% at k=1.5). With **increase-only** (every Tier A
  feature may only grow) it falls to 26.4% at k=1.5 and 55.5% at k=20. So
  evasion does not depend on removing traffic, but part of it relies on
  lowering per-packet minima. On UNSW-NB15 all four Tier A features are
  totals or delays, so add-only is increase-only there;
  `check_attacker_models.py` finds PGD on the MLP unchanged by it but
  random-search evasion of the trees 30-60% lower at k = 1.5.
- **Black-box constraint handling is post-hoc projection + honest
  re-measurement**, not constraint-aware search. Projecting a black-box result
  can destroy its adversarial property — which correctly shows constraints make
  the attacker's job harder. This is a stated limitation, not a bug.
- **Defence results vary with the training seed.** Every defence was repeated
  with training seeds 7, 42 and 123 (`svm_seed_summary.json`,
  `tree_mlp_seed_summary.json`); the robustness table in `summary.json` is seed
  42 only. The tree results are stable (hardened 0.2-3.0% at every budget). For
  the MLP, PGD and JSMA stay at or below 1.2%, and random search after hardening
  ranges from 12.7% to 17.4% at k = 5. For the SVM, hardening lowers
  random-search evasion in every seed (by 19-40 points on average) and raises
  JSMA evasion at k = 5 and 20 in every seed (by 16-20 points); its effect on
  PGD is not consistent (it changes direction at k = 5 and 20). Before the
  projector fix the seeds disagreed more (hardened-MLP random search 12.4-35.1%
  at k = 5, hardened-SVM PGD 0.2-29.3% at k = 1.5); do not quote those numbers.
- **Tree robustness depends on shortcut features.** Retrained without 16 Tier C
  features (destination port, TCP initial window sizes, TCP flag counts), both
  trees detect attacks as well as before (recall 99.2%), but random search at
  k = 1.5 evades the Random Forest on 53.5% of flows instead of 5.2% and
  XGBoost on 52.4% instead of 28.1%. The MLP changes by at most 5.4 points.
  Adversarial
  training restores the ablated trees (random-search evasion 1.4-2.3% for
  Random Forest, 3.4-6.8% for XGBoost at k = 1.5-20; `shortcut_defense.json`),
  but the hardened XGBoost leans on Subflow Fwd Bytes (53.2% of its
  importance), which the constraint model freezes although padding would
  change it. When the forward Subflow features scale with the attacker's
  forward totals, random search evades that model on 17.9%, 26.2% and 41.7%
  of flows at k = 1.5, 5 and 20 (`subflow_attacker_check.json`); the other
  hardened trees, including both full-feature ones, stay at or below 3.8%,
  and transfer attacks are unchanged. Re-hardened with evasions generated
  under the same rule, the XGBoost is evaded on 3.7%, 5.5% and 8.0% with the
  rule and 3.7-7.4% without it (`subflow_defense.json`), so adversarial
  training recovers when it sees the attacker it is tested against. Without adversarial
  training, the trees' robustness holds only while these features are both
  informative and immutable; report it that way.
- **The input sanitizer is not an effective defence.** It repairs naive
  samples into valid flows, but 46.9–98.2% of them still evade (PGD on the
  MLP), more often than a consistent attack at small budgets (36.0% at
  k=1.5). Its repair moves about a fifth of them outside the attacker's
  budget; counting only those inside, 31.9% evade at k=1.5
  (`defended.in_budget` in `attack_summary.json`).
- **DRR is a secondary measure.** Report ASR before -> after first. DRR also
  counts changes in detection before the attack, so it can exceed 1 or go
  negative. Quote only the one-population DRR in `summary.json`; the `drr`
  saved by `run_defense.py` and `run_defense_svm_mlp.py` mixes populations.
- **Kernel SVM is subsampled** (`models.svm.train_subsample`: 200,000 of the
  1,480,474 training rows) because an RBF SVM cannot train on millions of rows.
  RF and XGBoost use the full data. Report the subsample size.
- **Derived-feature recomputation (`src/schema.py`, `DERIVED`) uses only
  formulas verified against real CICIDS2017 rows**; anything unverified stays
  Tier C (immutable). A consistent attack writes Tier A only and recomputes
  Tier B after every step; a naive attack writes Tier A and Tier B directly.
  Defend the specific formulas, not the mechanism.

---

## Troubleshooting

- **ART import error / numpy errors.** You have numpy >= 2.0. Reinstall with the
  pins: `pip install "numpy<2.0"`. ART < 1.19 requires it.
- **`torch` install is huge or fails.** The default wheel may pull large CUDA
  packages. For a CPU-only machine, install the CPU build of torch from
  pytorch.org.
- **SVM training never finishes.** Lower `models.svm.train_subsample` in
  `config.yaml`.
- **Black-box attacks are too slow.** Lower the sample count and HopSkipJump
  budget in the constants at the top of `experiments/run_blackbox.py` (the
  `attacks:` block in `config.yaml` is not read by the experiment drivers).
- **Dashboard shows nothing.** Run the pipeline first — it reads
  `results/<dataset>/summary.json`.
