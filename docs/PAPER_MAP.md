# Paper → code map

Every table, figure and quantitative claim in the manuscript, with the script
that produces it and the artefact it lands in. Tables are named by their caption
rather than by number so this file survives manuscript renumbering.

All paths are relative to the repository root. Nothing under `results/` is
tracked; every script creates its own output directory and none overwrites an
existing file.

---

## Prerequisite: the prediction cache

`scripts/evaluate.py` fits all five transforms for all three seeds and writes
`data/preds_prob/<transform>/<transform>_seed<seed>.npy` — a dict holding the
out-of-fold training probabilities `(65870, 5)`, the test probabilities
`(16489, 5)`, and a SHA-256 fingerprint over both.

Everything in the "cache-only" column below reads that cache through
`src/data/preds_cache.py` instead of re-fitting, which is what keeps the
analyses mutually consistent and cheap. **Run Stage 1 first.**

---

## Methods (§2)

| Manuscript element | Script / module | Output |
|---|---|---|
| §2.1 Dataset, "Label structure of the ESCAPE benchmark" | — (benchmark as released) | `data/final/*.parquet`, tracked in this repository |
| §2.2 Metrics, bootstrap convention, the honest-threshold definition | `src/utils/metrics.py` | — |
| §2.3 "Feature representation (330 numeric columns)" | matrices ship in `data/final/`; `scripts/regen_ctd_fixed.py` regenerates the 147 CTD columns, and `docs/DATA.md` defines the other seven families | `data/final/`, `data/final_v2/` |
| §2.3 ESM-2 provenance: checkpoint, layer, pooling, frozen encoder, PCA fitted on fold 1 only, 128 components at 96.2% variance | `docs/DATA.md` records the provenance; `scripts/pipeline_timing.py --stage esm` re-runs the embedding | `docs/DATA.md`, `results/pipeline_timing/` |
| §2.3 AAindex provenance: 566 AAindex1 properties, the 14 missing property-by-residue entries and their mean imputation, 15 components at 98.2% variance | `docs/DATA.md` | `docs/DATA.md` |
| §2.4 Backbone, "fit" vs "inference", the calibration caveat | `src/models/base.py`; measured by `scripts/calibration_analysis.py` | `results/analysis_v2/calibration/` |
| §2.5 The five multi-label transforms | `src/models/{binary_relevance,label_powerset,classifier_chain,ensemble_cc,probabilistic_cc}.py` | — |
| §2.6 Representativeness of the paired subset | `scripts/subset_representativeness.py` | `results/analysis_v2/subset_representativeness/` |
| §2.10 The concealed-activity selection rule | `scripts/pu_next_assay.py` (the rule), `scripts/concealed_activity.py` (its cost) | `results/analysis_v2/concealed_activity/` |

---

## §3.1 Improved average precision across all activity labels

| Manuscript element | Script | GPU | Output |
|---|---|---|---|
| "Average precision (%) on the ESCAPE test set" — the frontier table, *This work* rows | `scripts/evaluate.py` | yes | `results/benchmark_all_seeds.json`, `results/benchmark_summary.csv`, `data/preds_prob/` |
| Per-seed values behind that table (Supplementary "Per-seed benchmark of all five multi-label transforms") | `scripts/collate_benchmark.py` | cache-only | `results/benchmark_all_seeds.json`, `results/benchmark_summary.csv` |
| Bootstrap intervals; PCC's Antiparasitic interval `[26.26, 48.50]`; per-label significance against published point estimates | `scripts/paired_ci_analysis.py` | cache-only | `results/analysis_v2/paired_ci/` |
| "Computational cost of each transform" — fit and inference seconds | `scripts/evaluate.py` (timings recorded per run) | yes | `results/benchmark_all_seeds.json` |
| End-to-end cost from raw sequence: ESM-2 embedding, PCA projection, the remaining 202 descriptors, and the full 330-column matrix; end-to-end per transform; the out-of-fold pass that fixes the honest thresholds | `scripts/pipeline_timing.py` | yes (ESM stage) | `results/pipeline_timing/` |
| Tree ensembles trail the corresponding TabPFN transform at library defaults | `scripts/tree_baselines_*.py` → `scripts/tree_baselines_collate.py` | no (CPU, hours) | `results/tree_baselines/` |
| Figure: five-label and powered macro AP (`fig1_frontier`) | plotted from the frontier table | — | — |
| Figure: per-label AP, published vs this work (`fig2_perlabel`) | plotted from the frontier table + `paired_ci` intervals | — | — |
| Published-baseline rows and the provenance table (Supplementary "Provenance of the published baselines") | as reported by the ESCAPE authors — no code here | — | — |

---

## §3.2 Separating data-size effects from model gains

| Manuscript element | Script | GPU | Output |
|---|---|---|---|
| Which released map folder holds which modality (contact vs distance maps) | `scripts/escape_inference.py --mode modality_check` | yes | `results/analysis_v2/escape_repro/modality_check.json` |
| Re-running the released ESCAPE checkpoints over the 5,495 covered test peptides; reproduction fidelity (macro AP 72.18 vs published 72.12) | `scripts/escape_inference.py --mode test_subset` | yes | `results/analysis_v2/escape_repro/escape_test_subset.json` |
| "Paired comparison against ESCAPE on the 5,495 test peptides" — Δ full-data column, pooled paired margins | `scripts/escape_paired_compare.py` | cache-only | `results/analysis_v2/escape_repro/` |
| Δ fold-matched column, its 95% CIs, and the direct full-data-minus-fold-matched measurement | `scripts/fold_matched_protocol.py` | yes | `results/analysis_v2/fold_matched/` |
| Absolute mAP-5 / mAP-4 / per-label AP for every transform under both protocols and both row sets | `scripts/foldmatched_absolutes.py` | cache-only | `results/analysis_v2/foldmatched_absolutes/` |
| Checkpoint-averaging gains: what ESCAPE gains from averaging its two fold checkpoints, against what each transform gains from the same operation | `scripts/fold_matched_protocol.py` | yes | `results/analysis_v2/fold_matched/` |
| Half-context cost of 5.01 / 4.71 / 4.43 points motivating the experiment | `scripts/scaling_analysis.py` | yes | `results/scaling_benchmark/` |
| Supplementary "Representativeness of the paired subset" — prevalence, length, identity-band and coverage-by-decile comparisons; the logistic probe AUC; covered-vs-uncovered AP | `scripts/subset_representativeness.py` | cache-only | `results/analysis_v2/subset_representativeness/` |

Requires the ESCAPE checkpoints and structural maps — see `docs/DATA.md`.

---

## §3.3 Remote-homologue peptides show strongest gains

| Manuscript element | Script | GPU | Output |
|---|---|---|---|
| MMseqs2 search of test against in-context set; max identity per test peptide; the 32.4% ≥90% figure | `scripts/homology_analysis.py` | no (needs MMseqs2) | `results/analysis_v2/homology/` |
| "Homology stratification of the predefined test split" — five identity bands, the in-fold **and** paired counts for each, the number of adequately populated labels, and a 95% interval on every margin | `scripts/homology_bands_rebuild.py` | cache-only | `results/analysis_v2/homology_bands/` |
| Supplementary "Homology stratification under the matched protocol" — the same bands with one fold at a time as context | `scripts/homology_bands_rebuild.py --protocol matched` | cache-only | `results/analysis_v2/homology_bands/` |
| Cluster-level check: clustering a band against itself at 40% identity and re-scoring one representative per cluster (answers the request for a similarity-based partition) | `scripts/cluster_homologue.py` | no (needs MMseqs2) | `results/analysis_v2/cluster_homologue/` |

`homology_analysis.py --keep_tsv` also retains the raw MMseqs2 hit table
(~167 MB), which the band rebuild and the per-label identity joins reuse.

---

## §3.4 Sequence-only information is sufficient

| Manuscript element | Script | GPU | Output |
|---|---|---|---|
| "Feature-group attribution on the stratified 4,000-peptide subsample" — group-only, leave-one-out and permutation columns | `scripts/feature_group_attribution.py` | yes | `results/analysis_v2/feature_attribution/` |
| Supplementary "Per-activity feature-group attribution" — the same group-only arm resolved by activity | **no separate run.** `feature_group_attribution.csv` already carries `AP_<activity>` for every arm; the supplementary table is the `arm == "only"` rows of those five columns | cache-only | `results/analysis_v2/feature_attribution/feature_group_attribution.csv` |
| Per-descriptor direction: single-descriptor AUC and point-biserial correlation for all 330 descriptors against each activity, with shared bootstrap intervals and Benjamini–Hochberg FDR over the 1,320 tests; the sign reversals | `scripts/descriptor_direction.py` | no | `results/analysis_v2/descriptor_direction/` |
| Structural-branch ablation: zero / uniform-noise / swapped maps, max change 0.056 macro AP, 2.1e-5 max probability shift | `scripts/escape_structure_ablation.py` | yes | `results/analysis_v2/escape_repro/` |

---

## §3.5 Dependence helps mainly for scarce activities

| Manuscript element | Script | GPU | Output |
|---|---|---|---|
| Oracle conditional-predictability ceiling (mAP-4 76.73 vs BR floor 71.74); per-transform recovery percentages; per-activity oracle lift (`fig5_dependence`) | `scripts/oracle_dependence_ceiling.py` | yes | `results/label_dependence/oracle/` |
| Joint vs product held-out log-likelihood (−0.28266 vs −0.30271, +0.0200 nats/peptide) | `scripts/joint_likelihood_dependence.py` | yes | `results/label_dependence/joint_likelihood/` |
| CC soft vs hard chain context (69.70 → 72.43 mAP-4) | `scripts/cc_context_ablation.py` | yes | `results/analysis_v2/cc_context/` |
| CC-hard oracle recovery (−40.8% → +13.7%) | `scripts/cc_hard_followups.py` | cache-only | `results/analysis_v2/cc_hard_followups/` |
| "OR-gate violations" table, **probability** column — 0.00 (LP), 11.33 (PCC), 34.75 (BR), 39.51 (ECC), 44.85 (CC) | `scripts/orgate_analysis.py` → `consistency_audit_mean.csv`, column `prob_violation_rate` ×100 | cache-only | `results/analysis_v2/orgate/` |
| Same table, **at threshold** column — 1.23 (LP), 1.13 (PCC), 1.60 (BR), 1.85 (ECC), 2.06 (CC). One check per peptide per seed: 16,489 × 3 = 49,467 per transform, 247,335 over the five | `scripts/orgate_analysis.py` → `consistency_audit_mean.csv`, column `any_violation_rate` ×100 (the union of `orphan_child_rate` and `empty_parent_rate`) | cache-only | `results/analysis_v2/orgate/` |
| PCC's Antiparasitic gain over BR (+2.91, `[+0.81, +5.29]`) | `scripts/paired_ci_analysis.py` | cache-only | `results/analysis_v2/paired_ci/` |

---

## §3.6 Ranking activities from partial positive evidence

| Manuscript element | Script | GPU | Output |
|---|---|---|---|
| "Assay prioritization" table — Hit@1, MRR and pooled PU-AP at m = 0, 1, 2; eligible counts 4,235 / 1,035 / 250; the permuted-label control | `scripts/pu_next_assay.py` | cache-only | `results/analysis_v2/pu_next_assay/` |
| Hit@1 decomposed by which activity is concealed (97.77% antibacterial … 3.03% antiparasitic) | `scripts/pu_next_assay.py` → `pu_next_assay_by_target.csv` | cache-only | `results/analysis_v2/pu_next_assay/` |
| Table footnote — paired differences PCC-joint minus BR at each m, PCC-joint minus the permuted control, and the top-ranked-assay-positive margin | `scripts/paired_prioritization.py` | cache-only | `results/analysis_v2/paired_prioritization/` |
| The fixed cohort: the 250 peptides eligible at m = 2, scored at every m | `scripts/paired_prioritization.py` | cache-only | `results/analysis_v2/paired_prioritization/` |
| Concealing every confirmed activity in turn rather than only the rarest | `scripts/concealed_activity.py` | cache-only | `results/analysis_v2/concealed_activity/` |
| Conditional-posterior slicing, renormalisation and marginalisation | `src/utils/prioritization.py` | — | — |
| The LP and PCC joint posteriors every row above conditions on | `scripts/assay_prioritization.py --fit_lp --fit_pcc` | GPU | `results/analysis_v2/prioritization/joints/{lp,pcc}_joint_seed{42,1665,8914}.npy` |

**Run `scripts/assay_prioritization.py` first.** It is the only producer of the
joint posteriors, and `pu_next_assay.py`, `paired_prioritization.py` and
`concealed_activity.py` all read them. Verified behaviour when they are absent:
`pu_next_assay.py` and `concealed_activity.py` complete with the Binary
Relevance rows only, dropping the LP and PCC arms, so a BR-only table means the
joints are missing; `paired_prioritization.py` exits with a `FileNotFoundError`
naming the directory, since each of its contrasts has a joint arm on one side.

**The permuted control was corrected during revision.** `scripts/pu_next_assay.py`
documents the defect and the fix in its docstring, and `--permuted_mode broken`
reproduces the original submission's behaviour exactly. The published
permuted-control values changed; no other row of the table did.

---

## Supplementary

| Manuscript element | Script | GPU | Output |
|---|---|---|---|
| "Per-seed benchmark of all five multi-label transforms" — AP, threshold metrics, wall-clock, per seed | `scripts/evaluate.py` → `scripts/collate_benchmark.py` | yes → cache-only | `results/benchmark_all_seeds.json` |
| "Calibration of the per-activity probabilities" — Brier, ECE, predicted/observed mass, the reliability diagrams, and the isotonic bound | `scripts/calibration_analysis.py` | cache-only | `results/analysis_v2/calibration/` |
| "Representativeness of the paired subset" | `scripts/subset_representativeness.py` | cache-only | `results/analysis_v2/subset_representativeness/` |
| "Provenance of the published baselines" | as reported by the original publications — no code here | — | — |
| "Conventional tree-ensemble baselines" — XGBoost, CatBoost and random forest at defaults and tuned, under both protocols | `scripts/tree_baselines_rf.py`, `scripts/tree_baselines_xgboost.py`, `scripts/tree_baselines_catboost.py` → `scripts/tree_baselines_collate.py` | no (CPU, hours) | `results/tree_baselines/` |
| "Context-size scaling sweep" — n ∈ {250, 1250, 6250, 31250, 65870} for BR / LP / CC | `scripts/scaling_analysis.py --strategy all` | yes | `results/scaling_benchmark/` |
| "Homology stratification under the matched protocol" | `scripts/homology_bands_rebuild.py --protocol matched` | cache-only | `results/analysis_v2/homology_bands/` |
| "Per-activity feature-group attribution" | a view on `scripts/feature_group_attribution.py` output — see §3.4 above | cache-only | `results/analysis_v2/feature_attribution/` |
| "Where the accuracy comes from" — the prevalence floor, the random-initialisation arm, the shuffled-context arm and the pre-trained checkpoint on one axis | `scripts/random_init_control.py`, `scripts/shuffled_context_control.py` | yes | `results/analysis_v2/random_init/` and `results/analysis_v2/shuffled_context/` |
| "The multi-label transforms, with a worked example" | `src/models/` (the worked example is illustrative, no code) | — | — |

---

## Utility scripts

| Script | Purpose |
|---|---|
| `scripts/train.py` | Fit one transform for one seed and log to MLflow. The smallest useful entry point. |
| `scripts/collate_benchmark.py` | Rebuild the benchmark tables from the cached probabilities without refitting. |
| `scripts/regen_ctd_fixed.py` | Regenerate the 147 CTD columns with corrected amino-acid group definitions. |
| `scripts/materialize_features.py` | Write the shipped Parquet matrices back out as CSV for outside tooling. |

---

## Runtime expectations

Order of magnitude on one 48 GB GPU, full 65,870-peptide context:

| Stage | Cost |
|---|---|
| `evaluate.py`, all five transforms × 3 seeds | hours — PCC alone is ~4,100 s of inference per seed, ECC ~3,800 s |
| `fold_matched_protocol.py`, `feature_group_attribution.py` | hours |
| `tree_baselines_*.py` | hours, CPU only, dominated by the hyperparameter search |
| `random_init_control.py`, `shuffled_context_control.py` | tens of minutes each, GPU |
| `oracle_dependence_ceiling.py`, `cc_context_ablation.py`, `joint_likelihood_dependence.py` | tens of minutes to hours |
| `escape_inference.py`, `escape_structure_ablation.py` | minutes (small transformer, 5,495 peptides) |
| `pipeline_timing.py` | minutes, GPU for the ESM-2 stage only |
| `homology_analysis.py`, `cluster_homologue.py` | minutes, CPU, dominated by MMseqs2 |
| `assay_prioritization.py` | one GPU. Recorded: `--fit_lp` 948 s wall (the LP joint is 306 s per seed); `--fit_pcc` with the LP joints already cached, 14,267 s wall at `--chunk_size 4000`. Cache-only once both joints exist |
| `paired_ci_analysis.py`, `orgate_analysis.py`, `cc_hard_followups.py`, `pu_next_assay.py`, `paired_prioritization.py`, `concealed_activity.py`, `calibration_analysis.py`, `subset_representativeness.py`, `homology_bands_rebuild.py`, `foldmatched_absolutes.py`, `descriptor_direction.py`, `collate_benchmark.py` | minutes, CPU, cache-only |
