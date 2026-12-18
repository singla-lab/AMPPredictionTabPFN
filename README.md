# AMPPredictionTabPFN

Code for **"In-Context Learning with Tabular Foundation Models and Problem
Transformations for Multilabel Antimicrobial Prediction."**

> 📊 **Benchmark:** ESCAPE — [Harvard Dataverse](https://doi.org/10.7910/DVN/C69MCD) · [BCV-Uniandes/ESCAPE](https://github.com/BCV-Uniandes/ESCAPE)

---

## What this is

A sequence-only pipeline for predicting the **multi-activity profile** of an
antimicrobial peptide — antibacterial, antifungal, antiviral, antiparasitic, and
the deterministic antimicrobial parent — on the ESCAPE benchmark (82,359
peptides, five labels).

330 interpretable sequence descriptors are paired with **TabPFN**, a tabular
foundation model that takes the labelled reference peptides as *in-context
samples* and returns a posterior in a single forward pass. There is no gradient
training on peptide data and no hyperparameter search at any stage.

Five standard multi-label transforms are compared on an identical feature
matrix, split, and backbone, differing only in how the five-label target is
factorized:

| Transform | Idea | Fits | Inference passes |
|---|---|---|---|
| **BR** — Binary relevance | one classifier per label; conditional-independence floor | $L$ | $L$ |
| **LP** — Label powerset | the whole activity profile is one class | 1 | 1 |
| **CC** — Classifier chain | labels predicted in order, one committed path | $L$ | $L$ |
| **ECC** — Ensemble classifier chains | 8 chains under sampled label orders, averaged | $8L$ | $8L$ |
| **PCC** — Probabilistic classifier chain | full joint over all $2^L$ profiles | $L$ | $2^L$ |

**Headline results.** Label powerset reaches five-label macro average precision
of **77.79%** against **72.12%** for the previously best-performing method, at
the *lowest* cost of the five transforms. The probabilistic classifier chain is
the first method to match or exceed the best published average precision on all
five labels simultaneously. Under the prior state of the art's own single-fold
protocol, where both methods see the same amount of labelled data, the advantage
is **+3.69 points** (95% CI +1.04 to +6.46). It is largest for remote homologues:
**+11.22 points** below 30% sequence identity, and **+8.26** there under the
matched protocol.

**Where the accuracy comes from.** Two controls remove one ingredient each. Built
from the same architecture at its own random initialisation, with the pre-trained
checkpoint never loaded, the model sits on the prevalence floor (11.88 BR / 11.97
LP against a floor of 11.84). Keeping the checkpoint but shuffling the in-context
labels gives 15.56 / 10.53. Both the pre-trained prior and a faithful context are
necessary, and neither is sufficient. Conventional tree ensembles on the identical
descriptor matrix trail the corresponding TabPFN transform by 4.2 to 5.9 points at
library defaults on the full-data protocol, and by 2.6 to 4.8 under the
fold-matched one. Tuning them narrows the gap to the best tuned tree to between
1.9 and 2.9 points across the four protocol-by-transform cells. That "best tuned
tree" is chosen after the fact on the test fold — a selection the baselines get
and TabPFN does not — so it flatters the trees, and the gap above is the
conservative reading.

---

## Quick start

```bash
git clone https://github.com/singla-lab/AMPPredictionTabPFN.git
cd AMPPredictionTabPFN

conda env create -f environment.yml
conda activate amptabpfn
pip install -e .

pytest -q                      # unit tests for the transforms, metrics, OR-gate
```

pip-only alternative:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

**The feature matrices ship with the repository.** `data/final/` holds the
330-descriptor matrices for all three splits as Parquet, ready to use — no
download, no feature extraction, no preprocessing:

| File | Peptides | Size |
|---|---:|---:|
| `data/final/final_fold1.parquet` | 32,948 | 39 MB |
| `data/final/final_fold2.parquet` | 32,922 | 39 MB |
| `data/final/final_test.parquet` | 16,489 | 20 MB |

Each is one row per peptide with `Hash`, the 330 descriptors, `Sequence`, and the
five labels. So the smallest end-to-end run is just:

```bash
python scripts/train.py --strategy lp --seed 42     # one transform, one seed
```

Parquet rather than CSV because the equivalent CSVs are 150 MB each and two of
them exceed GitHub's 100 MB per-file limit. Features are stored as float32, which
is **lossless for this pipeline** — `load_dataset` casts to float32 regardless,
so the array the models consume is bit-identical to the original CSVs. Paths are
resolved by suffix, so `load_dataset("data/final/final_test.csv")` reads the
Parquet file transparently and no existing code path changes. If you want CSVs on
disk for outside tooling:

```bash
python scripts/materialize_features.py
```

Only the ESCAPE checkpoints and structural maps (needed for §3.2 and the
structural ablation) must be fetched separately — see
**[docs/DATA.md](docs/DATA.md)**. Nothing under `results/` is tracked;
`docs/PAPER_MAP.md` says which script writes which output.

Three groups of analysis need a package that the default environment leaves out,
because each is used by one script only. The commented block at the end of
`requirements.txt` carries the exact pins:
`xgboost-cpu` and `catboost` for the tree-ensemble baselines, `statsmodels` for
the descriptor-direction analysis, and `transformers` and `modlamp` for the
end-to-end timing. Everything else in this README runs without them.

---

## Reproducing the paper

Every command below is run from the repository root. Scripts take `--device`
where they need a GPU; all of them write to `results/` and none overwrite an
existing file. `docs/PAPER_MAP.md` maps each table, figure, and quoted number in
the manuscript to the exact script and output artefact.

### Stage 0 — features and splits

Nothing to do: `data/final/` ships ready to use. Optionally regenerate the CTD
block (147 of the 330 columns) with corrected amino-acid group definitions,
which writes `data/final_v2/`:

```bash
python scripts/regen_ctd_fixed.py
```

### Stage 1 — the five-transform benchmark

*§3.1 "Improved average precision across all activity labels" — the frontier and
cost tables, both per-label figures, and the per-seed supplementary table.*

```bash
python scripts/evaluate.py --device cuda:0            # 5 transforms x 3 seeds, GPU, hours
python scripts/collate_benchmark.py                   # per-seed table from the caches
python scripts/paired_ci_analysis.py                  # seed-averaged bootstrap CIs
```

`evaluate.py` writes the canonical probability cache under `data/preds_prob/`
(5 transforms × 3 seeds, SHA-256 fingerprinted). **Every analysis below reads
that cache instead of re-fitting**, so once Stage 1 has run they are cheap and
mostly CPU-only.

End-to-end cost from raw sequence, including feature extraction:

```bash
python scripts/pipeline_timing.py --stage all --device cuda:0   # needs transformers, modlamp
```

### Stage 2 — ESCAPE baseline and the fold-matched protocol

*§3.2 "Separating data-size effects from model gains" — the paired-comparison
table, and the supplementary representativeness section.*

```bash
python scripts/escape_inference.py --mode modality_check --device cuda:0
python scripts/escape_inference.py --mode test_subset    --device cuda:0
python scripts/escape_paired_compare.py                       # paired bootstrap, 5,495 peptides
python scripts/fold_matched_protocol.py --device cuda:0 \
       --strategies BR LP CC PCC                             # one fold at a time as context
python scripts/foldmatched_absolutes.py                       # absolute scores under both protocols
python scripts/subset_representativeness.py                   # are the 5,495 representative?
```

### Stage 3 — homology stratification

*§3.3 "Remote-homologue peptides show strongest gains" — the identity-band table
and its matched-protocol supplement.*

Needs MMseqs2 on `PATH` (`conda install -c bioconda "mmseqs2=18.8cc5c"`).

```bash
python scripts/homology_analysis.py --sensitivity 7.5 --min_qcov 0.5
python scripts/homology_bands_rebuild.py              # 5 bands, both counts, CIs, both protocols
python scripts/cluster_homologue.py                   # cluster-level check within a band
```

### Stage 4 — is sequence enough?

*§3.4 "Sequence-only information is sufficient" — the feature-group attribution
table, its per-activity supplement, the descriptor directions, and the
structural-branch ablation.*

```bash
python scripts/feature_group_attribution.py --device cuda:0   # group-only / LOO / permutation
python scripts/escape_structure_ablation.py --device cuda:0   # zero / noise / swapped maps
python scripts/descriptor_direction.py                        # per-descriptor AUC and sign
```

`feature_group_attribution.py` already writes per-label average precision for
every arm, so the per-activity supplementary table is a view on its output
rather than a separate run — see `docs/PAPER_MAP.md`.

### Stage 5 — label dependence

*§3.5 "Dependence helps mainly for scarce activities" — the dependence figure and
the OR-gate coherence table.*

```bash
python scripts/oracle_dependence_ceiling.py --device cuda:0   # oracle headroom, per label
python scripts/joint_likelihood_dependence.py              # joint vs product log-likelihood
python scripts/cc_context_ablation.py --device cuda:0         # CC soft vs hard chain context
python scripts/cc_hard_followups.py                           # CC-hard oracle recovery
python scripts/orgate_analysis.py                             # OR-gate violations, both columns
```

### Stage 6 — next-assay prioritization

*§3.6 "Ranking activities from partial positive evidence" — the assay
prioritization table and its paired tests.*

```bash
python scripts/assay_prioritization.py --fit_lp --fit_pcc     # GPU: the LP and PCC joint posteriors
python scripts/pu_next_assay.py                               # Hit@1 / MRR / PU-AP, m = 0,1,2
python scripts/paired_prioritization.py                       # paired BR vs LP vs PCC, fixed cohort
python scripts/concealed_activity.py                          # the concealment rule and its cost
```

The first line is the only producer of the joint posteriors the other three
condition on, and it is the one GPU step in this stage. Run it first. Without
it, the three behave differently, and all three behaviours are intended:
`pu_next_assay.py` and `concealed_activity.py` drop the LP and PCC arms and
report the Binary Relevance rows alone, so a table that comes back BR-only means
the joints are missing rather than that the transforms failed;
`paired_prioritization.py` stops with a message naming the missing directory,
because every contrast it computes has a joint arm on one side.

### Stage 7 — controls on the source of accuracy

*Discussion and the supplementary "Where the accuracy comes from".*

```bash
python scripts/random_init_control.py                         # architecture at its own init
python scripts/shuffled_context_control.py --stage fit        # checkpoint kept, labels permuted
python scripts/shuffled_context_control.py --stage analyze    # score the permuted runs
```

### Stage 8 — conventional tree-ensemble baselines

*Supplementary "Conventional tree-ensemble baselines".* CPU only, hours. Needs
`xgboost-cpu==3.2.0` and `catboost==1.2.10`; the random forest uses scikit-learn.

```bash
python scripts/tree_baselines_rf.py
python scripts/tree_baselines_xgboost.py
python scripts/tree_baselines_catboost.py
python scripts/tree_baselines_collate.py              # the supplementary table
```

### Supplementary — context-size scaling

*Supplementary "Scaling with the number of in-context samples".*

```bash
python scripts/scaling_analysis.py --strategy all             # n = 250 ... 65,870
```

### Supplementary — calibration

*Supplementary "Calibration of the per-activity probabilities".*

```bash
python scripts/calibration_analysis.py                        # Brier, ECE, reliability, isotonic
```

---

## Repository layout

| Path | Contents |
|---|---|
| `src/models/` | the five multi-label transforms (`BinaryRelevance`, `LabelPowerset`, `ClassifierChain`, `EnsembleClassifierChain`, `ProbabilisticClassifierChain`) over a shared TabPFN backbone |
| `src/data/` | dataset loading (`loader.py`) and the SHA-256-verified prediction cache reader (`preds_cache.py`) |
| `src/utils/` | average precision and threshold metrics, bootstrap CIs, out-of-fold CV, OR-gate coherence, prioritization ranking, seeding |
| `scripts/` | one script per paper analysis; see `docs/PAPER_MAP.md` |
| `external/escape/` | vendored ESCAPE model code, for loading the released checkpoints — see `external/escape/NOTICE.md` |
| `tests/` | unit tests for the transforms, metrics and OR-gate utilities |
| `data/final/` | the 330-descriptor feature matrices for all three splits, ready to use |
| `docs/DATA.md` | the descriptor schema, its provenance, and how to obtain the ESCAPE checkpoints and structural maps |
| `docs/PAPER_MAP.md` | every manuscript table/figure → script → output artefact |

---

## Protocol notes

- **Split.** The predefined ESCAPE split is used unmodified: folds 1–2 (65,870
  peptides) supply the in-context samples, the held-out fold (16,489) is used
  only for testing.
- **Seeds.** `{42, 1665, 8914}` throughout, matching the published baseline's
  seed protocol. Point estimates are means over the three seeds.
- **Backbone.** TabPFN v3 (`tabpfn` 8.2.0), `n_estimators = 16` (8 for ECC, so
  that eight chains stay affordable). No hyperparameter was tuned on ESCAPE at
  any stage.
- **"Fit" vs "inference".** A *fit* performs no weight updates — it loads the
  labelled reference peptides into the model context. *Inference* is the single
  forward pass that reads a test peptide together with that context. Reported
  fit time is context ingestion, not optimisation.
- **No leakage.** Both principal component analyses (the ESM-2 block and the
  AAindex block) are fitted on fold 1 alone and applied unchanged to fold 2 and
  to the held-out fold. TabPFN's internal preprocessing is fitted on the
  in-context rows, the label-powerset class encoding is built from in-context
  labels, and the decision thresholds come from out-of-fold predictions over
  folds 1–2. No information from the held-out fold enters any fitted transform.
- **Thresholds.** Honest per-label thresholds are chosen on 5-fold out-of-fold
  predictions over the in-context set and frozen before the test set is touched.
  Binary calls are obtained by thresholding each label's marginal independently,
  for every transform including LP. Max-F1 uses test-tuned thresholds and is
  reported only as an optimistic upper bound.
- **Calibration is measured, not assumed.** A prior-data fitted network
  approximates the posterior predictive under its *synthetic* prior, which does
  not by itself guarantee calibration on real data. Predicted and observed
  frequencies agree closely for the four well-populated activities; for
  Antiparasitic (77 test positives) predicted positive mass is 0.70 to 0.87 of
  observed depending on the transform. `scripts/calibration_analysis.py`
  reproduces the measurement.
- **Intervals.** 2,000 bootstrap resamples of the test peptides, with all
  transforms scored on identical resamples and seeds averaged *inside* each
  resample. A difference is called significant when its two-sided 95% percentile
  interval excludes zero.
- **Scale.** Average precision, macro averages, per-label differences, bootstrap
  bounds and threshold-dependent scores are on the 0–100 scale. Log-likelihood
  (nats/peptide), MRR (0–1) and calibration error keep their natural scale.

## Hardware

Every number in the paper was produced on two NVIDIA RTX PRO 5000 Blackwell GPUs
(48 GB each) with PyTorch 2.13.0+cu130, scikit-learn 1.7.2, NumPy 2.2.6 and
Python 3.10.20. Smaller cards have not been tested; if inference runs out of
memory, lower `--chunk_size`. Post-hoc analyses that read the prediction cache
run on CPU in minutes. The tree-ensemble baselines are CPU-only and take hours.

## A note on the permuted control

`scripts/pu_next_assay.py` contains a correction made during revision. The
permuted-label control used to rank the *true* arm's candidate set while
conditioning on a donor peptide's activity, which left the donor label in the
candidate list at a conditional posterior of 1.0, where it was ranked first by
construction. The control now removes the labels it conditioned on,
exactly as the true arm does, so both arms have the same candidate-set size and
the same chance level. The published permuted-control values changed as a result.
Pass `--permuted_mode broken` to reproduce the original behaviour; the donor draw
itself is unchanged, so the two modes differ only in the candidate set. The
script's docstring gives the full diagnosis.

## Not included

- **The original feature-extraction pipeline**, as a single runnable program.
  The computed matrices ship in `data/final/`, so nothing here needs it.
  The descriptors themselves are covered: `scripts/pipeline_timing.py`
  recomputes every block from raw sequence — the modlAMP scalars, amino-acid
  composition, the hydrophobic moment, CTD, motifs and densities, and the
  AAindex projection — and `scripts/regen_ctd_fixed.py` regenerates CTD with
  corrected group definitions. Two inputs are not in the repository: the
  pre-fitted 480→128 ESM PCA (`--esm_pca`) and the AAindex1 flat file
  (`--aaindex1`, downloadable, with the SHA-256 of the release used recorded in
  the script). Without them those two stages report themselves blocked rather
  than guessing. [docs/DATA.md](docs/DATA.md) documents every descriptor
  definition, its generator and its provenance.
- **Manuscript figure scripts.** The main figures are plotted from the values in
  the tables that `scripts/` produces. The one exception is the supplementary
  reliability grid, whose per-bin values come from
  `scripts/calibration_analysis.py`; the grid itself is assembled outside this
  repository from those values.
- Exploratory analyses that did not enter the manuscript or the response to
  reviewers.

## Citation

_The article is under review; the reference will be added here on acceptance._
See [`CITATION.cff`](CITATION.cff).

Please also cite the ESCAPE benchmark and TabPFN if you use this code.

## License

MIT — see [LICENSE](LICENSE). `external/escape/` is third-party code and is
**not** covered by it; see [`external/escape/NOTICE.md`](external/escape/NOTICE.md).
