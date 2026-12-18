# AMPPredictionTabPFN

Code for **"In-Context Learning with Tabular Foundation Models and Problem
Transformations for Multilabel Antimicrobial Prediction"**
— [arXiv:2608.30337](https://arxiv.org/abs/2608.30337)

> **Benchmark:** ESCAPE — [Harvard Dataverse](https://doi.org/10.7910/DVN/C69MCD) · [BCV-Uniandes/ESCAPE](https://github.com/BCV-Uniandes/ESCAPE)

Predicts the multi-activity profile of an antimicrobial peptide — antibacterial,
antifungal, antiviral, antiparasitic, and the antimicrobial parent — from
sequence alone, on the ESCAPE benchmark (82,359 peptides, five labels).

330 sequence descriptors are paired with **TabPFN**, which takes the labelled
reference peptides as in-context samples and returns a posterior in a single
forward pass. No gradient training, no hyperparameter search. Five multi-label
transforms are compared on an identical feature matrix and split:

| Transform | Idea | Fits | Inference passes |
|---|---|---|---|
| **BR** — Binary relevance | one classifier per label | *L* | *L* |
| **LP** — Label powerset | the whole profile is one class | 1 | 1 |
| **CC** — Classifier chain | labels predicted in order | *L* | *L* |
| **ECC** — Ensemble classifier chains | 8 chains averaged | 8*L* | 8*L* |
| **PCC** — Probabilistic classifier chain | full joint over 2^*L* profiles | *L* | 2^*L* |

Label powerset reaches 77.79% five-label macro average precision against 72.12%
for the previous best, at the lowest cost of the five. Under the prior method's
own single-fold protocol the margin is +3.69 points [+1.04, +6.46], and +8.26
below 30% sequence identity.

---

## Install

```bash
git clone https://github.com/singla-lab/AMPPredictionTabPFN.git
cd AMPPredictionTabPFN

conda env create -f environment.yml
conda activate amptabpfn
pip install -e .

pytest -q
```

Or with pip only:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

Three analyses need a package the default environment leaves out, each used by
one script. The commented block at the end of `requirements.txt` has the pins:
`xgboost-cpu` and `catboost` (tree baselines), `statsmodels`
(`descriptor_direction.py`), `transformers` and `modlamp` (`pipeline_timing.py`).

## Data

The feature matrices ship with the repository — no download, no extraction.

| File | Peptides |
|---|---:|
| `data/final/final_fold1.parquet` | 32,948 |
| `data/final/final_fold2.parquet` | 32,922 |
| `data/final/final_test.parquet` | 16,489 |

One row per peptide: `Hash`, the 330 descriptors, `Sequence`, five labels. So the
smallest run is:

```bash
python scripts/train.py --strategy lp --seed 42
```

`python scripts/materialize_features.py` writes CSV copies if you need them. Only
the ESCAPE checkpoints and structural maps must be fetched separately — see
[docs/DATA.md](docs/DATA.md).

---

## Running the analyses

Run everything from the repository root. Scripts write to `results/`, which is
not tracked. Scripts that need a GPU pick one automatically; pass `--device
cuda:N` to pin a card. [docs/PAPER_MAP.md](docs/PAPER_MAP.md) maps every
manuscript table and figure to the script that produces it.

**Benchmark** — the five transforms, three seeds:

```bash
python scripts/evaluate.py                    # GPU, hours
python scripts/collate_benchmark.py           # per-seed table
python scripts/paired_ci_analysis.py          # bootstrap CIs
python scripts/pipeline_timing.py --stage all # GPU; needs transformers, modlamp
```

**ESCAPE baseline and the fold-matched protocol:**

```bash
python scripts/escape_inference.py --mode modality_check            # GPU
python scripts/escape_inference.py --mode test_subset               # GPU
python scripts/escape_paired_compare.py
python scripts/fold_matched_protocol.py --strategies BR LP CC PCC   # GPU
python scripts/foldmatched_absolutes.py
python scripts/subset_representativeness.py
```

**Homology stratification** — needs MMseqs2 on `PATH`:

```bash
python scripts/homology_analysis.py --sensitivity 7.5 --min_qcov 0.5
python scripts/homology_bands_rebuild.py
python scripts/cluster_homologue.py
```

**Is sequence enough:**

```bash
python scripts/feature_group_attribution.py   # GPU
python scripts/escape_structure_ablation.py   # GPU
python scripts/descriptor_direction.py        # needs statsmodels
```

**Label dependence:**

```bash
python scripts/oracle_dependence_ceiling.py   # GPU
python scripts/joint_likelihood_dependence.py # GPU
python scripts/cc_context_ablation.py         # GPU
python scripts/cc_hard_followups.py
python scripts/orgate_analysis.py
```

**Next-assay prioritization** — run the first line first, it produces the joint
posteriors the other three read:

```bash
python scripts/assay_prioritization.py --fit_lp --fit_pcc   # GPU
python scripts/pu_next_assay.py
python scripts/paired_prioritization.py
python scripts/concealed_activity.py
```

**Controls on where the accuracy comes from:**

```bash
python scripts/random_init_control.py                      # GPU
python scripts/shuffled_context_control.py --stage fit     # GPU
python scripts/shuffled_context_control.py --stage analyze
```

**Tree-ensemble baselines** — CPU, hours; needs `xgboost-cpu` and `catboost`:

```bash
python scripts/tree_baselines_rf.py
python scripts/tree_baselines_xgboost.py
python scripts/tree_baselines_catboost.py
python scripts/tree_baselines_collate.py
```

**Supplementary:**

```bash
python scripts/scaling_analysis.py --strategy all   # context-size scaling
python scripts/calibration_analysis.py              # Brier, ECE, reliability
python scripts/regen_ctd_fixed.py                   # CTD with corrected groups
```

---

## Repository layout

| Path | Contents |
|---|---|
| `src/models/` | the five transforms over a shared TabPFN backbone |
| `src/data/` | dataset loading and the SHA-256-verified prediction cache |
| `src/utils/` | metrics, bootstrap CIs, out-of-fold CV, OR-gate, ranking, seeding |
| `scripts/` | one script per analysis; see `docs/PAPER_MAP.md` |
| `external/escape/` | vendored ESCAPE model code — see `external/escape/NOTICE.md` |
| `tests/` | unit tests |
| `data/final/` | the 330-descriptor matrices, ready to use |
| `docs/DATA.md` | descriptor schema and provenance; how to get the ESCAPE checkpoints |
| `docs/PAPER_MAP.md` | manuscript table/figure → script → output |

## Hardware

One NVIDIA GPU with 24 GB is enough for every GPU step. The full benchmark takes
a few hours; the tree baselines are CPU-only and take a few hours more.
Everything else runs in minutes from the cached predictions.

## Citation

See `CITATION.cff`, or cite the preprint:

```bibtex
@article{pal2026incontext,
  title   = {In-Context Learning with Tabular Foundation Models and Problem
             Transformations for Multilabel Antimicrobial Prediction},
  author  = {Pal, Anuj and Kumar, Raunak and Solanki, Dhruvi and
             Pareek, Parikshit and Singh, Juhi and Singla, Jitin},
  journal = {arXiv preprint arXiv:2608.30337},
  year    = {2026}
}
```

## License

MIT — see `LICENSE`. The vendored ESCAPE code under `external/escape/` keeps its
own license; see `external/escape/NOTICE.md`.
