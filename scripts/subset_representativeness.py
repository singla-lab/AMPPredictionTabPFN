"""
Is the ESCAPE-covered half of the test fold representative, and is it easier?

The paired comparison against ESCAPE (scripts/escape_paired_compare.py) can only
run on the 5,495 held-out test peptides for which ESCAPE released structural
maps, 33.3% of the fold. This script asks how that covered slice differs from the
10,994 test peptides that are NOT covered, and -- the part that actually settles
the question -- whether our own transforms find the covered slice easier.

Two DISJOINT groups are compared throughout:

    covered    test peptides whose Hash appears in escape_test_subset_preds.npz
    uncovered  the complement inside the test fold

No comparison is ever made against the full 16,489-row fold. The covered subset
is contained in that fold, so any covered-vs-full contrast would be diluted by a
factor of about three and would understate a real difference.

What is computed
  1. Per-activity prevalence per half: two-sided two-proportion z tests (pooled
     SE) with Wald risk-difference intervals.
  2. Peptide length: means, quartiles, Mann-Whitney U with Cliff's delta, a
     two-sample Kolmogorov-Smirnov test, and the coverage rate by length decile
     and by 10-residue bin with a chi-square and Cramer's V each, which asks
     whether maps were preferentially released for peptides of some size.
  3. Maximum sequence identity to the in-context set: the distribution over the
     six identity bands of scripts/homology_analysis.py, with a 2x6 chi-square,
     per-band two-proportion z tests, and a Mann-Whitney U on the median.
  4. An omnibus check: a cross-validated logistic probe predicting group
     membership from every descriptor. AUC at 0.5 means the halves are
     indistinguishable in the representation the models actually see. A LINEAR
     probe cannot rule out a purely non-linear difference; that scope limit is
     reported alongside the number.
  5. Average precision on each half, per seed and then bootstrapped. The
     bootstrap is UNPAIRED: the groups are disjoint, so a resample cannot be
     shared, and each is resampled independently under its own fixed seed.

Manuscript element this backs
  The ESCAPE reproduction section (the claim that the covered peptides are
  indistinguishable from the uncovered ones and are not an easier subset) and the
  Supplementary section "Representativeness of the paired subset": the prevalence
  table, the length and identity-band comparison, the descriptor probe, and the
  covered-vs-uncovered average-precision table.

  NAMING, because two four-label macros are in play. The Supplementary AP table's
  "mAP-4" column excludes Antiparasitic, as its caption states; that is the
  ``mAP-4_noAntiparasitic`` row of ap_covered_vs_uncovered.csv here. The main-text
  mAP-4, which excludes the deterministic Antimicrobial parent, is the ``mAP-4``
  row. Both are written out; do not read one for the other.

Nothing here refits a model. Every probability is read from the cached prediction
store under data/preds_prob/, whose SHA-256 fingerprints are verified on load.
CPU-only, so there is no --device flag: no GPU code path is reached. Thread count
enters no reported quantity except through floating-point reduction order inside
the probe's solver: capping BLAS threads through the usual OMP_NUM_THREADS family
makes the probe AUC bit-reproducible, and without a cap it still agrees to about
1e-6, far below the precision at which it is reported. Everything else here is
exact arithmetic on the cached arrays and does not depend on thread count.

Three alignment checks guard the joins and run before anything is reported:
  1. the npz ground truth must equal the test-fold labels at the hash-matched
     rows, which validates the hash join;
  2. BR per-label AP recomputed on the full fold from the cached .npy rows must
     agree with the published benchmark table, which a positional mis-alignment
     would collapse towards chance;
  3. covered-subset mAP-5 must reproduce the stored subset_ap_table.csv written
     by the independent ESCAPE comparison script.

Reads data/final/final_test.csv (or .parquet), data/preds_prob/, and from
results/analysis_v2/: escape_repro/escape_test_subset_preds.npz,
escape_repro/subset_ap_table.csv, homology/test_max_identity.csv.

Writes to results/analysis_v2/subset_representativeness/ -- creates new files,
overwrites nothing else: representativeness_tests.csv (one row per quantity, test
and effect size), ap_covered_vs_uncovered.csv, coverage_by_length_decile.csv,
coverage_by_identity_band.csv, fig_length_histogram_values.csv,
representativeness_summary.json (every scalar plus the verification block),
figure_alt_text.txt, and three fig_*.png unless --no_figures is given.

Usage:
    python scripts/subset_representativeness.py
    python scripts/subset_representativeness.py --n_bootstraps 5000
    python scripts/subset_representativeness.py --no_figures --skip_probe
"""
import argparse
import datetime
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table
from src.data.preds_cache import SEEDS, load_run
from src.utils import RunLogger
from src.utils.metrics import fast_ap

DATA_DIR = REPO_ROOT / "data" / "final"
ESCAPE_DIR = REPO_ROOT / "results" / "analysis_v2" / "escape_repro"
HOMOLOGY_DIR = REPO_ROOT / "results" / "analysis_v2" / "homology"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "subset_representativeness"

# The three transforms carried into the Supplementary AP table. CC and ECC are
# cached too and can be added with --strategies; they are omitted by default
# because the manuscript reports BR, LP and PCC here.
STRATEGIES = ["BR", "LP", "PCC"]

# Identity bands, identical to BIN_LABELS in scripts/homology_analysis.py, which
# is where test_max_identity.csv comes from.
BAND_ORDER = ["<30%", "30-40%", "40-50%", "50-70%", "70-90%", ">=90%"]

# Published reference values used ONLY to verify row alignment, never reported as
# a new result. These are the BR row of the main benchmark table (per-label AP on
# the full test fold, mean over the three seeds), divided by 100.
REF_BR_FULL_AP = {"Antibacterial": 0.9727, "Antifungal": 0.7498,
                  "Antiviral": 0.7995, "Antiparasitic": 0.3476,
                  "Antimicrobial": 0.9810}

# Figure colours: categorical slots for the two groups, a single-hue blue ordinal
# ramp for the six ordered identity bands.
C_COVERED = "#257de0"
C_UNCOVERED = "#f47230"
BAND_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
INK = "#191919"
INK2 = "#666666"


# ──────────────────────────────────────────────────────────── statistics ──────
def two_proportion_test(x1, n1, x2, n2):
    """
    Two-sided two-proportion z-test (pooled SE) plus the risk difference and a
    Wald (unpooled) 95% interval for it. Returns percentages and percentage
    points, matching the 0-100 convention of the manuscript.
    """
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se_pool == 0:
        z, p = float("nan"), float("nan")
    else:
        z = (p1 - p2) / se_pool
        p = float(2 * stats.norm.sf(abs(z)))
    se_unp = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    rd = p1 - p2
    return {
        "p1_pct": 100 * p1, "p2_pct": 100 * p2,
        "z": float(z), "p": p,
        "rd_pp": 100 * rd,
        "rd_lo_pp": 100 * (rd - 1.959963985 * se_unp),
        "rd_hi_pp": 100 * (rd + 1.959963985 * se_unp),
    }


def cliffs_delta_from_u(u1, n1, n2):
    """Cliff's delta from the Mann-Whitney U of sample 1 (ties count 0.5)."""
    return 2.0 * u1 / (n1 * n2) - 1.0


def cramers_v(chi2, n, r, c):
    return float(np.sqrt(chi2 / (n * min(r - 1, c - 1))))


def percentile_ci(samples, level=0.95):
    s = np.sort(np.asarray(samples, dtype=float))
    lo = np.percentile(s, 100 * (1 - level) / 2.0)
    hi = np.percentile(s, 100 * (1 + level) / 2.0)
    return float(lo), float(hi)


def boot_two_sided_p(diffs):
    """Bootstrap two-sided p for 'difference = 0', floored at 1/n."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    frac_le = float(np.mean(d <= 0.0))
    frac_ge = float(np.mean(d >= 0.0))
    return float(max(min(1.0, 2 * min(frac_le, frac_ge)), 1.0 / n))


def per_seed_ap(Y, probs_by_seed):
    """(n_seeds, n_labels) AP matrix for one strategy on one row subset."""
    return np.array([[fast_ap(Y[:, j], p[:, j]) for j in range(Y.shape[1])]
                     for p in probs_by_seed], dtype=float)


def bootstrap_group(Y, probs, n_boot, seed):
    """
    Seed-averaged bootstrap over the rows of ONE group.

    Returns {strategy: (n_boot, n_labels)} of AP, seed-averaged inside each
    resample, so the interval reflects peptide sampling and not seed noise. The
    row indices are drawn once per resample and shared by every strategy, which
    is why adding a strategy does not change another strategy's interval.
    """
    rng = np.random.default_rng(seed)
    n, L = Y.shape
    out = {s: np.empty((n_boot, L), dtype=float) for s in probs}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = Y[idx]
        for s, plist in probs.items():
            acc = np.zeros(L)
            for p in plist:
                pb = p[idx]
                for j in range(L):
                    acc[j] += fast_ap(yb[:, j], pb[:, j])
            out[s][b] = acc / len(plist)
    return out


def require(path, how):
    """Fail early and say which script produces a missing input."""
    if not pathlib.Path(path).exists():
        raise SystemExit(f"Missing {path}.\n  Produce it with: {how}")
    return path


TEST_COLS = ["quantity", "group_covered", "group_uncovered", "difference",
             "test", "p", "effect_size"]


def row(quantity, cov, unc, diff, test, p, effect):
    """One line of representativeness_tests.csv."""
    return dict(zip(TEST_COLS, [quantity, cov, unc, diff, test, p, effect]))


# ─────────────────────────────────────────────────────────────── figures ──────
def draw_figures(out_dir, hist_df, bin_edges, band_df, band_rows, dec_df,
                 dec_rows, n_cov, n_unc, coverage_overall_pct):
    """
    Three figures, drawn from the same arrays already written as CSV so the
    plotted values are auditable. matplotlib is imported here so the analysis
    still runs under --no_figures on a box without it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    def finish(fig, ax, name, title, hide=("top", "right"), grid=True):
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        if grid:
            ax.grid(axis="y", color="#e5e5e5", lw=0.8)
            ax.set_axisbelow(True)
        for sp in ax.spines:
            ax.spines[sp].set_visible(sp not in hide)
            if sp not in hide:
                ax.spines[sp].set_color("#cccccc")
        ax.tick_params(colors=INK2)
        fig.tight_layout()
        fig.savefig(out_dir / name, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # (a) overlaid length histogram, each group as a share of itself
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    ax.stairs(hist_df.pct_of_uncovered_group.values, bin_edges, fill=True,
              color=C_UNCOVERED, alpha=0.25, zorder=1)
    ax.stairs(hist_df.pct_of_uncovered_group.values, bin_edges,
              color=C_UNCOVERED, lw=2, zorder=3)
    ax.stairs(hist_df.pct_of_covered_group.values, bin_edges, fill=True,
              color=C_COVERED, alpha=0.25, zorder=2)
    ax.stairs(hist_df.pct_of_covered_group.values, bin_edges,
              color=C_COVERED, lw=2, zorder=4)
    ax.set_xlabel("Peptide length (residues)", color=INK)
    ax.set_ylabel("Share of group (%)", color=INK)
    ax.set_xlim(0, 250)
    ax.legend(handles=[Patch(facecolor=C_COVERED, edgecolor=C_COVERED,
                             alpha=0.6, label=f"Covered (n = {n_cov:,})"),
                       Patch(facecolor=C_UNCOVERED, edgecolor=C_UNCOVERED,
                             alpha=0.6, label=f"Not covered (n = {n_unc:,})")],
              frameon=False, loc="upper right", labelcolor=INK)
    finish(fig, ax, "fig_length_histogram.png",
           "Length distribution of ESCAPE-covered vs uncovered test peptides")

    # (b) segmented bar of identity bands
    fig, ax = plt.subplots(figsize=(7.6, 2.9), dpi=200)
    ypos = {0: f"Covered\n(n = {n_cov:,})", 1: f"Not covered\n(n = {n_unc:,})"}
    for row_i, col in enumerate(["pct_of_covered_group", "pct_of_uncovered_group"]):
        left = 0.0
        vals = band_df[col].values
        for k, _b in enumerate(BAND_ORDER):
            w = vals[k]
            ax.barh(row_i, w - 0.25, left=left, height=0.45,
                    color=BAND_RAMP[k], edgecolor="white", linewidth=0)
            if w >= 6.0:
                ax.text(left + w / 2.0, row_i, f"{w:.1f}%", ha="center",
                        va="center", fontsize=8.5,
                        color="white" if k >= 2 else INK)
            left += w
    ax.set_yticks([0, 1])
    ax.set_yticklabels([ypos[0], ypos[1]], color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of group (%)", color=INK)
    ax.legend(handles=[Patch(facecolor=BAND_RAMP[k], label=BAND_ORDER[k])
                       for k in range(len(BAND_ORDER))],
              frameon=False, ncol=6, loc="upper center",
              bbox_to_anchor=(0.5, -0.32), fontsize=8.5, labelcolor=INK,
              title="Max identity to the in-context set", title_fontsize=8.5)
    finish(fig, ax, "fig_identity_bands.png",
           "Train-set sequence-identity bands, covered vs uncovered test peptides",
           hide=("top", "right", "left"), grid=False)

    # (c) coverage rate by length decile, the mechanism question. One series, so
    #     no legend; every bar is directly labelled.
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    xs = np.arange(len(dec_rows))
    ax.bar(xs, dec_df.coverage_rate_pct.values, width=0.72, color=C_COVERED)
    ax.axhline(coverage_overall_pct, color=INK2, lw=1.4, ls="--", zorder=5)
    ax.text(4.5, 42.0,
            f"dashed line: overall coverage {coverage_overall_pct:.1f}%",
            ha="center", va="center", fontsize=9, color=INK2)
    for x, v in zip(xs, dec_df.coverage_rate_pct.values):
        ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8,
                color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['length_min']}-{r['length_max']}" for r in dec_rows],
                       rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 46)
    ax.set_xlabel("Peptide length decile (residues)", color=INK)
    ax.set_ylabel("ESCAPE map coverage (%)", color=INK)
    finish(fig, ax, "fig_coverage_by_length_decile.png",
           "Coverage of the ESCAPE structural-map release by peptide length")


def figure_alt_text(res, hist_df, band_rows, dec_rows, n_cov, n_unc):
    """
    Alt text for the three figures, generated from the plotted numbers (a journal
    requirement). The shape descriptions are of the shipped test fold; re-running
    on a different split would need them re-read off the histogram values.
    """
    k_peak_c = int(np.argmax(hist_df.pct_of_covered_group.values))
    k_peak_u = int(np.argmax(hist_df.pct_of_uncovered_group.values))
    gap = np.abs(hist_df.pct_of_covered_group.values
                 - hist_df.pct_of_uncovered_group.values)
    max_gap_k = int(np.argmax(gap))
    # Index 9 is the 90-100 residue bin of the 10-residue binning below.
    k_mode2 = 9

    res["fig_length_histogram_alt_text"] = (
        f"Overlaid step histogram of peptide length in 10-residue bins for the "
        f"{n_cov:,} ESCAPE-covered (blue) and {n_unc:,} uncovered (orange) "
        f"held-out test peptides, each expressed as a percentage of its own "
        f"group. The two outlines coincide over the whole 5-250 residue range. "
        f"Both peak in the "
        f"{int(hist_df.bin_lo.iloc[k_peak_c])}-{int(hist_df.bin_hi.iloc[k_peak_c])} "
        f"residue bin (covered "
        f"{hist_df.pct_of_covered_group.iloc[k_peak_c]:.1f}%, uncovered "
        f"{hist_df.pct_of_uncovered_group.iloc[k_peak_u]:.1f}%), dip below 4% "
        f"between 40 and 60 residues, rise to a second mode at 90-100 "
        f"residues (covered "
        f"{hist_df.pct_of_covered_group.iloc[k_mode2]:.1f}%, uncovered "
        f"{hist_df.pct_of_uncovered_group.iloc[k_mode2]:.1f}%) and sit at "
        f"roughly 2% or below beyond 180 residues. The largest "
        f"gap between the two curves in any bin is "
        f"{gap[max_gap_k]:.2f} "
        f"percentage points, at "
        f"{int(hist_df.bin_lo.iloc[max_gap_k])}-{int(hist_df.bin_hi.iloc[max_gap_k])} "
        f"residues. Medians are {res['length_median_covered']:.0f} and "
        f"{res['length_median_uncovered']:.0f} residues; two-sample "
        f"Kolmogorov-Smirnov D = {res['length_ks_D']:.4f}, "
        f"p = {res['length_ks_p']:.2f}; Cliff's delta = "
        f"{res['length_cliffs_delta']:+.4f}.")

    res["fig_identity_bands_alt_text"] = (
        f"Two horizontal stacked bars giving the distribution of maximum "
        f"MMseqs2 sequence identity to the in-context set, for the {n_cov:,} "
        f"ESCAPE-covered test peptides (top) and the {n_unc:,} uncovered ones "
        f"(bottom). Each bar is split into six bands, lightest to darkest "
        f"blue: " + "; ".join(
            f"{r['band']} {r['pct_of_covered_group']:.1f}% covered vs "
            f"{r['pct_of_uncovered_group']:.1f}% uncovered"
            for r in band_rows) +
        f". The two bars are near-identical: chi-square (2x6) = "
        f"{res['band_chi2']:.2f}, p = {res['band_chi2_p']:.2f}, Cramer's V = "
        f"{res['band_cramers_v']:.4f}.")

    res["fig_coverage_by_length_decile_alt_text"] = (
        f"Bar chart of the share of each peptide-length decile covered by the "
        f"released ESCAPE structural maps. Deciles (residue ranges) and "
        f"coverage: " + "; ".join(
            f"{r['length_min']}-{r['length_max']} aa {r['coverage_rate_pct']:.1f}%"
            for r in dec_rows) +
        f". A dashed line marks the overall coverage of "
        f"{res['coverage_overall_pct']:.1f}%. Coverage is flat across the "
        f"whole length range (minimum "
        f"{res['coverage_rate_decile_min_pct']:.1f}%, maximum "
        f"{res['coverage_rate_decile_max_pct']:.1f}%), with no fall-off at "
        f"either length extreme.")


# ────────────────────────────────────────────────────────────── main body ─────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES,
                    help="Cached transforms to score on each half")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                    help="Model seeds of the cached runs (not resampler seeds)")
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--boot_seed_covered", type=int, default=20261215,
                    help="Resampler seed for the covered half")
    ap.add_argument("--boot_seed_uncovered", type=int, default=20261216,
                    help="Resampler seed for the uncovered half, distinct "
                         "because the bootstrap is unpaired")
    ap.add_argument("--alignment_tol", type=float, default=1e-3,
                    help="Max |AP deviation| from the published BR row still "
                         "counted as correct positional alignment")
    ap.add_argument("--ref_ap_json", type=pathlib.Path, default=None,
                    help="JSON {label: AP in 0-1} replacing REF_BR_FULL_AP in "
                         "alignment check 2")
    ap.add_argument("--skip_probe", action="store_true",
                    help="Skip the descriptor membership probe")
    ap.add_argument("--probe_folds", type=int, default=5)
    ap.add_argument("--probe_seed", type=int, default=0,
                    help="StratifiedKFold shuffle seed for the probe")
    ap.add_argument("--probe_C", type=float, default=1.0)
    ap.add_argument("--no_figures", action="store_true",
                    help="Write the figure VALUES as CSV but draw no PNG")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = list(LABEL_COLS)
    strategies = list(args.strategies)
    seeds = list(args.seeds)
    verification = {}

    escape_npz = require(
        ESCAPE_DIR / "escape_test_subset_preds.npz",
        "python scripts/escape_inference.py --mode test_subset")
    subset_ap_csv = require(ESCAPE_DIR / "subset_ap_table.csv",
                            "python scripts/escape_paired_compare.py")
    maxid_csv = require(HOMOLOGY_DIR / "test_max_identity.csv",
                        "python scripts/homology_analysis.py")

    # ── test fold ─────────────────────────────────────────────────────────────
    te = read_table(DATA_DIR / "final_test.csv",
                    columns=["Hash", "Sequence", "Length"] + labels)
    n_test = len(te)
    verification["n_test_rows"] = int(n_test)
    verification["test_hashes_unique"] = bool(te.Hash.nunique() == n_test)
    verification["length_equals_sequence_length"] = bool(
        (te.Length.values == te.Sequence.str.len().values).all())

    # ── covered / uncovered split ─────────────────────────────────────────────
    npz = np.load(escape_npz, allow_pickle=True)
    covered_hashes = np.asarray(npz["hashes"]).astype(str)
    npz_labels = list(np.asarray(npz["labels"]).astype(str))
    y_true_npz = np.asarray(npz["y_true"])
    verification["npz_label_order_matches"] = bool(npz_labels == labels)
    verification["n_covered_hashes"] = int(len(covered_hashes))
    verification["covered_hashes_unique"] = bool(
        len(set(covered_hashes)) == len(covered_hashes))

    hash_to_row = {h: i for i, h in enumerate(te.Hash.values)}
    verification["all_covered_hashes_in_test"] = bool(
        all(h in hash_to_row for h in covered_hashes))
    cov_rows = np.array([hash_to_row[h] for h in covered_hashes], dtype=int)

    is_covered = np.zeros(n_test, dtype=bool)
    is_covered[cov_rows] = True
    n_cov = int(is_covered.sum())
    n_unc = int((~is_covered).sum())
    verification["n_covered"] = n_cov
    verification["n_uncovered"] = n_unc
    verification["counts_add_up"] = bool(n_cov + n_unc == n_test)
    print(f"Test fold {n_test:,}:  covered {n_cov:,}  uncovered {n_unc:,}  "
          f"({100.0 * n_cov / n_test:.2f}% covered)\n", flush=True)

    # ALIGNMENT CHECK 1 - the npz ground truth must equal the test-fold labels at
    # the hash-matched rows. This validates the hash join.
    Y = te[labels].values.astype(np.int32)
    verification["npz_y_true_matches_csv_labels"] = bool(
        np.array_equal(Y[cov_rows], y_true_npz.astype(np.int32)))

    # ── cached predictions ────────────────────────────────────────────────────
    probs = {}
    for s in strategies:
        runs = [load_run(s, sd, verify=True) for sd in seeds]
        for r in runs:
            assert r["test_probs"].shape == (n_test, len(labels)), s
            assert list(r["label_cols"]) == labels, s
        probs[s] = [r["test_probs"] for r in runs]
    verification["pred_cache_sha256_verified"] = True

    # ALIGNMENT CHECK 2 - positional alignment of the cached .npy rows to the
    # test fold. Recompute BR per-label AP on the full fold and compare with the
    # published benchmark row; a mis-alignment would collapse these to chance.
    ref_ap = dict(REF_BR_FULL_AP)
    if args.ref_ap_json is not None:
        ref_ap = {k: float(v) for k, v in
                  json.loads(pathlib.Path(args.ref_ap_json).read_text()).items()}
    if "BR" in probs:
        br_full = per_seed_ap(Y, probs["BR"]).mean(axis=0)
        align_err = {lbl: float(br_full[j] - ref_ap[lbl])
                     for j, lbl in enumerate(labels) if lbl in ref_ap}
        verification["br_full_ap_recomputed"] = {
            lbl: float(br_full[j]) for j, lbl in enumerate(labels)}
        verification["br_full_ap_max_abs_dev_from_published"] = float(
            max(abs(v) for v in align_err.values()))
        verification["positional_alignment_ok"] = bool(
            verification["br_full_ap_max_abs_dev_from_published"]
            < args.alignment_tol)
    else:
        verification["positional_alignment_ok"] = "not checked: BR not requested"

    # ALIGNMENT CHECK 3 - covered-subset mAP-5 must reproduce the stored
    # subset_ap_table.csv, which was produced by the independent ESCAPE
    # comparison script. That script averages the three seeds' PROBABILITY
    # matrices and then scores once, so the check is run the same way. The
    # numbers this script reports instead take AP per seed and then the mean and
    # sd over seeds, which is a slightly different and marginally lower quantity.
    sub_ref = pd.read_csv(subset_ap_csv).set_index("model")
    cov_map5_check = {}
    for s in strategies:
        if s not in sub_ref.index:
            continue
        p_seedmean = np.mean(np.stack([p[is_covered] for p in probs[s]]), axis=0)
        m = float(np.mean([fast_ap(Y[is_covered][:, j], p_seedmean[:, j])
                           for j in range(len(labels))]))
        m_perseed = float(per_seed_ap(Y[is_covered],
                                      [p[is_covered] for p in probs[s]]
                                      ).mean(axis=0).mean())
        cov_map5_check[s] = {
            "recomputed_seed_ensembled": m,
            "stored": float(sub_ref.loc[s, "mAP-5"]),
            "abs_dev": abs(m - float(sub_ref.loc[s, "mAP-5"])),
            "recomputed_mean_over_per_seed_AP": m_perseed,
        }
    verification["covered_map5_vs_stored_subset_table"] = cov_map5_check
    verification["subset_table_alignment_ok"] = bool(
        cov_map5_check
        and max(v["abs_dev"] for v in cov_map5_check.values()) < 1e-6)

    # ── identity bands ────────────────────────────────────────────────────────
    mid = pd.read_csv(maxid_csv)
    mid["Hash"] = mid["Hash"].astype(str)
    verification["maxid_rows"] = int(len(mid))
    verification["maxid_hash_order_matches_test_fold"] = bool(
        len(mid) == n_test and (mid.Hash.values == te.Hash.values).all())
    if not verification["maxid_hash_order_matches_test_fold"]:
        raise SystemExit(
            f"{maxid_csv} is not row-aligned with the test fold. Re-run "
            "scripts/homology_analysis.py against this data/final/.")
    band = pd.Categorical(mid["stratum"].values, categories=BAND_ORDER,
                          ordered=True)
    verification["all_rows_banded"] = bool(pd.isna(band).sum() == 0)

    length = te.Length.values.astype(float)
    len_cov, len_unc = length[is_covered], length[~is_covered]

    rows = []   # representativeness_tests.csv
    res = {}    # flat summary JSON

    res["n_test"] = n_test
    res["n_covered"] = n_cov
    res["n_uncovered"] = n_unc
    res["coverage_overall_pct"] = 100.0 * n_cov / n_test

    # ── 1. per-activity prevalence ────────────────────────────────────────────
    for j, lbl in enumerate(labels):
        x1 = int(Y[is_covered, j].sum())
        x2 = int(Y[~is_covered, j].sum())
        t = two_proportion_test(x1, n_cov, x2, n_unc)
        rows.append(row(
            f"prevalence_{lbl}_pct", round(t["p1_pct"], 4),
            round(t["p2_pct"], 4), round(t["rd_pp"], 4),
            "two-proportion z (two-sided, pooled SE)", t["p"],
            f"risk difference {t['rd_pp']:+.2f} pp "
            f"[{t['rd_lo_pp']:+.2f}, {t['rd_hi_pp']:+.2f}]"))
        res[f"prev_{lbl}_covered_pct"] = t["p1_pct"]
        res[f"prev_{lbl}_uncovered_pct"] = t["p2_pct"]
        res[f"prev_{lbl}_rd_pp"] = t["rd_pp"]
        res[f"prev_{lbl}_rd_ci_lo_pp"] = t["rd_lo_pp"]
        res[f"prev_{lbl}_rd_ci_hi_pp"] = t["rd_hi_pp"]
        res[f"prev_{lbl}_p"] = t["p"]
        res[f"npos_{lbl}_covered"] = x1
        res[f"npos_{lbl}_uncovered"] = x2

    # ── 2. length ─────────────────────────────────────────────────────────────
    mw = stats.mannwhitneyu(len_cov, len_unc, alternative="two-sided",
                            method="asymptotic")
    delta = cliffs_delta_from_u(float(mw.statistic), len(len_cov), len(len_unc))
    ks = stats.ks_2samp(len_cov, len_unc, alternative="two-sided", method="asymp")

    q_cov = np.percentile(len_cov, [25, 50, 75])
    q_unc = np.percentile(len_unc, [25, 50, 75])

    rows.append(row("length_mean_residues", round(float(len_cov.mean()), 4),
                    round(float(len_unc.mean()), 4),
                    round(float(len_cov.mean() - len_unc.mean()), 4),
                    "(descriptive)", "",
                    f"mean difference "
                    f"{len_cov.mean() - len_unc.mean():+.2f} residues"))
    rows.append(row("length_median_residues", round(float(q_cov[1]), 4),
                    round(float(q_unc[1]), 4),
                    round(float(q_cov[1] - q_unc[1]), 4),
                    "Mann-Whitney U (two-sided, asymptotic, tie-corrected)",
                    float(mw.pvalue),
                    f"Cliff's delta {delta:+.4f}; median difference "
                    f"{q_cov[1] - q_unc[1]:+.1f} residues"))
    rows.append(row("length_distribution", f"n={n_cov}", f"n={n_unc}", "",
                    "Kolmogorov-Smirnov two-sample (two-sided, asymptotic)",
                    float(ks.pvalue), f"KS D = {float(ks.statistic):.4f}"))
    for nm, a, b in [("length_q1_residues", q_cov[0], q_unc[0]),
                     ("length_q3_residues", q_cov[2], q_unc[2]),
                     ("length_iqr_residues", q_cov[2] - q_cov[0],
                      q_unc[2] - q_unc[0])]:
        rows.append(row(nm, round(float(a), 4), round(float(b), 4),
                        round(float(a - b), 4), "(descriptive)", "",
                        f"difference {a - b:+.2f} residues"))

    res.update({
        "length_mean_covered": float(len_cov.mean()),
        "length_mean_uncovered": float(len_unc.mean()),
        "length_sd_covered": float(len_cov.std(ddof=1)),
        "length_sd_uncovered": float(len_unc.std(ddof=1)),
        "length_median_covered": float(q_cov[1]),
        "length_median_uncovered": float(q_unc[1]),
        "length_q1_covered": float(q_cov[0]), "length_q3_covered": float(q_cov[2]),
        "length_q1_uncovered": float(q_unc[0]), "length_q3_uncovered": float(q_unc[2]),
        "length_iqr_covered": float(q_cov[2] - q_cov[0]),
        "length_iqr_uncovered": float(q_unc[2] - q_unc[0]),
        "length_median_difference": float(q_cov[1] - q_unc[1]),
        "length_mannwhitney_U": float(mw.statistic),
        "length_mannwhitney_p": float(mw.pvalue),
        "length_cliffs_delta": float(delta),
        "length_ks_D": float(ks.statistic),
        "length_ks_p": float(ks.pvalue),
    })

    # ── 3. length deciles and coverage rate per decile ────────────────────────
    edges = np.quantile(length, np.arange(0, 1.0001, 0.1))
    inner = edges[1:-1]
    dec = np.searchsorted(inner, length, side="right")   # 0..9
    dec_rows = []
    for d in range(10):
        m = dec == d
        n_d = int(m.sum())
        c_d = int((m & is_covered).sum())
        u_d = n_d - c_d
        dec_rows.append({
            "decile": d + 1,
            "length_min": int(length[m].min()), "length_max": int(length[m].max()),
            "n_total": n_d, "n_covered": c_d, "n_uncovered": u_d,
            "pct_of_covered_group": 100.0 * c_d / n_cov,
            "pct_of_uncovered_group": 100.0 * u_d / n_unc,
            "coverage_rate_pct": 100.0 * c_d / n_d if n_d else float("nan"),
        })
        res[f"coverage_rate_decile{d + 1}_pct"] = dec_rows[-1]["coverage_rate_pct"]
        res[f"decile{d + 1}_length_range"] = (f"{int(length[m].min())}-"
                                              f"{int(length[m].max())}")
    dec_df = pd.DataFrame(dec_rows)
    dec_df.to_csv(OUT_DIR / "coverage_by_length_decile.csv", index=False)
    res["coverage_rate_decile_min_pct"] = float(dec_df.coverage_rate_pct.min())
    res["coverage_rate_decile_max_pct"] = float(dec_df.coverage_rate_pct.max())

    dec_tab = np.vstack([dec_df.n_covered.values, dec_df.n_uncovered.values])
    chi2_d, p_d, dof_d, _ = stats.chi2_contingency(dec_tab)
    v_d = cramers_v(chi2_d, n_test, 2, 10)
    rows.append(row("length_decile_distribution", "10 bins", "10 bins", "",
                    f"chi-square (2x10, dof={dof_d})", float(p_d),
                    f"Cramer's V = {v_d:.4f}"))
    res.update({"decile_chi2": float(chi2_d), "decile_chi2_dof": int(dof_d),
                "decile_chi2_p": float(p_d), "decile_cramers_v": float(v_d)})
    for d in range(10):
        r = dec_rows[d]
        rows.append(row(
            f"length_decile{d + 1}_share_pct "
            f"({r['length_min']}-{r['length_max']} aa)",
            round(r["pct_of_covered_group"], 4),
            round(r["pct_of_uncovered_group"], 4),
            round(r["pct_of_covered_group"] - r["pct_of_uncovered_group"], 4),
            "(component of the 2x10 chi-square)", "",
            f"coverage rate in bin {r['coverage_rate_pct']:.2f}%"))

    # ── 4. identity bands ─────────────────────────────────────────────────────
    band_rows = []
    for b in BAND_ORDER:
        m = (np.asarray(band) == b)
        n_b = int(m.sum())
        c_b = int((m & is_covered).sum())
        u_b = n_b - c_b
        band_rows.append({
            "band": b, "n_total": n_b, "n_covered": c_b, "n_uncovered": u_b,
            "pct_of_covered_group": 100.0 * c_b / n_cov,
            "pct_of_uncovered_group": 100.0 * u_b / n_unc,
            "coverage_rate_pct": 100.0 * c_b / n_b if n_b else float("nan"),
        })
        res[f"band_{b}_covered_pct"] = band_rows[-1]["pct_of_covered_group"]
        res[f"band_{b}_uncovered_pct"] = band_rows[-1]["pct_of_uncovered_group"]
        res[f"coverage_rate_band_{b}_pct"] = band_rows[-1]["coverage_rate_pct"]
    band_df = pd.DataFrame(band_rows)
    band_df.to_csv(OUT_DIR / "coverage_by_identity_band.csv", index=False)
    res["coverage_rate_band_min_pct"] = float(band_df.coverage_rate_pct.min())
    res["coverage_rate_band_max_pct"] = float(band_df.coverage_rate_pct.max())

    band_tab = np.vstack([band_df.n_covered.values, band_df.n_uncovered.values])
    chi2_b, p_b, dof_b, _ = stats.chi2_contingency(band_tab)
    v_b = cramers_v(chi2_b, n_test, 2, len(BAND_ORDER))
    rows.append(row("identity_band_distribution", "6 bands", "6 bands", "",
                    f"chi-square (2x6, dof={dof_b})", float(p_b),
                    f"Cramer's V = {v_b:.4f}"))
    res.update({"band_chi2": float(chi2_b), "band_chi2_dof": int(dof_b),
                "band_chi2_p": float(p_b), "band_cramers_v": float(v_b)})
    for r in band_rows:
        t = two_proportion_test(r["n_covered"], n_cov, r["n_uncovered"], n_unc)
        rows.append(row(
            f"identity_band_{r['band']}_share_pct",
            round(r["pct_of_covered_group"], 4),
            round(r["pct_of_uncovered_group"], 4), round(t["rd_pp"], 4),
            "two-proportion z (two-sided, pooled SE)", t["p"],
            f"risk difference {t['rd_pp']:+.2f} pp; coverage rate in band "
            f"{r['coverage_rate_pct']:.2f}%"))

    # median max-identity, a one-number summary of the band contrast
    mi_cov = mid.max_identity.values[is_covered]
    mi_unc = mid.max_identity.values[~is_covered]
    mw_id = stats.mannwhitneyu(mi_cov, mi_unc, alternative="two-sided",
                               method="asymptotic")
    d_id = cliffs_delta_from_u(float(mw_id.statistic), len(mi_cov), len(mi_unc))
    rows.append(row("max_identity_median", round(float(np.median(mi_cov)), 4),
                    round(float(np.median(mi_unc)), 4),
                    round(float(np.median(mi_cov) - np.median(mi_unc)), 4),
                    "Mann-Whitney U (two-sided, asymptotic)",
                    float(mw_id.pvalue), f"Cliff's delta {d_id:+.4f}"))
    res.update({"max_identity_median_covered": float(np.median(mi_cov)),
                "max_identity_median_uncovered": float(np.median(mi_unc)),
                "max_identity_mannwhitney_p": float(mw_id.pvalue),
                "max_identity_cliffs_delta": float(d_id)})

    # ── 5. the test that settles it: our own AP on each half ──────────────────
    Yc, Yu = Y[is_covered], Y[~is_covered]
    pc = {s: [p[is_covered] for p in probs[s]] for s in strategies}
    pu = {s: [p[~is_covered] for p in probs[s]] for s in strategies}

    point = {s: {"cov": per_seed_ap(Yc, pc[s]), "unc": per_seed_ap(Yu, pu[s])}
             for s in strategies}

    print(f"Unpaired bootstrap, covered half ({n_cov:,} rows, "
          f"{args.n_bootstraps} resamples) ...", flush=True)
    boot_c = bootstrap_group(Yc, pc, args.n_bootstraps, args.boot_seed_covered)
    print(f"Unpaired bootstrap, uncovered half ({n_unc:,} rows, "
          f"{args.n_bootstraps} resamples) ...", flush=True)
    boot_u = bootstrap_group(Yu, pu, args.n_bootstraps, args.boot_seed_uncovered)
    print("  done.\n", flush=True)

    # Metric name -> the label columns it averages. mAP-4 is the main-text
    # definition (the four real activities, Antimicrobial excluded). The last
    # entry is the robustness diagnostic the Supplementary AP table reports as
    # its "mAP-4": Antiparasitic has only 27 positives in the covered half, so it
    # dominates the variance of any macro average that includes it.
    idx = {lbl: j for j, lbl in enumerate(labels)}
    metric_specs = ([(lbl, [j]) for j, lbl in enumerate(labels)]
                    + [("mAP-5", [idx[c] for c in labels]),
                       ("mAP-4", [idx[c] for c in labels
                                  if c != "Antimicrobial"]),
                       ("mAP-4_noAntiparasitic", [idx[c] for c in labels
                                                  if c != "Antiparasitic"])])

    ap_rows = []
    for s in strategies:
        for lbl, cols in metric_specs:
            single = len(cols) == 1
            v_c = point[s]["cov"][:, cols].mean(axis=1)   # per-seed value
            v_u = point[s]["unc"][:, cols].mean(axis=1)
            b_c = boot_c[s][:, cols].mean(axis=1)
            b_u = boot_u[s][:, cols].mean(axis=1)
            if single:
                j = cols[0]
                npos_c, npos_u = int(Yc[:, j].sum()), int(Yu[:, j].sum())
            else:
                npos_c, npos_u = -1, -1

            # Chance-level AP equals the positive prevalence, so a prevalence gap
            # moves AP mechanically; carry it alongside every AP.
            chance_c = 100 * float(Yc[:, cols].mean(axis=0).mean())
            chance_u = 100 * float(Yu[:, cols].mean(axis=0).mean())

            m_c, sd_c = 100 * v_c.mean(), 100 * v_c.std(ddof=1)
            m_u, sd_u = 100 * v_u.mean(), 100 * v_u.std(ddof=1)
            lo_c, hi_c = [100 * x for x in percentile_ci(b_c)]
            lo_u, hi_u = [100 * x for x in percentile_ci(b_u)]
            dif = b_c - b_u                     # unpaired: the rows are disjoint
            lo_d, hi_d = [100 * x for x in percentile_ci(dif)]
            p_dif = boot_two_sided_p(dif)

            ap_row = {
                "strategy": s, "metric": lbl,
                "n_pos_covered": npos_c, "n_pos_uncovered": npos_u,
                "covered_mean": m_c, "covered_sd": sd_c,
                "covered_ci_lo": lo_c, "covered_ci_hi": hi_c,
                "uncovered_mean": m_u, "uncovered_sd": sd_u,
                "uncovered_ci_lo": lo_u, "uncovered_ci_hi": hi_u,
                "difference_cov_minus_unc": m_c - m_u,
                "diff_ci_lo": lo_d, "diff_ci_hi": hi_d,
                "diff_bootstrap_p": p_dif,
                "chance_AP_covered": chance_c, "chance_AP_uncovered": chance_u,
                "chance_AP_difference": chance_c - chance_u,
            }
            # Per-seed columns: all covered seeds first, then all uncovered,
            # which is the column order of the archived table.
            for k, sd_seed in enumerate(seeds):
                ap_row[f"seed{sd_seed}_covered"] = 100 * v_c[k]
            for k, sd_seed in enumerate(seeds):
                ap_row[f"seed{sd_seed}_uncovered"] = 100 * v_u[k]
            ap_rows.append(ap_row)

            key = f"ap_{s}_{lbl.replace('-', '')}"
            res[f"{key}_covered_mean"] = m_c
            res[f"{key}_covered_sd"] = sd_c
            res[f"{key}_covered_ci_lo"] = lo_c
            res[f"{key}_covered_ci_hi"] = hi_c
            res[f"{key}_uncovered_mean"] = m_u
            res[f"{key}_uncovered_sd"] = sd_u
            res[f"{key}_uncovered_ci_lo"] = lo_u
            res[f"{key}_uncovered_ci_hi"] = hi_u
            res[f"{key}_diff"] = m_c - m_u
            res[f"{key}_diff_ci_lo"] = lo_d
            res[f"{key}_diff_ci_hi"] = hi_d
            res[f"{key}_diff_boot_p"] = p_dif

            rows.append({
                "quantity": f"AP_{s}_{lbl}",
                "group_covered": f"{m_c:.4f} +/- {sd_c:.4f} "
                                 f"[{lo_c:.4f}, {hi_c:.4f}]",
                "group_uncovered": f"{m_u:.4f} +/- {sd_u:.4f} "
                                   f"[{lo_u:.4f}, {hi_u:.4f}]",
                "difference": round(m_c - m_u, 4),
                "test": f"UNPAIRED bootstrap, {args.n_bootstraps} resamples "
                        f"drawn independently in each disjoint group",
                "p": p_dif,
                "effect_size": f"difference {m_c - m_u:+.2f} AP points "
                               f"[{lo_d:+.2f}, {hi_d:+.2f}]",
            })

    ap_df = pd.DataFrame(ap_rows)
    ap_df.to_csv(OUT_DIR / "ap_covered_vs_uncovered.csv", index=False)

    # verdict on "is the covered half easier"
    map_diffs = {s: res[f"ap_{s}_mAP5_diff"] for s in strategies}
    map_ci = {s: (res[f"ap_{s}_mAP5_diff_ci_lo"], res[f"ap_{s}_mAP5_diff_ci_hi"])
              for s in strategies}
    res["map5_diff_min"] = float(min(map_diffs.values()))
    res["map5_diff_max"] = float(max(map_diffs.values()))
    res["map5_diff_all_ci_cross_zero"] = bool(
        all(lo <= 0 <= hi for lo, hi in map_ci.values()))
    res["map5_diff_sign_consistent_positive"] = bool(
        all(v > 0 for v in map_diffs.values()))
    res["map5_diff_sign_consistent_negative"] = bool(
        all(v < 0 for v in map_diffs.values()))
    m4x = {s: res[f"ap_{s}_mAP4_noAntiparasitic_diff"] for s in strategies}
    res["map4_noAntiparasitic_diff_min"] = float(min(m4x.values()))
    res["map4_noAntiparasitic_diff_max"] = float(max(m4x.values()))
    res["largest_abs_map5_diff_points"] = float(
        max(abs(v) for v in map_diffs.values()))

    # ── 5b. omnibus check over the full 330-descriptor block ──────────────────
    # The tests above cover labels, length and identity only. A cross-validated
    # linear probe trained to predict group membership from every descriptor is
    # an omnibus test: AUC at 0.5 means the covered slice is indistinguishable
    # from the uncovered one in the representation the models actually see. A
    # linear probe cannot rule out a purely non-linear difference.
    if not args.skip_probe:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        feat_df = read_table(DATA_DIR / "final_test.csv")
        drop = set(labels) | {"Hash", "Sequence"}
        feat_cols = [c for c in feat_df.columns
                     if c not in drop
                     and pd.api.types.is_numeric_dtype(feat_df[c])]
        Xf = feat_df[feat_cols].values.astype(np.float64)
        res["probe_n_features"] = len(feat_cols)
        yf = is_covered.astype(int)
        skf = StratifiedKFold(n_splits=args.probe_folds, shuffle=True,
                              random_state=args.probe_seed)
        aucs = []
        for tr_i, va_i in skf.split(Xf, yf):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=500, C=args.probe_C, solver="lbfgs"))
            clf.fit(Xf[tr_i], yf[tr_i])
            aucs.append(roc_auc_score(yf[va_i],
                                      clf.predict_proba(Xf[va_i])[:, 1]))
        aucs = np.array(aucs)
        res["probe_auc_mean"] = float(aucs.mean())
        res["probe_auc_sd"] = float(aucs.std(ddof=1))
        res["probe_auc_folds"] = [float(a) for a in aucs]
        rows.append({
            "quantity": f"membership_probe_AUC_{len(feat_cols)}_descriptors",
            "group_covered": "positive class",
            "group_uncovered": "negative class",
            "difference": round(float(aucs.mean()) - 0.5, 4),
            "test": f"{args.probe_folds}-fold CV logistic probe (standardised, "
                    f"C={args.probe_C:g}, seed {args.probe_seed}); "
                    f"AUC 0.5 = indistinguishable",
            "p": "",
            "effect_size": f"AUC {aucs.mean():.4f} +/- {aucs.std(ddof=1):.4f} "
                           f"(AUC - 0.5 = {aucs.mean() - 0.5:+.4f})",
        })
        print(f"Membership probe over {len(feat_cols)} descriptors: AUC "
              f"{aucs.mean():.4f} +/- {aucs.std(ddof=1):.4f}\n", flush=True)

    # ── 6. figure values, the finer length check, and the figures ─────────────
    bin_edges = np.arange(0, 260, 10)
    h_c, _ = np.histogram(len_cov, bins=bin_edges)
    h_u, _ = np.histogram(len_unc, bins=bin_edges)
    hist_df = pd.DataFrame({
        "bin_lo": bin_edges[:-1], "bin_hi": bin_edges[1:],
        "count_covered": h_c, "count_uncovered": h_u,
        "pct_of_covered_group": 100.0 * h_c / n_cov,
        "pct_of_uncovered_group": 100.0 * h_u / n_unc,
        "coverage_rate_pct": np.where((h_c + h_u) > 0,
                                      100.0 * h_c / np.maximum(h_c + h_u, 1),
                                      np.nan),
    })
    hist_df.to_csv(OUT_DIR / "fig_length_histogram_values.csv", index=False)

    # Finer-grained length-dependence check than the deciles: 10-residue bins.
    fine = hist_df[(hist_df.count_covered + hist_df.count_uncovered) > 0]
    chi2_f, p_f, dof_f, _ = stats.chi2_contingency(
        np.vstack([fine.count_covered.values, fine.count_uncovered.values]))
    res["length_10aa_bin_chi2"] = float(chi2_f)
    res["length_10aa_bin_chi2_dof"] = int(dof_f)
    res["length_10aa_bin_chi2_p"] = float(p_f)
    res["length_10aa_bin_cramers_v"] = cramers_v(chi2_f, n_test, 2, len(fine))
    res["coverage_rate_10aa_bin_min_pct"] = float(fine.coverage_rate_pct.min())
    res["coverage_rate_10aa_bin_max_pct"] = float(fine.coverage_rate_pct.max())
    rows.append({"quantity": "length_10aa_bin_distribution",
                 "group_covered": f"{len(fine)} bins",
                 "group_uncovered": f"{len(fine)} bins",
                 "difference": "",
                 "test": f"chi-square (2x{len(fine)}, dof={dof_f})",
                 "p": float(p_f),
                 "effect_size": (f"Cramer's V = "
                                 f"{res['length_10aa_bin_cramers_v']:.4f}; "
                                 f"per-bin coverage rate "
                                 f"{fine.coverage_rate_pct.min():.1f}-"
                                 f"{fine.coverage_rate_pct.max():.1f}%")})

    figure_alt_text(res, hist_df, band_rows, dec_rows, n_cov, n_unc)
    with open(OUT_DIR / "figure_alt_text.txt", "w") as f:
        for k in ("fig_length_histogram_alt_text",
                  "fig_identity_bands_alt_text",
                  "fig_coverage_by_length_decile_alt_text"):
            f.write(k.replace("_alt_text", ".png") + "\n")
            f.write(res[k] + "\n\n")

    if args.no_figures:
        print("--no_figures: figure values written as CSV, no PNG drawn.\n",
              flush=True)
    else:
        draw_figures(OUT_DIR, hist_df, bin_edges, band_df, band_rows, dec_df,
                     dec_rows, n_cov, n_unc, res["coverage_overall_pct"])

    # ── 7. write outputs and report ───────────────────────────────────────────
    tests_df = pd.DataFrame(rows, columns=TEST_COLS)
    tests_df.to_csv(OUT_DIR / "representativeness_tests.csv", index=False)

    (OUT_DIR / "representativeness_summary.json").write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/subset_representativeness.py",
        "preds_cache": "data/preds_prob/ (see MANIFEST.json)",
        "strategies": strategies,
        "seeds": seeds,
        "n_bootstraps": args.n_bootstraps,
        "bootstrap_seed_covered": args.boot_seed_covered,
        "bootstrap_seed_uncovered": args.boot_seed_uncovered,
        "protocol": (
            "Two disjoint groups of held-out test peptides: covered = those "
            "whose Hash appears in the released ESCAPE structural-map "
            "predictions, uncovered = the complement. No comparison is made "
            "against the full test fold, which contains the covered subset. "
            "Prevalence and per-band shares use two-sided two-proportion z "
            "tests with pooled SE and Wald risk-difference intervals; length "
            "uses Mann-Whitney U with Cliff's delta and a two-sample "
            "Kolmogorov-Smirnov test; decile, 10-residue-bin and identity-band "
            "distributions use chi-square with Cramer's V. Average precision is "
            "computed per seed and then averaged, with an UNPAIRED percentile "
            "bootstrap: the groups are disjoint so resamples cannot be shared, "
            "and each group is resampled independently under its own fixed "
            "seed. Nothing is refitted; all probabilities come from the "
            "SHA-256-verified prediction cache. The Supplementary AP table's "
            "'mAP-4' column is the mAP-4_noAntiparasitic metric here; the "
            "main-text mAP-4, which drops Antimicrobial, is the mAP-4 row."),
        "probe_protocol": (
            f"{args.probe_folds}-fold stratified CV logistic probe "
            f"(StandardScaler + LogisticRegression, C={args.probe_C}, lbfgs, "
            f"max_iter=500, shuffle seed {args.probe_seed}) over every numeric "
            f"non-label descriptor. A linear probe cannot rule out a purely "
            f"non-linear difference."
            if not args.skip_probe else "skipped (--skip_probe)"),
        "verification": verification,
        "results": res,
    }, indent=2, default=float))

    pd.set_option("display.width", 220)
    print("=" * 96)
    print(f"  REPRESENTATIVENESS OF THE ESCAPE-COVERED SUBSET "
          f"(covered {n_cov:,} vs uncovered {n_unc:,}, disjoint)")
    print("=" * 96)
    print(tests_df[tests_df.quantity.str.startswith("prevalence_")][
        ["quantity", "group_covered", "group_uncovered", "difference", "p"]
    ].to_string(index=False))
    print(f"\nLength   mean {res['length_mean_covered']:.1f} vs "
          f"{res['length_mean_uncovered']:.1f},  median "
          f"{res['length_median_covered']:.0f} vs "
          f"{res['length_median_uncovered']:.0f},  KS D = "
          f"{res['length_ks_D']:.4f}, p = {res['length_ks_p']:.3f}")
    print(f"Coverage by length decile {res['coverage_rate_decile_min_pct']:.1f}%"
          f" to {res['coverage_rate_decile_max_pct']:.1f}% "
          f"(overall {res['coverage_overall_pct']:.1f}%)")
    print(f"Identity bands  chi-square = {res['band_chi2']:.2f}, dof = "
          f"{res['band_chi2_dof']}, p = {res['band_chi2_p']:.3f}, Cramer's V = "
          f"{res['band_cramers_v']:.4f}")

    print("\n--- AP per half, covered minus uncovered (unpaired bootstrap) ---")
    show = ap_df[ap_df.metric.str.startswith("mAP")][
        ["strategy", "metric", "covered_mean", "uncovered_mean",
         "difference_cov_minus_unc", "diff_ci_lo", "diff_ci_hi",
         "diff_bootstrap_p"]].copy()
    for c in ["covered_mean", "uncovered_mean"]:
        show[c] = show[c].map(lambda v: f"{v:.2f}")
    for c in ["difference_cov_minus_unc", "diff_ci_lo", "diff_ci_hi"]:
        show[c] = show[c].map(lambda v: f"{v:+.2f}")
    show["diff_bootstrap_p"] = show["diff_bootstrap_p"].map(lambda v: f"{v:.3f}")
    print(show.to_string(index=False))
    print(f"\n  every mAP-5 interval covers zero: "
          f"{res['map5_diff_all_ci_cross_zero']};  largest |mAP-5 difference| "
          f"{res['largest_abs_map5_diff_points']:.2f} AP points")

    # `v is False` alone is not enough. A check that was SKIPPED stores a
    # string ("not checked ..."), which is not False, so a run that silently
    # verified nothing used to print exactly like a clean one. Report both,
    # separately, so a skipped check can never pass for a passed check.
    bad = [k for k, v in verification.items() if v is False]
    skipped = [k for k, v in verification.items()
               if isinstance(v, str) and v.startswith("not checked")]
    if bad:
        print(f"\n  !! VERIFICATION FAILED for: {', '.join(bad)}")
    if skipped:
        print(f"\n  !! VERIFICATION NOT RUN for: {', '.join(skipped)} "
              f"-- these checks were skipped, not passed")
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(script_name="subset_representativeness.py",
                   log_dir=REPO_ROOT / "logs", sample_interval_s=30.0,
                   extra_meta={"argv": sys.argv}):
        main()
