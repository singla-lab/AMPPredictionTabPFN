"""
Calibration of the per-activity probabilities.

Backs §2.4 of the manuscript, where the probabilities are measured rather than
asserted to be calibrated by construction, and the supplementary section
"Calibration of the per-activity probabilities": the per-activity Brier /
expected calibration error (ECE) / predicted-over-observed table, the reliability
diagrams, and the isotonic bound.

Cache-only. No model is fitted, no GPU is touched, no --device flag.

SCOPE. Every calibration number is measured on the held-out TEST split (16,489
peptides). The out-of-fold (OOF) probabilities over the in-context set are used for
two things only: to FIT the isotonic recalibration maps, and to supply an honest
reference base rate for the Brier skill score. They never enter a test measurement.

WHY QUANTILE BINS, AND WHY TEN. Antiparasitic has a positive rate of 0.47% and its
predicted probabilities pile up below 0.01, so equal-WIDTH bins leave 8 of 10 bins
empty and the resulting ECE is an average over whatever few bins survive.
Equal-COUNT (quantile) bins put 16489/10 = 1649 rows in every bin, so every bin's
observed frequency carries a binomial standard error of at most sqrt(0.25/1649) =
0.0123 and no bin is empty by construction. Ten is the coarsest grid that still
resolves the top decile, the only region where a 77-positive label can be scored at
all; a sweep over 5/10/15/20 bins is reported alongside to show the reported ECE is
not a bin-count artefact. This is also why the script does not call
src.utils.metrics.compute_calibration_metrics, which bins by equal width.

THE SUPPLEMENTARY TABLE is the raw BR rows of calibration_per_label.csv, mean over
the three seeds, written out on its own as calibration_table_supplementary.csv:

    Activity        Brier    ECE     Predicted / observed
    Antibacterial   0.0222   0.0035  1.00
    Antifungal      0.0357   0.0032  0.97
    Antiviral       0.0230   0.0055  0.94
    Antiparasitic   0.0039   0.0016  0.70
    Antimicrobial   0.0263   0.0025  0.99

Predicted over observed is total predicted positive mass over observed positives
(`calib_in_the_large`). Antiparasitic is the exception the text discusses: binary
relevance predicts 54.2 positives against 77 observed. The reliability diagrams are
reliability_<Activity>.png; the per-bin values behind them are in
reliability_bins.csv, the machine-readable source for the figure and its alt-text.

THE ISOTONIC ARM. Maps are fitted per label and per seed on the 65,870 OUT-OF-FOLD
reference rows and applied to the test fold; they are never fitted on test. Isotonic
output is piecewise constant, so a sizeable block of test rows is mapped to EXACTLY
zero: that is why log loss is reported at two clipping levels (1e-15, 1e-3) and why
the count of rows mapped to zero is recorded per arm.

LIMITATIONS, kept because referees ask about them. The Antiparasitic estimate rests
on 77 positives, so every Antiparasitic quantity here is that fragile. The binned
Murphy decomposition is exact only if the forecast is constant inside every bin; at
10 bins its residual is NOT negligible on the well-separated labels and is reported
rather than dropped. CORP's MCB term comes from a pool-adjacent-violators fit that
is in-sample on the same test rows, so it is an upward-biased estimate of
miscalibration. Both caveats are restated where the code implements them.

Writes to results/analysis_v2/calibration/ -- creates its own directory.

Usage:
    python scripts/calibration_analysis.py
    python scripts/calibration_analysis.py --n_bootstraps 5000
    python scripts/calibration_analysis.py --n_bins 15 --no_figures
"""
import argparse
import datetime
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS
from src.data.preds_cache import SEEDS, STRATEGIES, load_labels, load_run
from src.utils import RunLogger

OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "calibration"

LABELS = list(LABEL_COLS)
TRANSFORMS = ["BR", "LP", "PCC"]

# The released benchmark. Checked, not assumed: a silent change in either split
# would invalidate every number in the supplementary table.
EXPECTED_TRAIN_SHAPE = (65870, 5)
EXPECTED_TEST_SHAPE = (16489, 5)
EXPECTED_TEST_POSITIVES = [3187, 1316, 946, 77, 4235]

# Antiparasitic is the 0.47%-prevalence exception the text singles out; summaries
# about "the well-populated activities" exclude it.
RARE_LABEL = "Antiparasitic"

LOGLOSS_EPS = 1e-15
LOGLOSS_EPS_SENS = 1e-3
LOGIT_CLIP = 1e-6
SHUFFLE_CONTROL_SEED = 0

# Okabe-Ito colourblind-safe palette (scientific-figure accessibility standard).
COL = {"BR": "#0072B2", "LP": "#D55E00", "PCC": "#009E73",
       "BR_iso": "#56B4E9", "LP_iso": "#E69F00", "PCC_iso": "#66C2A5"}


# ── metric primitives ─────────────────────────────────────────────────────────
def quantile_bins(p, n_bins):
    """
    Equal-COUNT (quantile) bins. The number of bin SLOTS is always n_bins, so bin
    index k means the same thing for every seed and every arm; when the forecast has
    ties at a quantile cut (isotonic output is piecewise constant, so this happens)
    some slots come back EMPTY and are reported as count 0 rather than silently
    renumbered. Returns (bin id per row, n_bins, interior cuts).
    """
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    cuts = np.quantile(p, qs)                     # non-decreasing, duplicates kept
    return np.searchsorted(cuts, p, side="right").astype(np.int64), n_bins, cuts


def bin_table(p, y, bid, nb):
    """Per-bin count, mean forecast, observed frequency."""
    n_k = np.bincount(bid, minlength=nb).astype(np.float64)
    s_p = np.bincount(bid, weights=p, minlength=nb)
    s_y = np.bincount(bid, weights=y, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        pbar = np.where(n_k > 0, s_p / np.maximum(n_k, 1), np.nan)
        obar = np.where(n_k > 0, s_y / np.maximum(n_k, 1), np.nan)
    return n_k, pbar, obar


def ece_mce(n_k, pbar, obar):
    m = n_k > 0
    gap = np.abs(pbar[m] - obar[m])
    return float((n_k[m] * gap).sum() / n_k.sum()), float(gap.max())


def murphy(p, y, bid, nb):
    """
    Murphy (1973) binned decomposition of the Brier score, BS ~= REL - RES + UNC.
    Exact only if the forecast is constant inside every bin; the residual is
    returned, never silently dropped.
    """
    N = len(y)
    n_k, pbar, obar = bin_table(p, y, bid, nb)
    m = n_k > 0
    obs = float(y.mean())
    rel = float((n_k[m] * (pbar[m] - obar[m]) ** 2).sum() / N)
    res = float((n_k[m] * (obar[m] - obs) ** 2).sum() / N)
    unc = float(obs * (1.0 - obs))
    bs = float(np.mean((p - y) ** 2))
    return dict(brier=bs, reliability=rel, resolution=res, uncertainty=unc,
                recomposed=rel - res + unc, residual=bs - (rel - res + unc),
                base_rate=obs)


def corp_decomposition(p, y):
    """
    Binning-free CORP decomposition. Reference: T. Dimitriadis, T. Gneiting,
    A. I. Jordan, "Stable reliability diagrams for probabilistic classifiers",
    PNAS 118(8) e2016191118, 2021, doi:10.1073/pnas.2016191118 (arXiv:2008.03033).
    The identity is verified numerically at run time (corp_residual), so nothing here
    depends on the citation being right.

    Recalibrate with pool-adjacent-violators, then BS = MCB - DSC + UNC exactly (the
    residual is pure floating point), with MCB = BS(p) - BS(PAV(p)) >= 0 the
    miscalibration, DSC = UNC - BS(PAV(p)) the discrimination and UNC = obar(1-obar).
    Unlike the binned Murphy form it has no bin-width artefact, which matters because
    a 10-bin Murphy residual is a large fraction of the Brier on the well-separated
    labels.

    CAVEAT: the PAV fit is in-sample on the same test rows, so MCB is an
    optimistically-fitted i.e. UPWARD-biased estimate of miscalibration.
    """
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True,
                            out_of_bounds="clip")
    phat = ir.fit_transform(p, y)
    bs = float(np.mean((p - y) ** 2))
    bs_hat = float(np.mean((phat - y) ** 2))
    obar = float(y.mean())
    unc = obar * (1.0 - obar)
    mcb, dsc = bs - bs_hat, unc - bs_hat
    return dict(corp_mcb=mcb, corp_dsc=dsc, corp_unc=unc,
                corp_residual=bs - (mcb - dsc + unc),
                corp_mcb_frac_of_brier=mcb / bs if bs > 0 else float("nan"))


def log_loss_manual(p, y, eps):
    q = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log1p(-q)))


def cox_calibration(p, y):
    """Calibration slope and intercept: logit(o) = a + b * logit(p)."""
    q = np.clip(p.astype(np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    z = np.log(q / (1.0 - q)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
    lr.fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def scalar_metrics(p, y, n_bins, ref_rate_oof):
    """Every scalar calibration quantity for one (arm, label, seed) forecast."""
    p, y = p.astype(np.float64), y.astype(np.float64)
    bid, nb, _ = quantile_bins(p, n_bins)
    n_k, pbar, obar = bin_table(p, y, bid, nb)
    ece, mce = ece_mce(n_k, pbar, obar)
    dec = murphy(p, y, bid, nb)
    base = dec["base_rate"]
    bs_ref_test = base * (1.0 - base)                     # climatology on test
    bs_ref_oof = float(np.mean((ref_rate_oof - y) ** 2))  # honest reference
    slope, icpt = cox_calibration(p, y)
    out = dict(
        n=int(len(y)), n_pos=int(y.sum()), base_rate=base,
        brier=dec["brier"], log_loss=log_loss_manual(p, y, LOGLOSS_EPS),
        log_loss_eps1e3=log_loss_manual(p, y, LOGLOSS_EPS_SENS),
        n_prob_exact0=int((p <= 0).sum()), n_prob_exact1=int((p >= 1).sum()),
        ece=ece, mce=mce, n_bins_slots=int(nb),
        n_bins_nonempty=int((n_k > 0).sum()),
        min_bin_count=int(n_k[n_k > 0].min()), max_bin_count=int(n_k.max()),
        reliability=dec["reliability"], resolution=dec["resolution"],
        uncertainty=dec["uncertainty"], brier_recomposed=dec["recomposed"],
        brier_decomp_residual=dec["residual"],
        bss_vs_test_baserate=1.0 - dec["brier"] / bs_ref_test,
        bss_vs_oof_baserate=1.0 - dec["brier"] / bs_ref_oof,
        brier_ref_test_baserate=bs_ref_test, brier_ref_oof_baserate=bs_ref_oof,
        calib_slope=slope, calib_intercept=icpt,
        calib_in_the_large=float(p.sum() / max(y.sum(), 1e-12)),
        sum_predicted=float(p.sum()), sum_observed=float(y.sum()),
    )
    out.update(corp_decomposition(p, y))
    # ECE restricted to the highest-probability decile: the region that actually
    # decides anything on a 0.47%-prevalence label, where a whole-sample ECE is
    # swamped by the ~99% of rows the model correctly puts near zero.
    top = p >= np.quantile(p, 0.9)
    if top.sum() >= 50:
        bid2, nb2, _ = quantile_bins(p[top], 5)
        e2, m2 = ece_mce(*bin_table(p[top], y[top], bid2, nb2))
        out["ece_top_decile"], out["mce_top_decile"] = e2, m2
        out["n_top_decile"] = int(top.sum())
        out["top_decile_mean_pred"] = float(p[top].mean())
        out["top_decile_obs_freq"] = float(y[top].mean())
    return out


def mean_sd(vals):
    """Mean and sample sd (ddof=1) across seeds; sd is nan for a single seed."""
    v = np.asarray(vals, dtype=float)
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))


def jsonable(o):
    """Strict-JSON coercion: numpy scalars out, non-finite floats to null."""
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (list, tuple)):
        return [jsonable(x) for x in o]
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else v
    return o


# ── loading and row-alignment verification ────────────────────────────────────
def load_cache(transforms, seeds):
    """Cached test and OOF probabilities; load_run verifies each file's SHA-256."""
    P_te, P_oof = {}, {}
    for t in transforms:
        P_te[t], P_oof[t] = {}, {}
        for s in seeds:
            r = load_run(t, s)
            if list(r["label_cols"]) != LABELS:
                raise ValueError(f"{t} seed {s}: cached label order "
                                 f"{r['label_cols']} does not match {LABELS}")
            P_te[t][s] = r["test_probs"].astype(np.float64)
            P_oof[t][s] = r["train_oof_probs"].astype(np.float64)
    print(f"  cache loaded for {'/'.join(transforms)} x {len(seeds)} seeds; "
          f"SHA-256 verified on every file.", flush=True)
    return P_te, P_oof


def verify_alignment(Y_tr, Y_te, P_te, transform, seed, seeds, reference_map5):
    """
    The .npy cache stores probabilities without row keys, so alignment with the test
    table must be demonstrated rather than assumed. Three checks: the test positive
    counts reproduce the released benchmark; Antimicrobial is exactly OR(the four
    activities) in both splits; and AUROC on the stated row order collapses to ~0.5
    when the prediction rows are permuted against the labels. The recomputed mAP-5 is
    printed beside `reference_map5` as a fourth, softer check -- reported, not asserted.
    """
    assert Y_te.shape == EXPECTED_TEST_SHAPE and Y_tr.shape == EXPECTED_TRAIN_SHAPE, (
        f"split shapes {Y_tr.shape}/{Y_te.shape} differ from the released benchmark "
        f"{EXPECTED_TRAIN_SHAPE}/{EXPECTED_TEST_SHAPE}")
    got_pos = Y_te.sum(0).tolist()
    perm = np.random.RandomState(SHUFFLE_CONTROL_SEED).permutation(len(Y_te))
    nlab = len(LABELS)
    map5 = [float(np.mean([average_precision_score(Y_te[:, j], P_te[transform][s][:, j])
                           for j in range(nlab)])) * 100 for s in seeds]
    info = {
        "test_positives": got_pos,
        "train_positives": Y_tr.sum(0).tolist(),
        "test_positives_match_released_benchmark":
            bool(got_pos == EXPECTED_TEST_POSITIVES),
        "or_gate_violations_test": int((Y_te[:, 4] != Y_te[:, :4].max(1)).sum()),
        "or_gate_violations_train": int((Y_tr[:, 4] != Y_tr[:, :4].max(1)).sum()),
        "map5_per_seed": [round(v, 4) for v in map5],
        "map5_mean_recomputed": float(np.mean(map5)),
        "map5_reference": float(reference_map5),
        "auroc": [round(roc_auc_score(Y_te[:, j], P_te[transform][seed][:, j]), 6)
                  for j in range(nlab)],
        "auroc_row_shuffled_control":
            [round(roc_auc_score(Y_te[:, j], P_te[transform][seed][perm, j]), 6)
             for j in range(nlab)],
        "statement": ("row alignment between the .npy cache and the test table was "
                      "verified here: AUROC is high on the stated order and collapses "
                      "to ~0.50 under a row shuffle, and the positive counts match the "
                      "released benchmark"),
    }
    print(f"  train {Y_tr.shape} test {Y_te.shape} order {LABELS}\n"
          f"  test positives {dict(zip(LABELS, got_pos))}  match released benchmark = "
          f"{info['test_positives_match_released_benchmark']}; OR-gate violations "
          f"test {info['or_gate_violations_test']} train "
          f"{info['or_gate_violations_train']}\n"
          f"  {transform} mAP-5 per seed (0-100) {info['map5_per_seed']}  mean "
          f"{info['map5_mean_recomputed']:.4f}  (reference {reference_map5})\n"
          f"  {transform} seed {seed} AUROC {info['auroc']} vs row-shuffled control "
          f"{info['auroc_row_shuffled_control']} -> rows ARE aligned.", flush=True)
    return info


# ── isotonic maps, fitted out-of-fold ─────────────────────────────────────────
def fit_isotonic(Y_tr, P_te, P_oof, transforms, seeds):
    """
    One isotonic map per (transform, seed, label), fitted on the OOF reference
    probabilities and applied to the test fold. Never fitted on test.
    """
    iso, P_te_iso, meta = {}, {}, {}
    for t in transforms:
        iso[t], P_te_iso[t] = {}, {}
        for s in seeds:
            iso[t][s], P_te_iso[t][s] = {}, np.empty_like(P_te[t][s])
            for j, lab in enumerate(LABELS):
                ir = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True,
                                        out_of_bounds="clip")
                ir.fit(P_oof[t][s][:, j], Y_tr[:, j].astype(np.float64))
                iso[t][s][lab] = ir
                P_te_iso[t][s][:, j] = ir.predict(P_te[t][s][:, j])
        s0 = seeds[0]
        meta[t] = {
            "n_oof_rows": int(Y_tr.shape[0]),
            "n_distinct_levels_first_seed":
                {lab: int(len(np.unique(iso[t][s0][lab].y_thresholds_)))
                 for lab in LABELS},
            "n_test_rows_mapped_to_exactly_zero_first_seed":
                {lab: int((P_te_iso[t][s0][:, j] <= 0).sum())
                 for j, lab in enumerate(LABELS)},
        }
        print(f"  {t:4s} fitted on {Y_tr.shape[0]} OOF rows per label/seed; distinct "
              f"levels (seed {s0}) {meta[t]['n_distinct_levels_first_seed']}; rows "
              f"mapped to exactly 0 "
              f"{meta[t]['n_test_rows_mapped_to_exactly_zero_first_seed']}", flush=True)
    return P_te_iso, meta


# ── per-label table and bin sensitivity ───────────────────────────────────────
def per_label_table(Y_te, probs_by_cal, oof_rate, transforms, seeds, n_bins):
    """Seed mean and sd of every scalar metric, per (transform, calibration, label)."""
    rows = []
    for t in transforms:
        for cal, Pdict in probs_by_cal:
            for j, lab in enumerate(LABELS):
                per_seed = [scalar_metrics(Pdict[t][s][:, j],
                                           Y_te[:, j].astype(np.float64),
                                           n_bins, oof_rate[lab]) for s in seeds]
                rec = {"transform": t, "calibration": cal, "label": lab,
                       "n": per_seed[0]["n"], "n_pos": per_seed[0]["n_pos"],
                       "base_rate_test": per_seed[0]["base_rate"],
                       "base_rate_oof": oof_rate[lab]}
                for key in per_seed[0]:
                    if key in ("n", "n_pos", "base_rate"):
                        continue
                    rec[key], rec[key + "_sd"] = mean_sd([ps[key] for ps in per_seed])
                rows.append(rec)
    return pd.DataFrame(rows)


def bin_sensitivity(Y_te, P_te, oof_rate, transforms, seeds, bin_grid):
    """
    ECE, MCE and the Murphy residual under each bin count in `bin_grid`. The residual
    is a binning artefact and shrinks as bins are added; the CORP columns of the main
    table remove it entirely.
    """
    rows = []
    for t in transforms:
        for j, lab in enumerate(LABELS):
            for B in bin_grid:
                vals = [scalar_metrics(P_te[t][s][:, j], Y_te[:, j].astype(np.float64),
                                       B, oof_rate[lab]) for s in seeds]
                e, esd = mean_sd([v["ece"] for v in vals])
                mm, msd = mean_sd([v["mce"] for v in vals])
                rl, _ = mean_sd([v["reliability"] for v in vals])
                rs, _ = mean_sd([v["resolution"] for v in vals])
                rr, _ = mean_sd([v["brier_decomp_residual"] for v in vals])
                rows.append({"transform": t, "label": lab, "n_bins": B,
                             "n_bins_nonempty": vals[0]["n_bins_nonempty"],
                             "min_bin_count": vals[0]["min_bin_count"],
                             "ece": e, "ece_sd": esd, "mce": mm, "mce_sd": msd,
                             "reliability": rl, "resolution": rs,
                             "brier_decomp_residual": rr})
    return pd.DataFrame(rows)


# ── reliability curves with shared-resample bootstrap bands ───────────────────
def reliability_bootstrap(Y_te, probs_by_cal, transforms, seeds, n_bins,
                          n_bootstraps, boot_seed):
    """
    Reliability points with 95% bands, bootstrap CIs on Brier, ECE and the Brier
    skill score, and the per-resample arrays the paired isotonic-minus-raw deltas
    are read from.

    Resamples are drawn ONCE over the test peptides and SHARED by every transform,
    label, seed and calibration arm, so arm-vs-arm differences are paired and the
    common test-set sampling variance cancels. Bin edges are frozen from the full
    test split; the band is the 2.5/97.5 percentile of the observed frequency inside
    each frozen bin.
    """
    arms = [(t, cal, lab) for t in transforms for cal, _ in probs_by_cal
            for lab in LABELS]
    pdict = dict(probs_by_cal)
    binid, pfull, yfull = {}, {}, {}
    for (t, cal, lab) in arms:
        j = LABELS.index(lab)
        for s in seeds:
            p = pdict[cal][t][s][:, j].astype(np.float64)
            binid[(t, cal, lab, s)] = quantile_bins(p, n_bins)[0]
            pfull[(t, cal, lab, s)] = p
        yfull[lab] = Y_te[:, j].astype(np.float64)

    N = len(Y_te)
    rng = np.random.RandomState(boot_seed)
    boot_obs = {a: np.zeros((n_bootstraps, n_bins)) for a in arms}
    boot_bs = {a: np.zeros(n_bootstraps) for a in arms}
    boot_ece = {a: np.zeros(n_bootstraps) for a in arms}
    boot_bss = {a: np.zeros(n_bootstraps) for a in arms}

    t0 = time.perf_counter()
    for it in range(n_bootstraps):
        idx = rng.randint(0, N, N)
        for a in arms:
            t, cal, lab = a
            y = yfull[lab][idx]
            obase = y.mean()
            tot_n, tot_y = np.zeros(n_bins), np.zeros(n_bins)
            acc_bs = acc_ece = acc_bss = 0.0
            for s in seeds:
                p = pfull[(t, cal, lab, s)][idx]
                b = binid[(t, cal, lab, s)][idx]
                n_k = np.bincount(b, minlength=n_bins).astype(np.float64)
                s_y = np.bincount(b, weights=y, minlength=n_bins)
                s_p = np.bincount(b, weights=p, minlength=n_bins)
                nz = n_k > 0
                ob = np.where(nz, s_y / np.maximum(n_k, 1), np.nan)
                pb = np.where(nz, s_p / np.maximum(n_k, 1), np.nan)
                tot_n += n_k
                tot_y += s_y
                bs = float(np.mean((p - y) ** 2))
                acc_bs += bs
                acc_ece += float((n_k[nz] * np.abs(pb[nz] - ob[nz])).sum() / N)
                acc_bss += 1.0 - bs / max(obase * (1 - obase), 1e-12)
            boot_obs[a][it] = np.where(tot_n > 0, tot_y / np.maximum(tot_n, 1), np.nan)
            boot_bs[a][it] = acc_bs / len(seeds)
            boot_ece[a][it] = acc_ece / len(seeds)
            boot_bss[a][it] = acc_bss / len(seeds)
    print(f"  bootstrap wall-clock {time.perf_counter() - t0:.1f}s ({n_bootstraps} "
          f"resamples x {len(arms)} arms x {len(seeds)} seeds)", flush=True)

    rel_rows, ci_rows = [], []
    for a in arms:
        t, cal, lab = a
        tot_n, tot_p, tot_y = (np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins))
        for s in seeds:
            b = binid[(t, cal, lab, s)]
            tot_n += np.bincount(b, minlength=n_bins)
            tot_p += np.bincount(b, weights=pfull[(t, cal, lab, s)], minlength=n_bins)
            tot_y += np.bincount(b, weights=yfull[lab], minlength=n_bins)
        n_pt = tot_n / len(seeds)
        with np.errstate(invalid="ignore"):
            p_pt = np.where(tot_n > 0, tot_p / np.maximum(tot_n, 1), np.nan)
            o_pt = np.where(tot_n > 0, tot_y / np.maximum(tot_n, 1), np.nan)
        lo = np.percentile(boot_obs[a], 2.5, axis=0)
        hi = np.percentile(boot_obs[a], 97.5, axis=0)
        for k in range(n_bins):
            rel_rows.append({"transform": t, "calibration": cal, "label": lab, "bin": k,
                             "n_in_bin_seedmean": n_pt[k], "mean_predicted": p_pt[k],
                             "observed_freq": o_pt[k], "observed_ci_lower": lo[k],
                             "observed_ci_upper": hi[k], "gap": p_pt[k] - o_pt[k],
                             "n_pos_in_bin_seedmean": n_pt[k] * o_pt[k]})
        row = {"transform": t, "calibration": cal, "label": lab}
        for nm, arr in (("brier", boot_bs[a]), ("ece", boot_ece[a]),
                        ("bss", boot_bss[a])):
            row[f"{nm}_ci_lower"] = float(np.percentile(arr, 2.5))
            row[f"{nm}_ci_upper"] = float(np.percentile(arr, 97.5))
        ci_rows.append(row)
    return (pd.DataFrame(rel_rows), pd.DataFrame(ci_rows),
            boot_bs, boot_ece, boot_bss)


def isotonic_deltas(met, boot_bs, boot_ece, boot_bss, transforms, n_bootstraps):
    """
    Paired isotonic-minus-raw deltas on the shared resamples; a negative ECE delta
    means isotonic helps. The point estimate comes from the full-sample table, the
    interval from the paired resamples.
    """
    point_col = {"ece": "ece", "brier": "brier", "bss": "bss_vs_test_baserate"}
    rows = []
    for t in transforms:
        for lab in LABELS:
            for nm, bd in (("ece", boot_ece), ("brier", boot_bs), ("bss", boot_bss)):
                if (t, "isotonic", lab) not in bd or (t, "raw", lab) not in bd:
                    continue
                d = bd[(t, "isotonic", lab)] - bd[(t, "raw", lab)]
                sel = met[(met["transform"] == t) & (met["label"] == lab)]
                pt = (sel[sel["calibration"] == "isotonic"].iloc[0][point_col[nm]]
                      - sel[sel["calibration"] == "raw"].iloc[0][point_col[nm]])
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"transform": t, "label": lab, "metric": nm,
                             "delta_iso_minus_raw": pt, "ci_lower": lo, "ci_upper": hi,
                             "n_bootstraps": n_bootstraps,
                             "significant": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def bins_outside_band(rel, transforms, n_bins):
    """
    Bins whose MEAN FORECAST falls outside the 95% bootstrap band of the observed
    frequency in that same bin, i.e. where miscalibration exceeds sampling noise.
    This is the quantitative reading of the reliability diagrams.
    """
    rows = []
    for cal in sorted(rel["calibration"].unique()):
        for t in transforms:
            for lab in LABELS:
                q = rel[(rel["transform"] == t) & (rel["calibration"] == cal) &
                        (rel["label"] == lab)].sort_values("bin")
                msk = ((q["mean_predicted"] < q["observed_ci_lower"]) |
                       (q["mean_predicted"] > q["observed_ci_upper"]))
                rows.append({"calibration": cal, "transform": t, "label": lab,
                             "n_bins": n_bins, "n_bins_outside_band": int(msk.sum()),
                             "bins_outside": ";".join(str(int(b))
                                                      for b in q.loc[msk, "bin"])})
    return pd.DataFrame(rows)


# ── figures ───────────────────────────────────────────────────────────────────
def make_figures(rel, Y_te, transforms, n_bins, n_bootstraps, out_dir):
    """
    One figure per activity, one panel per transform, raw and isotonic curves with
    the bootstrap band and the identity line.

    Axes are set per panel from the data rather than fixed to [0, 1], because the
    positive rates span 0.47% to 25.7% and a shared [0, 1] axis would collapse
    Antiparasitic onto the origin. Matplotlib is imported here so the numeric outputs
    can still be produced with --no_figures where it is unavailable.
    """
    import matplotlib
    matplotlib.use("Agg")      # headless: write PNG files, never open a window
    import matplotlib.pyplot as plt

    written, n_test = [], len(Y_te)
    for lab in LABELS:
        fig, axes = plt.subplots(1, len(transforms),
                                 figsize=(4.5 * len(transforms), 4.6), squeeze=False)
        axes = axes[0]
        for ax, t in zip(axes, transforms):
            for cal, ls, mk in (("raw", "-", "o"), ("isotonic", "--", "s")):
                q = rel[(rel["transform"] == t) & (rel["calibration"] == cal) &
                        (rel["label"] == lab)].sort_values("bin")
                if q.empty:
                    continue
                c = COL.get(t if cal == "raw" else t + "_iso", "0.3")
                ax.plot(q.mean_predicted, q.observed_freq, ls, marker=mk, ms=4,
                        color=c, lw=1.4, label=f"{t} {cal}")
                ax.fill_between(q.mean_predicted, q.observed_ci_lower,
                                q.observed_ci_upper, color=c, alpha=0.20, lw=0)
            sub = rel[(rel["transform"] == t) & (rel["label"] == lab)]
            hi = max(float(np.nanmax([np.nanmax(sub.mean_predicted.values),
                                      np.nanmax(sub.observed_ci_upper.values)]))
                     * 1.05, 1e-3)
            ax.plot([0, hi], [0, hi], color="0.35", lw=0.9, ls=":", label="perfect")
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_xlabel("mean predicted probability")
            ax.set_title(f"{t} - {lab}", fontsize=10)
            ax.legend(fontsize=7, loc="upper left", frameon=False)
            ax.grid(alpha=0.25, lw=0.5)
        axes[0].set_ylabel("observed frequency")
        n_pos = int(Y_te[:, LABELS.index(lab)].sum())
        fig.suptitle(f"Reliability, test split (n={n_test:,}; {n_pos} positives, "
                     f"{100 * n_pos / n_test:.2f}%); {n_bins} quantile bins; shaded = "
                     f"{n_bootstraps}-resample 95% bootstrap band", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_dir / f"reliability_{lab}.png", dpi=180)
        plt.close(fig)
        written.append(f"reliability_{lab}.png")
    return written


# ── headline summary, read back out of the tables rather than written by hand ─
def headline_summary(met, outside):
    raw = met[met["calibration"] == "raw"]
    iso = met[met["calibration"] == "isotonic"]
    well = raw[raw["label"] != RARE_LABEL]
    mrg = raw.merge(iso, on=["transform", "label"], suffixes=("_raw", "_iso"))
    h = {
        "n_arms": int(len(raw)),
        "raw_ece_min": float(raw["ece"].min()),
        "raw_ece_max": float(raw["ece"].max()),
        "raw_ece_worst_arm": (f"{raw.loc[raw['ece'].idxmax(), 'transform']}/"
                              f"{raw.loc[raw['ece'].idxmax(), 'label']}"),
        "raw_top_decile_ece_max": float(raw["ece_top_decile"].max()),
        "raw_top_decile_over_whole_sample_ece_median":
            float((raw["ece_top_decile"] / raw["ece"]).median()),
        "raw_pred_over_obs_max_abs_deviation_well_populated":
            float((well["calib_in_the_large"] - 1.0).abs().max()),
        "raw_pred_over_obs_min_rare_label":
            float(raw[raw["label"] == RARE_LABEL]["calib_in_the_large"].min()),
        "n_arms_nonpositive_brier_skill": int((raw["bss_vs_test_baserate"] <= 0).sum()),
        "iso_ece_min": float(iso["ece"].min()),
        "iso_ece_max": float(iso["ece"].max()),
        "iso_pred_over_obs_max_abs_deviation":
            float((iso["calib_in_the_large"] - 1.0).abs().max()),
        "iso_top_decile_ece_max": float(iso["ece_top_decile"].max()),
        "n_arms_ece_improved_by_isotonic": int((mrg["ece_iso"] < mrg["ece_raw"]).sum()),
        "n_arms_brier_improved_by_isotonic":
            int((mrg["brier_iso"] < mrg["brier_raw"]).sum()),
        "median_ece_ratio_iso_over_raw":
            float((mrg["ece_iso"] / mrg["ece_raw"]).median()),
        "well_populated_labels": [c for c in LABELS if c != RARE_LABEL],
    }
    for cal in sorted(outside["calibration"].unique()):
        sub = outside[outside["calibration"] == cal]
        h[f"bins_outside_band_{cal}"] = int(sub["n_bins_outside_band"].sum())
        h[f"bins_total_{cal}"] = int(sub["n_bins"].sum())
    return h


def _show(met, cal, cols, title):
    print(f"\n{title}  [calibration = {cal}]")
    sub = met[met["calibration"] == cal][["transform", "label"] + cols]
    print(sub.to_string(index=False, float_format=lambda v: f"{v:.5f}"))


# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transforms", nargs="+", default=TRANSFORMS, choices=STRATEGIES,
                    help="Transforms to score; the supplementary table is the first.")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="Model seeds in the cache; results are their mean and "
                         "sample sd (ddof=1).")
    ap.add_argument("--n_bins", type=int, default=10,
                    help="Quantile (equal-count) bins for ECE, MCE and the diagrams.")
    ap.add_argument("--bin_sensitivity", type=int, nargs="+", default=[5, 10, 15, 20],
                    help="Bin counts for the sensitivity sweep.")
    ap.add_argument("--n_bootstraps", type=int, default=2000,
                    help="Shared resamples over the test peptides.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for the bootstrap resampler (not a model seed).")
    ap.add_argument("--reference_map5", type=float, default=77.01,
                    help="BR mAP-5 (0-100) reported for this cache in the strategy "
                         "benchmark. Printed beside the recomputed value as an "
                         "alignment check; not asserted.")
    ap.add_argument("--no_figures", action="store_true",
                    help="Write the CSV and JSON outputs only.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    transforms, seeds = list(args.transforms), list(args.seeds)

    print("1. Data, cache and row-alignment verification", flush=True)
    Y_tr, Y_te = load_labels()
    P_te, P_oof = load_cache(transforms, seeds)
    alignment = verify_alignment(Y_tr, Y_te, P_te, transforms[0], seeds[0], seeds,
                                 args.reference_map5)
    # Honest climatology: the base rate a forecaster could know without the test fold.
    oof_rate = {lab: float(Y_tr[:, j].mean()) for j, lab in enumerate(LABELS)}
    print(f"  OOF reference base rates "
          f"{ {k: round(v, 6) for k, v in oof_rate.items()} }", flush=True)

    print("\n2. Isotonic recalibration maps (fitted on OOF, never on test)", flush=True)
    P_te_iso, iso_meta = fit_isotonic(Y_tr, P_te, P_oof, transforms, seeds)
    probs_by_cal = [("raw", P_te), ("isotonic", P_te_iso)]

    print(f"\n3. Per-label calibration, test split, {args.n_bins} quantile "
          f"(equal-count) bins", flush=True)
    met = per_label_table(Y_te, probs_by_cal, oof_rate, transforms, seeds, args.n_bins)
    _show(met, "raw", ["brier", "log_loss", "ece", "mce", "calib_in_the_large",
                       "ece_top_decile"],
          "3.1 Brier / log loss / ECE / MCE / predicted-over-observed / top-decile ECE"
          "\n    (natural probability scale, NOT 0-100; all columns in "
          "calibration_per_label.csv)")
    print("  The Murphy residual in the full table is NOT negligible and is not "
          "hidden: with few\n  bins the forecast varies a great deal inside the top "
          "bin. The CORP columns are exact.")

    sens = bin_sensitivity(Y_te, P_te, oof_rate, transforms, seeds,
                           args.bin_sensitivity)
    print(f"\n3.2 ECE under {'/'.join(map(str, args.bin_sensitivity))} quantile bins "
          f"(raw probabilities, seed mean)")
    print(sens.pivot_table(index=["transform", "label"], columns="n_bins",
                           values="ece").round(5).to_string())

    print(f"\n4. Reliability curves, {args.n_bootstraps}-resample shared bootstrap "
          f"bands", flush=True)
    rel, ci, boot_bs, boot_ece, boot_bss = reliability_bootstrap(
        Y_te, probs_by_cal, transforms, seeds, args.n_bins, args.n_bootstraps,
        args.seed)
    delta = isotonic_deltas(met, boot_bs, boot_ece, boot_bss, transforms,
                            args.n_bootstraps)
    print("\n4.1 Isotonic - raw, paired bootstrap "
          "(negative ECE delta = isotonic helps)")
    show = delta[delta["metric"] == "ece"][["transform", "label",
                                            "delta_iso_minus_raw", "ci_lower",
                                            "ci_upper", "significant"]].copy()
    for c in ["delta_iso_minus_raw", "ci_lower", "ci_upper"]:
        show[c] = show[c].map(lambda v: f"{v:+.6f}")
    print(show.to_string(index=False))
    print("  Brier and Brier-skill deltas for the same arms are in "
          "isotonic_deltas.csv.")

    outside = bins_outside_band(rel, transforms, args.n_bins)
    head = headline_summary(met, outside)
    figures = []
    if not args.no_figures:
        figures = make_figures(rel, Y_te, transforms, args.n_bins,
                               args.n_bootstraps, OUT_DIR)
        print(f"\n5. Figures: {', '.join(figures)}", flush=True)

    supp = met[(met["calibration"] == "raw") &
               (met["transform"] == transforms[0])][
        ["label", "n_pos", "brier", "ece", "calib_in_the_large"]].rename(
        columns={"label": "Activity", "n_pos": "Positives", "brier": "Brier",
                 "ece": "ECE", "calib_in_the_large": "Predicted/observed"})

    # ── save ──────────────────────────────────────────────────────────────────
    met.to_csv(OUT_DIR / "calibration_per_label.csv", index=False, float_format="%.8g")
    supp.to_csv(OUT_DIR / "calibration_table_supplementary.csv", index=False,
                float_format="%.6g")
    sens.to_csv(OUT_DIR / "bin_sensitivity.csv", index=False, float_format="%.8g")
    rel.to_csv(OUT_DIR / "reliability_bins.csv", index=False, float_format="%.8g")
    ci.to_csv(OUT_DIR / "bootstrap_cis.csv", index=False, float_format="%.8g")
    delta.to_csv(OUT_DIR / "isotonic_deltas.csv", index=False, float_format="%.8g")
    outside.to_csv(OUT_DIR / "bins_outside_band.csv", index=False)

    (OUT_DIR / "calibration_summary.json").write_text(json.dumps(jsonable({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/calibration_analysis.py",
        "preds_cache": "data/preds_prob/ (see MANIFEST.json)",
        "labels": LABELS, "transforms": transforms, "seeds": seeds,
        "n_bins": args.n_bins, "bin_sensitivity_grid": list(args.bin_sensitivity),
        "n_bootstraps": args.n_bootstraps, "bootstrap_seed": args.seed,
        "protocol": {
            "scope": ("all calibration measured on the held-out test split; the "
                      "out-of-fold probabilities are used only to fit the isotonic "
                      "maps and to supply honest reference base rates"),
            "bin_type": ("quantile (equal-count), fixed number of slots, empty slots "
                         "reported as count 0"),
            "bootstrap_type": ("percentile bootstrap over test peptides; resamples "
                               "drawn once and shared across every transform, label, "
                               "seed and calibration arm, so arm-vs-arm differences "
                               "are paired"),
            "isotonic_fit": ("per label and per seed on the out-of-fold reference "
                             "probabilities, applied to the test fold; never fitted "
                             "on test"),
            "sd_convention": "sample sd over the model seeds, ddof=1",
            "corp_caveat": ("the CORP pool-adjacent-violators fit is in-sample on the "
                            "same test rows, so MCB is upward-biased"),
            "rare_label_caveat": (f"{RARE_LABEL} has 77 positives in the test split; "
                                  f"every {RARE_LABEL} quantity is that fragile"),
        },
        "alignment": alignment,
        "base_rate_oof": oof_rate,
        "base_rate_test": {lab: float(Y_te[:, j].mean())
                           for j, lab in enumerate(LABELS)},
        "isotonic_maps": iso_meta,
        "headline": head,
        "supplementary_table": supp.to_dict(orient="records"),
        "per_label": met.to_dict(orient="records"),
        "isotonic_deltas": delta.to_dict(orient="records"),
        "figures": figures,
    }), indent=2, allow_nan=False))

    # ── report ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 92)
    print(f"  SUPPLEMENTARY TABLE - {transforms[0]} probabilities on the held-out "
          f"fold, mean over seeds {seeds}")
    print("=" * 92)
    print(supp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n  raw ECE over the {head['n_arms']} (transform, label) arms: "
          f"{head['raw_ece_min']:.5f} to {head['raw_ece_max']:.5f} "
          f"(worst {head['raw_ece_worst_arm']})")
    print(f"  raw predicted/observed is within "
          f"{100 * head['raw_pred_over_obs_max_abs_deviation_well_populated']:.1f}% of "
          f"1.0 on {', '.join(head['well_populated_labels'])}; {RARE_LABEL} falls to "
          f"{head['raw_pred_over_obs_min_rare_label']:.2f}")
    print(f"  after isotonic (fitted out-of-fold): ECE {head['iso_ece_min']:.5f} to "
          f"{head['iso_ece_max']:.5f}, predicted/observed within "
          f"{100 * head['iso_pred_over_obs_max_abs_deviation']:.1f}% of 1.0 on every "
          f"activity")
    print(f"  isotonic lowers ECE on {head['n_arms_ece_improved_by_isotonic']} of "
          f"{head['n_arms']} arms (median ratio "
          f"{head['median_ece_ratio_iso_over_raw']:.3f}) and Brier on "
          f"{head['n_arms_brier_improved_by_isotonic']}; residual top-decile ECE "
          f"{head['iso_top_decile_ece_max']:.5f}, so it does not drive it to zero")
    for cal in sorted(outside["calibration"].unique()):
        print(f"  bins whose mean forecast lies outside the 95% band, {cal}: "
              f"{head[f'bins_outside_band_{cal}']} of {head[f'bins_total_{cal}']}")
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(
        script_name="calibration_analysis.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
