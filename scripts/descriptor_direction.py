"""
Per-descriptor direction of effect: what each of the 330 descriptors says about
each activity on its own, with no model involved.

Backs the §3.4 paragraph on which descriptors carry the signal and in which
direction, and the Discussion sentence on the antiviral reversal: the
single-descriptor areas under the curve quoted for hydrophobic moment, charge
density, length, net charge and isoelectric point; the count of physicochemical
scalars whose direction is not consistent across the four activities; and the
count of descriptors significant for two or more activities with opposite signs
and bootstrap intervals excluding zero in both directions.

WHAT IS COMPUTED
----------------
Every descriptor against each of the four real activities. Antimicrobial is
excluded: it is a deterministic OR of the other four, so it is not independent
evidence.

  point-biserial r  Pearson r between the descriptor and the 0/1 label, with the
                    two-sided p from t = r*sqrt((n-2)/(1-r^2)) on n-2 degrees
                    of freedom.
  single-descriptor area under the receiver operating characteristic curve
  AUC               (AUC) of the descriptor used alone as a score, tie-corrected
                    (Mann-Whitney U with mid-ranks). REPORTED AS-IS and never
                    folded to max(auc, 1-auc), so AUC < 0.5 means negatively
                    associated. Every direction claim in the manuscript rests on
                    keeping it unfolded.
  95% intervals     percentile bootstrap on both, 2,000 resamples by default,
                    SHARED across all 330 descriptors and all four activities:
                    one multiplicity matrix is applied to every cell, so any
                    comparison between two cells is paired on the same peptides.

Multiple testing is a Benjamini-Hochberg false discovery rate (FDR) correction
over all 330 x 4 = 1,320 tests JOINTLY, not per activity.

SPLIT
-----
Primary is the held-out test fold, the split every manuscript metric is reported
on, so these associations are directly comparable to the model results. Nothing
is fitted here -- these are descriptive statistics of the data -- so using it
leaks nothing into any model. The two in-context folds pooled serve as a
reference, point estimates only, used to check that each sign replicates across
splits.

HOW TO READ THE TABLE
---------------------
1. |point-biserial| is NOT comparable across activities. For a label of
   prevalence p, r_pb = sqrt(p(1-p)) * (mu_pos - mu_neg) / sigma_x(total), so
   it is mechanically compressed for rarer labels. The prevalence factor and
   the prevalence-free g = r / sqrt(p(1-p)) are reported beside it. AUC never
   had the factor; cross-activity statements should use AUC.
2. sign(point-biserial) is mean-based, sign(AUC - 0.5) is rank-based. For skewed
   or zero-inflated descriptors they can legitimately disagree: most positives
   sit tied at the floor while a rich minority pulls the mean. Both are right
   about their own question, so the disagreements are counted and the confident
   ones listed and no prose claim is written from the wrong statistic.
3. Antiparasitic has 77 test positives and intervals several times wider than
   Antibacterial's. Its descriptor rankings should not be read as biology.
4. These are univariate associations, NOT adjusted for peptide length, which is
   itself the most extreme single descriptor in this benchmark. Any association
   here may partly restate the fact that actives in this benchmark are short
   peptides and inactives long proteins, as §3.4 says of length itself.

Reads  data/final/final_{test,fold1,fold2}.* plus data/final/CHECKSUMS.json,
       against which shape, per-label positive counts and (for Parquet inputs)
       the SHA-256 are verified. Optionally data/final_v2/final_test.* for the
       corrected-CTD sensitivity arm; scripts/regen_ctd_fixed.py produces that
       directory, which is not shipped, so the arm is skipped when absent.
Writes results/analysis_v2/descriptor_direction/: descriptor_direction.csv
       (1,320 rows), top20_per_activity.csv, physchem_table.csv,
       sign_reversals.csv, sign_flips_test_vs_reference.csv,
       sign_concordance_disagreements.csv, ctd_v2_sensitivity.csv (when run) and
       descriptor_direction_summary.json.

CPU only; nothing is fitted and no GPU work is issued. On the run behind the
manuscript the whole script took 550 s, of which 530 s were the AUC intervals
and 6 s the point-biserial ones. Peak memory is set by the (distinct values x
resamples) dense arrays in boot_auc_column. Cap BLAS threads from the
environment on a shared machine, e.g. OMP_NUM_THREADS=2.

Usage:
    python scripts/descriptor_direction.py
    python scripts/descriptor_direction.py --n_bootstraps 5000
    python scripts/descriptor_direction.py --skip_v2
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as st

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table, resolve_table
from src.data.preds_cache import ANALYSIS_LABELS
from src.utils import RunLogger

OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "descriptor_direction"
DATA = REPO_ROOT / "data" / "final"
DATA_V2 = REPO_ROOT / "data" / "final_v2"

ACTIVITIES = list(ANALYSIS_LABELS)
NON_FEATURE = set(LABEL_COLS) | {"Hash", "Sequence"}
N_FEATURES = 330

CTD_PROPS = ["Hydrophobicity", "Volume", "Polarity", "Polarizability",
             "Charge", "SecondaryStruct", "SolventAccessibility"]
PHYSCHEM = ["Length", "Charge", "ChargeDensity", "pI", "InstabilityInd",
            "Aromaticity", "AliphaticInd", "BomanInd", "HydrophRatio",
            "HydrophobicMoment"]

# The nine columns the tidy table leads with, in this order. Everything else the
# analysis produces is kept, but follows them.
REQUIRED_COLS = ["descriptor", "family", "activity", "point_biserial", "p", "q",
                 "auc", "n_pos", "n_neg"]
# Fixed draw for the scipy/sklearn cross-check. Not an analysis seed: it only
# decides which columns are verified against the reference implementations.
CROSSCHECK_SEED = 7


def family_of(col):
    """
    Top-level family of one descriptor, plus its CTD sub-property.

    Replicated from scripts/feature_group_attribution.py::build_groups so the
    `family` column here is the SAME partition as the feature-attribution table.
    Replicated rather than imported because that module imports src.models,
    which pulls in TabPFN and torch; this analysis is model-free.

    'Charge' is ambiguous: it is both a CTD property prefix (Charge_C_1, ...)
    and a bare physicochemical scalar. The CTD test requires the underscore, so
    the bare column falls through to PhysChem, which is correct.
    """
    ctd = next((p for p in CTD_PROPS if col.startswith(p + "_")), None)
    if col.startswith("ESM"):
        return "ESM", ""
    if ctd:
        return "CTD", f"CTD:{ctd}"
    if col.startswith("AAC_"):
        return "AAC", ""
    if col.startswith("AAIndex"):
        return "AAIndex", ""
    if col.startswith("motif"):
        return "Motif", ""
    if col.startswith("dens"):
        return "Density", ""
    if col.startswith("cleavage"):
        return "Cleavage", ""
    if col in PHYSCHEM:
        return "PhysChem", ""
    raise ValueError(f"unassigned feature: {col}")


# ── point estimates ──────────────────────────────────────────────────────────
def point_biserial_all(X, y):
    """
    Pearson r and its two-sided p between every column of X (n, p) and the
    binary vector y (n,). Vectorised; identical to scipy.stats.pointbiserialr
    column by column, which crosscheck() asserts at run time. r is nan for
    constant columns.
    """
    n = X.shape[0]
    xm, xs = X.mean(axis=0), X.std(axis=0)          # population sd, ddof=0
    ym, ys = y.mean(), y.std()
    cov = (X * y[:, None]).mean(axis=0) - xm * ym
    with np.errstate(divide="ignore", invalid="ignore"):
        r = cov / (xs * ys)
    r = np.clip(np.where(xs > 0, r, np.nan), -1.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        tiny = np.finfo(np.float64).tiny
        tstat = r * np.sqrt((n - 2) / np.maximum(1.0 - r ** 2, tiny))
    p = 2.0 * st.t.sf(np.abs(tstat), df=n - 2)
    return r, np.where(np.isnan(r), np.nan, p)


def auc_all(X, y):
    """
    ROC AUC of each column of X used alone as a score, tie-corrected via
    mid-ranks (Mann-Whitney U / (n1*n0)). NOT folded: values below 0.5 are kept,
    because the direction is the point of this analysis. Constant columns give
    exactly 0.5.
    """
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = np.apply_along_axis(st.rankdata, 0, X)      # average ranks for ties
    return (ranks[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def benjamini_hochberg(pvals):
    """
    Benjamini-Hochberg step-up FDR; returns adjusted p values in input order.

    Implemented here rather than taken from statsmodels, which is an optional
    extra in this repository and would otherwise be pulled in for this one line
    of the analysis. Checked against
    statsmodels.stats.multitest.multipletests(method='fdr_bh') on the 1,320
    p values of the published run: largest absolute difference in q 2.2e-16, and
    both select the same 845 cells at q < 0.05. check_bh() repeats that check at
    run time whenever statsmodels happens to be importable.

    Pass only finite p values. Non-finite ones are not tests and must not be
    allowed to inflate the denominator m.
    """
    p = np.asarray(pvals, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("benjamini_hochberg received non-finite p values")
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]    # enforce monotonicity
    q = np.empty(m, dtype=np.float64)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    return q


def check_bh(p_finite, q_inline, alpha):
    """Cross-check benjamini_hochberg against statsmodels when it is installed."""
    try:
        from statsmodels.stats.multitest import multipletests
    except ImportError:
        return {"method": "inline Benjamini-Hochberg step-up",
                "statsmodels_available": False,
                "note": "statsmodels absent; the inline implementation agreed "
                        "with it to 2.2e-16 on the published run"}
    _, q_sm, _, _ = multipletests(p_finite, alpha=alpha, method="fdr_bh")
    delta = float(np.max(np.abs(q_inline - q_sm)))
    assert delta < 1e-12, f"inline BH disagrees with statsmodels by {delta:.3e}"
    return {"method": "inline Benjamini-Hochberg step-up",
            "statsmodels_available": True,
            "max_abs_delta_vs_statsmodels": delta,
            "n_significant_inline": int((q_inline < alpha).sum()),
            "n_significant_statsmodels": int((q_sm < alpha).sum()),
            "note": f"agrees with statsmodels fdr_bh to {delta:.1e}"}


# ── bootstrap: one shared multiplicity matrix W (B x n) ──────────────────────
def make_weights(n, n_boot, seed):
    """
    Bootstrap multiplicities. Drawing n rows with replacement is exactly a
    Multinomial(n, uniform) draw of per-row counts, so this is an ordinary
    nonparametric bootstrap; and because ONE W is reused for every descriptor
    and every activity, every comparison made from these intervals is paired on
    the same resampled peptides.
    """
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float32)
    assert W.shape == (n_boot, n) and np.all(W.sum(axis=1) == n)
    return W


def boot_r(Xz, y, W):
    """
    Bootstrap point-biserial r for all columns at once, from weighted sufficient
    statistics; returns a (B, p) array. Xz must be column-standardised X: Pearson
    r is invariant to an affine transform of x, so this is exact rather than an
    approximation, and only buys numerical conditioning.
    """
    n = Xz.shape[0]
    W64 = W.astype(np.float64)
    Sx, Sxx = W64 @ Xz, W64 @ (Xz ** 2)
    Sxy, Sy = W64 @ (Xz * y[:, None]), W64 @ y          # Sy is n1 per resample
    mx, my = Sx / n, (Sy / n)[:, None]
    cov = Sxy / n - mx * my
    vx = Sxx / n - mx ** 2
    vy = (Sy / n - (Sy / n) ** 2)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = cov / np.sqrt(vx * vy)
    return np.clip(r, -1.0, 1.0)


def group_ids(x):
    """Dense 0..G-1 id of each row's value within the sorted unique values of x."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    newg = np.empty(len(x), dtype=bool)
    newg[0] = True
    newg[1:] = xs[1:] != xs[:-1]
    gid_sorted = np.cumsum(newg) - 1
    gid = np.empty(len(x), dtype=np.int64)
    gid[order] = gid_sorted
    return gid, int(gid_sorted[-1]) + 1


def boot_auc_column(gid, n_groups, Wt, ymasks):
    """
    Bootstrap AUC for ONE descriptor against every activity, exactly tie-corrected:

      AUC_b = [ sum_g Gpos[g,b] * ( below_neg[g,b] + 0.5*Gneg[g,b] ) ] / (n1_b*n0_b)

    where Gpos/Gneg are the bootstrap-weighted counts of positives/negatives at
    each distinct descriptor value g (ascending) and below_neg is the weighted
    count of negatives at strictly smaller values. This is the mid-rank
    Mann-Whitney AUC on the resampled sample, so ties are handled exactly rather
    than by jittering or dropping them.

    Wt is (n, B) float32. Returns {activity: (B,) array}.
    """
    n = Wt.shape[0]
    S_all = sp.csr_matrix((np.ones(n, np.float32), (gid, np.arange(n))),
                          shape=(n_groups, n))
    Gall = S_all @ Wt                                  # (G,B)
    cum_all = np.cumsum(Gall, axis=0)
    out = {}
    for act, ypos in ymasks.items():
        idx = np.flatnonzero(ypos)
        S_pos = sp.csr_matrix((np.ones(len(idx), np.float32), (gid[idx], idx)),
                              shape=(n_groups, n))
        Gpos = S_pos @ Wt
        Gneg = Gall - Gpos
        below_neg = (cum_all - Gall) - (np.cumsum(Gpos, axis=0) - Gpos)
        U = np.einsum("gb,gb->b", Gpos.astype(np.float64),
                      (below_neg + 0.5 * Gneg).astype(np.float64))
        n1b = Gpos.sum(axis=0, dtype=np.float64)
        n0b = Gneg.sum(axis=0, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[act] = U / (n1b * n0b)
    return out


def pct_ci(a):
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan, np.nan
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ── input verification ───────────────────────────────────────────────────────
def verify_split(df, key, path, checksums, verify_sha=True):
    """
    Row-alignment and fingerprint check of one feature matrix against
    data/final/CHECKSUMS.json.

    Shape and per-label positive counts are always checked, so a reordered,
    truncated or relabelled matrix cannot pass silently. The SHA-256 is checked
    only for Parquet inputs, because CHECKSUMS.json fingerprints the shipped
    Parquet files; a CSV written by scripts/materialize_features.py carries the
    same values but different bytes.
    """
    ref = checksums[key]
    if (df.shape[0], df.shape[1]) != (ref["rows"], ref["cols"]):
        raise ValueError(f"{key}: shape {df.shape} != "
                         f"({ref['rows']}, {ref['cols']}) in CHECKSUMS.json")
    got = {c: int(df[c].sum()) for c in LABEL_COLS}
    if got != ref["positives"]:
        raise ValueError(f"{key}: label counts {got} != {ref['positives']} in "
                         f"CHECKSUMS.json -- the rows are not the expected ones")
    sha_ok = None
    if verify_sha and path.suffix == ".parquet":
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        sha_ok = sha == ref["sha256"]
        if not sha_ok:
            raise ValueError(f"{key}: sha256 {sha[:16]}... != "
                             f"{ref['sha256'][:16]}... in CHECKSUMS.json")
    return {"file": path.name, "rows": int(df.shape[0]),
            "labels_verified": True, "sha256_verified": sha_ok}


def crosscheck(X, frame, pt, n_cols):
    """
    Assert the vectorised statistics against scipy.stats.pointbiserialr and
    sklearn.metrics.roc_auc_score on a random subset of columns, for every
    activity. A correctness gate, not diagnostics: a silent change in either
    vectorised routine would move manuscript numbers.
    """
    from sklearn.metrics import roc_auc_score

    cols = np.random.default_rng(CROSSCHECK_SEED).choice(
        X.shape[1], min(n_cols, X.shape[1]), replace=False)
    d_r = d_auc = 0.0
    for act in ACTIVITIES:
        y = frame[act].to_numpy()
        for j in cols:
            if X[:, j].std() == 0:
                continue
            rs, ps = st.pointbiserialr(y, X[:, j])
            d_r = max(d_r, abs(rs - pt[act]["r"][j]), abs(ps - pt[act]["p"][j]))
            d_auc = max(d_auc, abs(roc_auc_score(y, X[:, j]) - pt[act]["auc"][j]))
    assert d_r < 1e-9, f"point-biserial disagrees with scipy by {d_r:.3e}"
    assert d_auc < 1e-12, f"AUC disagrees with sklearn by {d_auc:.3e}"
    return {"n_columns": int(len(cols)), "max_abs_delta_point_biserial": float(d_r),
            "max_abs_delta_auc": float(d_auc)}


# ── analysis blocks ──────────────────────────────────────────────────────────
def load_splits(data_dir, verify_sha):
    """Load and verify the three splits; return (test, reference, feats, prov)."""
    checksums = json.loads((data_dir / "CHECKSUMS.json").read_text())
    frames, prov = {}, {}
    for key in ("final_test", "final_fold1", "final_fold2"):
        path = resolve_table(data_dir / f"{key}.csv")
        frames[key] = read_table(path)
        prov[key] = verify_split(frames[key], key, path, checksums, verify_sha)
        print(f"    {key:<12} {prov[key]['rows']:>6,} rows  ({prov[key]['file']}, "
              f"labels verified, sha256 {prov[key]['sha256_verified']})", flush=True)
    test = frames["final_test"]
    assert (list(frames["final_fold1"].columns) == list(test.columns)
            == list(frames["final_fold2"].columns)), "the splits' columns differ"
    ref = pd.concat([frames["final_fold1"], frames["final_fold2"]],
                    ignore_index=True)
    feats = [c for c in test.columns if c not in NON_FEATURE]
    assert len(feats) == N_FEATURES, f"expected {N_FEATURES}, got {len(feats)}"
    return test, ref, feats, prov


def build_tidy(feats, fam, pt, alpha):
    """One row per descriptor x activity, sorted by activity then descriptor."""
    rows = []
    for act in ACTIVITIES:
        d = pt[act]
        for j, c in enumerate(feats):
            top, sub = fam[c]
            rt, rr = d["r"][j], d["r_ref"][j]
            rows.append(dict(
                descriptor=c, family=top, activity=act,
                point_biserial=rt, p=d["p"][j], q=d["q"][j], auc=d["auc"][j],
                n_pos=d["n_pos"], n_neg=d["n_neg"], ctd_subproperty=sub,
                pb_ci_lo=d["r_lo"][j], pb_ci_hi=d["r_hi"][j],
                auc_ci_lo=d["auc_lo"][j], auc_ci_hi=d["auc_hi"][j],
                direction=("positive" if rt > 0 else "negative" if rt < 0
                           else "none") if np.isfinite(rt) else "undefined",
                significant_bh=bool(np.isfinite(d["q"][j]) and d["q"][j] < alpha),
                point_biserial_ref=rr, auc_ref=d["auc_ref"][j],
                n_pos_ref=d["n_pos_ref"], n_neg_ref=d["n_neg_ref"],
                sign_agrees_with_ref=bool(np.isfinite(rt) and np.isfinite(rr)
                                          and np.sign(rt) == np.sign(rr))))
    tidy = pd.DataFrame(rows)
    tidy["activity"] = pd.Categorical(tidy["activity"], ACTIVITIES, ordered=True)
    return tidy.sort_values(["activity", "descriptor"]).reset_index(drop=True)


def add_effect_scales(tidy, pt):
    """
    Prevalence factor and prevalence-free effect size.

    |r_pb| = sqrt(p(1-p)) * |mu_pos - mu_neg| / sigma_x(total), so it is
    compressed for rarer labels for reasons that have nothing to do with
    biology. g divides that factor out; AUC never had it.
    """
    prevalence = {}
    for act in ACTIVITIES:
        npos, nneg = pt[act]["n_pos"], pt[act]["n_neg"]
        pr = npos / (npos + nneg)
        prevalence[act] = dict(prevalence=pr, n_pos=npos, n_neg=nneg,
                               prevalence_factor=float(np.sqrt(pr * (1 - pr))))
    # .astype(str) first: mapping a Categorical returns a Categorical, which
    # cannot then be divided into.
    tidy["prevalence_factor"] = tidy.activity.astype(str).map(
        {a: prevalence[a]["prevalence_factor"] for a in ACTIVITIES}).astype(float)
    tidy["std_mean_diff_total_sd"] = tidy.point_biserial / tidy.prevalence_factor
    tidy["abs_auc_deviation"] = (tidy.auc - 0.5).abs()
    return prevalence


def add_sign_concordance(tidy):
    """
    Does the mean-based direction agree with the rank-based one?

    A disagreement is 'confident' when the point-biserial interval excludes 0 AND
    the AUC interval excludes 0.5 and the two signs still differ. Those are the
    cells where a sentence of the form "higher X goes with Y" would be wrong if
    written from the point-biserial alone.
    """
    tidy["sign_pb"] = np.sign(tidy.point_biserial)
    tidy["sign_auc"] = np.sign(tidy.auc - 0.5)
    tidy["signs_agree"] = tidy.sign_pb == tidy.sign_auc
    tidy["pb_ci_excl_0"] = (tidy.pb_ci_lo > 0) | (tidy.pb_ci_hi < 0)
    tidy["auc_ci_excl_half"] = (tidy.auc_ci_lo > 0.5) | (tidy.auc_ci_hi < 0.5)
    tidy["confident_disagreement"] = (
        ~tidy.signs_agree & tidy.pb_ci_excl_0 & tidy.auc_ci_excl_half)
    return {
        "n_cells": int(len(tidy)),
        "n_signs_agree": int(tidy.signs_agree.sum()),
        "n_signs_disagree": int((~tidy.signs_agree).sum()),
        "n_confident_disagreement": int(tidy.confident_disagreement.sum()),
        "definition_confident": "point-biserial CI excludes 0 AND AUC CI excludes "
                                "0.5, yet the two signs differ",
        "per_activity": {a: {
            "n_disagree": int((~tidy.signs_agree[tidy.activity == a]).sum()),
            "n_confident_disagree": int(
                tidy.confident_disagreement[tidy.activity == a].sum())}
            for a in ACTIVITIES},
        "physchem_cells_disagreeing": int(
            (tidy.descriptor.isin(PHYSCHEM) & ~tidy.signs_agree).sum()),
        "explanation": "sign(point-biserial) is mean-based, sign(AUC-0.5) is "
                       "rank-based; they diverge for skewed or zero-inflated "
                       "descriptors, where most positives sit tied at the floor "
                       "but a rich minority pulls the mean. Neither is wrong; a "
                       "prose direction claim must say which it rests on.",
    }


def physchem_direction(tidy):
    """
    AUC of the ten highlighted scalars across the four activities, on the
    prevalence-free scale, and whether each points the same way for all four.
    """
    out = {}
    for d in PHYSCHEM:
        auc = {a: float(tidy[(tidy.descriptor == d)
                             & (tidy.activity == a)].auc.iloc[0])
               for a in ACTIVITIES}
        dev = {a: auc[a] - 0.5 for a in ACTIVITIES}
        mx, mn = (max(abs(v) for v in dev.values()),
                  min(abs(v) for v in dev.values()))
        same_way = len({np.sign(v) for v in dev.values()}) == 1
        out[d] = dict(auc=auc, sign_consistent=bool(same_way),
                      signs={a: ("+" if dev[a] > 0 else "-") for a in ACTIVITIES},
                      max_abs_dev=mx, min_abs_dev=mn, spread_abs_dev=mx - mn)
    return out, [d for d in PHYSCHEM if not out[d]["sign_consistent"]]


def sign_reversals(tidy, feats, fam):
    """
    Descriptors that are BH-significant for two or more activities with mixed
    sign. A reversal is only counted as strict when at least one activity's
    bootstrap interval lies wholly above zero and another's wholly below.
    """
    by_desc = {k: v for k, v in tidy.groupby("descriptor", sort=False)}
    rows = []
    for c in feats:
        sig = by_desc[c]
        sig = sig[sig.significant_bh & sig.point_biserial.notna()]
        if len(sig) < 2:
            continue
        signs = np.sign(sig.point_biserial.to_numpy())
        if (signs > 0).all() or (signs < 0).all():
            continue
        pos, neg = sig[sig.pb_ci_lo > 0], sig[sig.pb_ci_hi < 0]
        rows.append(dict(
            descriptor=c, family=fam[c][0],
            positive_in=";".join(pos.activity.astype(str)),
            negative_in=";".join(neg.activity.astype(str)),
            ci_excludes_zero_both_directions=len(pos) > 0 and len(neg) > 0,
            detail=" | ".join(
                f"{r.activity}:{r.point_biserial:+.3f}"
                f"[{r.pb_ci_lo:+.3f},{r.pb_ci_hi:+.3f}]"
                for _, r in sig.iterrows())))
    return pd.DataFrame(rows)


def sign_stability(tidy):
    """Does each sign replicate on the pooled in-context folds?"""
    out = {}
    for act in ACTIVITIES:
        s = tidy[tidy.activity == act]
        ok = s.point_biserial.notna() & s.point_biserial_ref.notna()
        agree, sig = s.sign_agrees_with_ref & ok, s.significant_bh & ok
        out[act] = dict(
            n_defined=int(ok.sum()), n_sign_agree=int(agree.sum()),
            frac_sign_agree=float(agree.sum() / max(int(ok.sum()), 1)),
            n_bh_significant=int(sig.sum()),
            n_bh_significant_sign_agree=int((sig & s.sign_agrees_with_ref).sum()),
            frac_bh_significant_sign_agree=float(
                (sig & s.sign_agrees_with_ref).sum() / max(int(sig.sum()), 1)),
            r_test_vs_ref_spearman=float(st.spearmanr(
                s.point_biserial[ok], s.point_biserial_ref[ok]).statistic))
    return out


def summarise(tidy):
    """Headline numbers per activity."""
    out = {}
    for act in ACTIVITIES:
        s = tidy[tidy.activity == act]
        best = s.loc[s.point_biserial.abs().idxmax()]
        bphys = s[s.descriptor.isin(PHYSCHEM)]
        bp = bphys.loc[bphys.point_biserial.abs().idxmax()]
        out[act] = dict(
            n_pos=int(s.n_pos.iloc[0]), n_neg=int(s.n_neg.iloc[0]),
            n_bh_significant=int(s.significant_bh.sum()),
            n_positive_sig=int((s.significant_bh & (s.point_biserial > 0)).sum()),
            n_negative_sig=int((s.significant_bh & (s.point_biserial < 0)).sum()),
            max_abs_pb_descriptor=str(best.descriptor),
            max_abs_pb=float(best.point_biserial),
            max_abs_pb_ci=[float(best.pb_ci_lo), float(best.pb_ci_hi)],
            max_abs_pb_auc=float(best.auc),
            max_abs_pb_auc_ci=[float(best.auc_ci_lo), float(best.auc_ci_hi)],
            best_physchem_descriptor=str(bp.descriptor),
            best_physchem_pb=float(bp.point_biserial),
            best_physchem_pb_ci=[float(bp.pb_ci_lo), float(bp.pb_ci_hi)],
            best_physchem_auc=float(bp.auc),
            best_physchem_auc_ci=[float(bp.auc_ci_lo), float(bp.auc_ci_hi)],
            auc_min=float(s.auc.min()), auc_max=float(s.auc.max()),
            n_auc_below_half=int((s.auc < 0.5).sum()),
            mean_pb_ci_width=float((s.pb_ci_hi - s.pb_ci_lo).mean()),
            mean_auc_ci_width=float((s.auc_ci_hi - s.auc_ci_lo).mean()))
    return out


def ctd_v2_sensitivity(args, feats, fam, pt, tidy, test, X):
    """
    Do the directions survive the corrected CTD block?

    data/final_v2/ differs from data/final/ only in the regenerated CTD columns
    (scripts/regen_ctd_fixed.py; docs/DATA.md records that 38 of the 330 columns
    change). It is not shipped, so this arm is skipped when absent.

    The comparison has to be RELATIVE, not absolute. data/final/ is stored
    float32 while regen_ctd_fixed.py writes float64, so on a round trip every
    column differs by about one float32 epsilon (1.2e-07) of its own scale. An
    absolute tolerance therefore flags all 330 columns and makes docs/DATA.md
    look wrong when it is right. Columns are split at --v2_rtol on
    max|a-b| / max|a|, which at the default cleanly separates the ~5e-08 storage
    noise from the regenerated columns, where CTD fractions move by up to 1.0.
    Measured here: 38 columns genuinely change (Volume 15, SecondaryStruct 8,
    SolventAccessibility 15), the same 38 in each of the three splits, which is
    exactly what docs/DATA.md records.
    """
    if args.skip_v2:
        print("    skipped: --skip_v2", flush=True)
        return {"status": "skipped", "reason": "--skip_v2"}
    try:
        v2_path = resolve_table(args.v2_dir / "final_test.csv")
    except FileNotFoundError:
        print(f"    skipped: {args.v2_dir.name}/ absent "
              f"(scripts/regen_ctd_fixed.py produces it)", flush=True)
        return {"status": "skipped",
                "reason": f"{args.v2_dir.name}/ not present; produced by "
                          f"scripts/regen_ctd_fixed.py"}

    test2 = read_table(v2_path)
    assert list(test2.columns) == list(test.columns), "final_v2 columns differ"
    X2 = test2[feats].to_numpy(dtype=np.float64)
    # NaN-aware equality, so a column that is NaN in both copies counts as equal;
    # a NaN difference is a real difference and never float noise.
    same = ((X == X2) | (np.isnan(X) & np.isnan(X2))).all(axis=0)
    maxdiff = np.nan_to_num(np.max(np.abs(X - X2), axis=0), nan=np.inf)
    # Scale each column by its own magnitude so the float32-storage difference
    # (see the docstring) is measured relatively, not counted as a change.
    scale = np.maximum(np.nan_to_num(np.max(np.abs(X), axis=0), nan=0.0), 1e-30)
    reldiff = maxdiff / scale
    exact = [feats[j] for j in range(len(feats)) if not same[j]]
    genuine = [c for c in exact if reldiff[feats.index(c)] > args.v2_rtol]
    noise = [c for c in exact if c not in genuine]

    rows = []
    for act in ACTIVITIES:
        y2 = test2[act].to_numpy(dtype=np.float64)
        r2, _ = point_biserial_all(X2, y2)
        a2 = auc_all(X2, y2)
        rows += [dict(descriptor=c, family=fam[c][0], activity=act,
                      point_biserial_v1=pt[act]["r"][j], point_biserial_v2=r2[j],
                      auc_v1=pt[act]["auc"][j], auc_v2=a2[j],
                      sign_agrees=bool(np.sign(pt[act]["r"][j]) == np.sign(r2[j])),
                      is_noise_column=c in noise)
                 for j, c in enumerate(feats) if c in exact]
    v2 = pd.DataFrame(rows).merge(
        tidy[["descriptor", "activity", "q", "significant_bh",
              "pb_ci_lo", "pb_ci_hi"]], on=["descriptor", "activity"], how="left")
    v2.to_csv(OUT_DIR / "ctd_v2_sensitivity.csv", index=False)

    real = v2[~v2.is_noise_column]
    flips = real[~real.sign_agrees]
    flips_sig = flips[flips.significant_bh]
    flips_ci = flips_sig[(flips_sig.pb_ci_lo > 0) | (flips_sig.pb_ci_hi < 0)]
    print(f"    {len(exact)} columns differ at all; {len(noise)} by float32 "
          f"storage noise (relative <= {args.v2_rtol:g}); {len(genuine)} "
          f"genuinely regenerated (docs/DATA.md documents 38: "
          f"{len(genuine) == 38})")
    print(f"    {len(flips)} sign flips over {len(real)} cells, {len(flips_sig)} "
          f"BH-significant, {len(flips_ci)} with a v1 interval excluding zero",
          flush=True)
    return {
        "status": "complete",
        "columns_differing_exact": len(exact),
        "columns_float_noise_only": noise,
        "float_noise_relative_tolerance": args.v2_rtol,
        "columns_genuinely_regenerated": len(genuine),
        "matches_documented_38": bool(len(genuine) == 38),
        "cells_on_regenerated_columns": int(len(real)),
        "sign_flips": int(len(flips)),
        "sign_flips_bh_significant": int(len(flips_sig)),
        "sign_flips_bh_significant_ci_excludes_zero": int(len(flips_ci)),
        "max_abs_r_among_flipping_cells":
            float(flips.point_biserial_v1.abs().max()) if len(flips) else None,
    }


def interpretation(row):
    """
    Plain-language direction sentence for one cell. 'Higher'/'Lower' is read off
    the point-biserial, the mean-based statistic; where the rank-based direction
    disagrees the row carries signs_agree = False and the sentence must not be
    quoted on its own.
    """
    sig = "" if row.significant_bh else "  [NOT significant at BH q<0.05]"
    agree = ("" if row.sign_agrees_with_ref
             else "  [SIGN DISAGREES with reference folds]")
    return (f"{'Higher' if row.point_biserial > 0 else 'Lower'} {row.descriptor} "
            f"is associated with {row.activity} activity "
            f"(r={row.point_biserial:+.3f} [{row.pb_ci_lo:+.3f}, {row.pb_ci_hi:+.3f}], "
            f"AUC={row.auc:.3f} [{row.auc_ci_lo:.3f}, {row.auc_ci_hi:.3f}], "
            f"q={row.q:.3g}){sig}{agree}")


def _repo_rel(path):
    """Repo-relative form of a path, so no absolute path reaches the artefacts."""
    p = pathlib.Path(path)
    for candidate in (p, p.resolve()):
        try:
            return str(candidate.relative_to(REPO_ROOT))
        except ValueError:
            continue
    return str(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20263130,
                    help="Seed for the shared bootstrap resampler (not a model "
                         "seed). The default is what the published run used.")
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="Benjamini-Hochberg FDR level, applied jointly over all "
                         "330 x 4 tests.")
    ap.add_argument("--data_dir", type=pathlib.Path, default=DATA)
    ap.add_argument("--v2_dir", type=pathlib.Path, default=DATA_V2,
                    help="Corrected-CTD matrices from scripts/regen_ctd_fixed.py; "
                         "the sensitivity arm is skipped if absent.")
    ap.add_argument("--skip_v2", action="store_true",
                    help="Skip the corrected-CTD arm even if the matrices exist.")
    ap.add_argument("--v2_rtol", type=float, default=1e-5,
                    help="A column counts as regenerated when max|a-b| / max|a| "
                         "exceeds this. Relative, because data/final/ is stored "
                         "float32 and final_v2 float64, so every column differs "
                         "by about 1.2e-07 of its scale on a round trip.")
    ap.add_argument("--n_crosscheck", type=int, default=12,
                    help="Columns to verify against scipy/sklearn; 0 disables.")
    ap.add_argument("--no_verify_checksums", action="store_true",
                    help="Skip the SHA-256 check (shape and label counts are "
                         "still verified).")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1] loading and verifying the feature matrices", flush=True)
    test, ref, feats, prov = load_splits(args.data_dir,
                                         not args.no_verify_checksums)
    fam = {c: family_of(c) for c in feats}
    fam_counts = pd.Series([fam[c][0] for c in feats]).value_counts().to_dict()
    assert sum(fam_counts.values()) == N_FEATURES
    assert fam_counts["PhysChem"] == 10 and fam_counts["CTD"] == 147
    X = test[feats].to_numpy(dtype=np.float64)
    Xref = ref[feats].to_numpy(dtype=np.float64)
    n, n_ref = X.shape[0], len(ref)
    const_cols = [feats[j] for j in np.flatnonzero(X.std(axis=0) == 0)]
    print(f"    reference split {len(ref):,} rows; families {fam_counts}; "
          f"constant columns in test {len(const_cols)} {const_cols}", flush=True)

    print("[2] point estimates on the test fold and on the reference folds",
          flush=True)
    pt = {}
    for act in ACTIVITIES:
        y, yr = (test[act].to_numpy(dtype=np.float64),
                 ref[act].to_numpy(dtype=np.float64))
        r, p = point_biserial_all(X, y)
        rr, _ = point_biserial_all(Xref, yr)
        pt[act] = dict(r=r, p=p, auc=auc_all(X, y), r_ref=rr,
                       auc_ref=auc_all(Xref, yr), n_pos=int(y.sum()),
                       n_neg=int(len(y) - y.sum()), n_pos_ref=int(yr.sum()),
                       n_neg_ref=int(len(yr) - yr.sum()))
        print(f"    {act:<16} n_pos={pt[act]['n_pos']:>5}  "
              f"max|r|={np.nanmax(np.abs(r)):.4f}  AUC in "
              f"[{np.nanmin(pt[act]['auc']):.3f}, {np.nanmax(pt[act]['auc']):.3f}]",
              flush=True)
    del Xref, ref         # not needed again, and the AUC bootstrap wants the RAM

    chk = (crosscheck(X, test, pt, args.n_crosscheck)
           if args.n_crosscheck > 0 else None)
    if chk:
        print(f"[3] cross-check on {chk['n_columns']} random columns: max|delta| "
              f"vs scipy {chk['max_abs_delta_point_biserial']:.1e}, vs sklearn "
              f"{chk['max_abs_delta_auc']:.1e}", flush=True)

    n_tests = N_FEATURES * len(ACTIVITIES)
    pflat = np.concatenate([pt[a]["p"] for a in ACTIVITIES])
    finite = np.isfinite(pflat)
    qflat = np.full_like(pflat, np.nan)
    qflat[finite] = benjamini_hochberg(pflat[finite])
    bh = check_bh(pflat[finite], qflat[finite], args.alpha)
    for k, act in enumerate(ACTIVITIES):
        pt[act]["q"] = qflat[k * N_FEATURES:(k + 1) * N_FEATURES]
    print(f"[4] Benjamini-Hochberg jointly over {int(finite.sum())}/{n_tests} "
          f"defined tests: {int(np.nansum(qflat < args.alpha))} at q < "
          f"{args.alpha}; {bh['note']}", flush=True)

    print(f"[5] bootstrap: {args.n_bootstraps} resamples, seed {args.seed}, "
          f"shared across all {n_tests} cells (paired)", flush=True)
    tb = time.time()
    W = make_weights(n, args.n_bootstraps, args.seed)
    xs = X.std(axis=0)
    Xz = (X - X.mean(axis=0)) / np.where(xs > 0, xs, 1.0)
    for act in ACTIVITIES:
        rb = boot_r(Xz, test[act].to_numpy(dtype=np.float64), W)
        pt[act]["r_lo"], pt[act]["r_hi"] = np.percentile(rb, [2.5, 97.5], axis=0)
    print(f"    point-biserial intervals in {time.time() - tb:.1f}s", flush=True)
    del Xz

    tb = time.time()
    Wt = np.ascontiguousarray(W.T)                     # (n,B) float32
    ymasks = {a: test[a].to_numpy().astype(bool) for a in ACTIVITIES}
    lo = {a: np.full(N_FEATURES, np.nan) for a in ACTIVITIES}
    hi = {a: np.full(N_FEATURES, np.nan) for a in ACTIVITIES}
    for j in range(N_FEATURES):
        gid, n_groups = group_ids(X[:, j])
        bo = boot_auc_column(gid, n_groups, Wt, ymasks)
        for a in ACTIVITIES:
            lo[a][j], hi[a][j] = pct_ci(bo[a])
        if (j + 1) % 50 == 0:
            print(f"      {j + 1}/{N_FEATURES} ({time.time() - tb:.0f}s)", flush=True)
    for a in ACTIVITIES:
        pt[a]["auc_lo"], pt[a]["auc_hi"] = lo[a], hi[a]
    print(f"    AUC intervals in {time.time() - tb:.1f}s", flush=True)
    del W, Wt

    print("[6] assembling the table", flush=True)
    tidy = build_tidy(feats, fam, pt, args.alpha)
    prevalence = add_effect_scales(tidy, pt)
    concordance = add_sign_concordance(tidy)
    prev_ratio = (prevalence["Antibacterial"]["prevalence_factor"]
                  / prevalence["Antiparasitic"]["prevalence_factor"])
    tidy = tidy[REQUIRED_COLS + [c for c in tidy.columns if c not in REQUIRED_COLS]]
    tidy.to_csv(OUT_DIR / "descriptor_direction.csv", index=False)
    cd = tidy[tidy.confident_disagreement].copy()
    cd["abs_r"] = cd.point_biserial.abs()
    cd.sort_values("abs_r", ascending=False).to_csv(
        OUT_DIR / "sign_concordance_disagreements.csv", index=False)
    print(f"    prevalence factor ratio Antibacterial/Antiparasitic "
          f"{prev_ratio:.2f}x, so |r| is not comparable across activities; AUC is")
    print(f"    mean-based and rank-based directions disagree in "
          f"{concordance['n_signs_disagree']}/{concordance['n_cells']} cells, "
          f"{concordance['n_confident_disagreement']} of them confidently",
          flush=True)

    top_rows = []
    for act in ACTIVITIES:
        sub = tidy[tidy.activity == act].copy()
        sub["abs_r"] = sub.point_biserial.abs()
        for k, (_, row) in enumerate(
                sub.sort_values("abs_r", ascending=False).head(20).iterrows(), 1):
            top_rows.append({**row.to_dict(), "rank": k,
                             "interpretation": interpretation(row)})
    top = pd.DataFrame(top_rows)
    top.to_csv(OUT_DIR / "top20_per_activity.csv", index=False)
    # built from row dicts, so the boolean columns arrive as object dtype, and
    # `~` on object dtype is integer inversion rather than logical negation
    concordance["top20_rows_disagreeing"] = int(
        (~top.signs_agree.astype(bool)).sum())
    print(f"[7] top 20 per activity written; rows whose two direction statistics "
          f"disagree: {concordance['top20_rows_disagreeing']}/{len(top)}", flush=True)

    phys = tidy[tidy.descriptor.isin(PHYSCHEM)].copy()
    phys["descriptor"] = pd.Categorical(phys["descriptor"], PHYSCHEM, ordered=True)
    phys.sort_values(["descriptor", "activity"]).to_csv(
        OUT_DIR / "physchem_table.csv", index=False)
    physchem_auc, inconsistent = physchem_direction(tidy)
    print("[8] single-descriptor AUC of the ten physicochemical scalars")
    print("    " + f"{'descriptor':<18}"
          + "".join(f"{a[:13]:>14}" for a in ACTIVITIES) + "   direction")
    for d in PHYSCHEM:
        print("    " + f"{d:<18}"
              + "".join(f"{physchem_auc[d]['auc'][a]:>14.4f}" for a in ACTIVITIES)
              + ("   consistent" if physchem_auc[d]["sign_consistent"]
                 else "   NOT CONSISTENT"))
    print(f"    direction not consistent across all four activities: "
          f"{len(inconsistent)}/{len(PHYSCHEM)} -> {inconsistent}", flush=True)

    revdf = sign_reversals(tidy, feats, fam)
    revdf.to_csv(OUT_DIR / "sign_reversals.csv", index=False)
    n_strict = int(revdf.ci_excludes_zero_both_directions.sum()) if len(revdf) else 0
    phys_strict = sorted(revdf[revdf.ci_excludes_zero_both_directions
                               & (revdf.family == "PhysChem")].descriptor.tolist()
                         ) if len(revdf) else []
    print(f"[9] BH-significant for >=2 activities with mixed sign: {len(revdf)}; "
          f"with both directions' intervals excluding zero: {n_strict} "
          f"(physicochemical members {phys_strict})", flush=True)

    stability = sign_stability(tidy)
    flips = tidy[tidy.significant_bh & ~tidy.sign_agrees_with_ref]
    flips.to_csv(OUT_DIR / "sign_flips_test_vs_reference.csv", index=False)
    print("[10] sign stability against the pooled in-context folds")
    for act in ACTIVITIES:
        v = stability[act]
        print(f"    {act:<16} signs agree {v['n_sign_agree']}/{v['n_defined']} "
              f"({100 * v['frac_sign_agree']:.1f}%), among BH-significant "
              f"{v['n_bh_significant_sign_agree']}/{v['n_bh_significant']}, "
              f"Spearman {v['r_test_vs_ref_spearman']:.4f}")
    print(f"    BH-significant cells flipping sign between splits: {len(flips)}",
          flush=True)

    print("[11] corrected-CTD sensitivity", flush=True)
    ctd_v2 = ctd_v2_sensitivity(args, feats, fam, pt, tidy, test, X)

    summary = summarise(tidy)
    print("[12] summary", flush=True)
    for act in ACTIVITIES:
        v = summary[act]
        print(f"    {act:<16} BH-significant {v['n_bh_significant']:>3}/{N_FEATURES} "
              f"(+{v['n_positive_sig']} / -{v['n_negative_sig']}), strongest |r| "
              f"{v['max_abs_pb_descriptor']} {v['max_abs_pb']:+.3f}, mean AUC "
              f"interval width {v['mean_auc_ci_width']:.4f}")

    n_zero_p = int((tidy.p == 0).sum())
    min_p = float(tidy.p[tidy.p > 0].min())
    ap_, ab_ = (summary["Antiparasitic"]["mean_auc_ci_width"],
                summary["Antibacterial"]["mean_auc_ci_width"])
    (OUT_DIR / "descriptor_direction_summary.json").write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/descriptor_direction.py",
        "feature_matrix": _repo_rel(args.data_dir),
        "inputs_verified_against_checksums": prov,
        "split_used_for_association_statistics":
            f"held-out test fold ({len(test)} peptides)",
        "reference_split": f"both in-context folds pooled ({n_ref} peptides), "
                           f"point estimates only",
        "n_descriptors": N_FEATURES, "activities": ACTIVITIES,
        "antimicrobial_excluded": "yes -- it is the OR of the other four",
        "statistic_point_biserial":
            "Pearson r between descriptor and 0/1 label; two-sided p from "
            "t=r*sqrt((n-2)/(1-r^2)), df=n-2; identical to "
            "scipy.stats.pointbiserialr, cross-checked at run time",
        "statistic_auc":
            "single-descriptor ROC AUC, tie-corrected mid-rank Mann-Whitney form, "
            "REPORTED AS-IS and NOT folded to max(auc,1-auc), so AUC<0.5 means "
            "negatively associated; cross-checked against sklearn.roc_auc_score",
        "multiple_testing_correction":
            f"Benjamini-Hochberg FDR jointly over all {N_FEATURES}x"
            f"{len(ACTIVITIES)}={n_tests} tests at alpha={args.alpha}",
        "benjamini_hochberg_implementation": bh,
        "crosscheck": chk,
        "bootstrap": {
            "n_resamples": args.n_bootstraps, "seed": args.seed,
            "type": "nonparametric over test peptides", "interval": "95% percentile",
            "paired": "YES -- one multiplicity matrix is shared by every descriptor "
                      "and every activity, so every between-cell comparison is "
                      "paired on the same resampled peptides"},
        "n_tests": n_tests,
        "n_bh_significant_total": int(tidy.significant_bh.sum()),
        "per_activity": summary,
        "prevalence_attenuation": prevalence,
        "prevalence_factor_ratio_antibacterial_over_antiparasitic": float(prev_ratio),
        "point_biserial_comparable_across_activities": False,
        "auc_comparable_across_activities": True,
        "physchem_auc_across_activities": physchem_auc,
        "physchem_direction_inconsistent_across_activities": inconsistent,
        "sign_concordance_point_biserial_vs_auc": concordance,
        "sign_stability_test_vs_reference": stability,
        "n_bh_significant_sign_flips_vs_reference": int(len(flips)),
        "sign_reversal_between_activities": {
            "n_descriptors_mixed_sign_among_bh_significant": int(len(revdf)),
            "n_with_both_directions_ci_excluding_zero": n_strict,
            "physchem_members_strict": phys_strict},
        "ctd_v2_sensitivity": ctd_v2,
        "constant_columns_test": const_cols,
        "result_csv_required_column_order": REQUIRED_COLS,
        "p_value_underflow_note":
            f"{n_zero_p} of {len(tidy)} p values are stored as exactly 0.0. They "
            f"are not zero: scipy.stats.t.sf underflows the IEEE-754 double floor "
            f"for |t| this large. Read them as p < ~1e-308; the smallest "
            f"representable nonzero p here is {min_p:.3g}. The same applies to the "
            f"q values derived from them.",
        "caveat_antiparasitic":
            f"Antiparasitic has {summary['Antiparasitic']['n_pos']} test positives. "
            f"Its mean bootstrap AUC interval is {ap_:.3f} wide against {ab_:.3f} "
            f"for Antibacterial ({ap_ / ab_:.1f}x). Its individual descriptor "
            f"rankings should not be read as biology.",
        "caveat_length":
            "Univariate and not adjusted for peptide length, which is itself the "
            "most extreme single descriptor here, so an association may partly "
            "restate the length difference between actives and inactives in this "
            "benchmark.",
    }, indent=2, default=float))
    print(f"\nDone in {time.time() - t0:.1f}s. Saved -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    with RunLogger(script_name="descriptor_direction.py",
                   log_dir=REPO_ROOT / "logs", sample_interval_s=30.0,
                   extra_meta={"argv": sys.argv}):
        main()
