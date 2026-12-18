"""
Homology-band stratification of the predefined test split, under both protocols.

An earlier version of this table mixed two populations. Its band sizes (3,708
peptides below 30% identity, 5,342 at >=90%, summing to the whole 16,489-peptide
held-out fold) were counted over that full fold, while its margins were computed
only on the 5,495 test peptides for which reproduced ESCAPE predictions exist —
so 3,708 could not sit inside 5,495. This script rebuilds the table with BOTH
counts per band, and produces the matched-protocol version of the same table
from the same bands and the same paired peptides.

Manuscript elements backed:
  --protocol full     main text, "Homology stratification of the predefined test
                      split": fold and paired counts per band, the number of
                      labels macro-averaged, the paired BR / LP / PCC margins
                      with 95% bootstrap intervals.
  --protocol matched  supplementary, "Homology stratification under the matched
                      protocol": same bands and peptides, in-context set cut to
                      one fold per model; ESCAPE absolutes and the deltas, with
                      "ns" marking an interval that includes zero.

Band definition — UNCHANGED from scripts/homology_analysis.py. Each test peptide
carries the maximum MMseqs2 identity (fident, -s 7.5, -e 10000, --max-seqs 4000,
--alignment-mode 3) it achieves against any in-context peptide (fold1 + fold2),
over hits filtered to query coverage qcov >= 0.5, or 0.0 if no hit survives that
filter. That column is read from results/analysis_v2/homology/test_max_identity.csv,
so MMseqs2 is not needed to run this script. Bands are pandas.cut(right=False),
i.e. LEFT-CLOSED and RIGHT-OPEN: [0,.30) [.30,.50) [.50,.70) [.70,.90) [.90,1].
The ONLY change from the six-bin scheme stored in that file is that 30-40% and
40-50% are merged, because the published table has five bands; the merge is
verified peptide by peptide against the stored stratum before anything is scored.

Protocols:
  full     one model per seed fitted on fold1 + fold2 (65,870 in-context rows),
           from data/preds_prob/<t>/<t>_seed<s>.npy
  matched  the fold-matched ensemble (P_fold1 + P_fold2) / 2, each arm fitted on
           a single fold (32,948 and 32,922 rows), mirroring how the baseline
           averages its two released checkpoints, from
           results/analysis_v2/fold_matched/preds/<t>_ensemble_seed<s>.npy

Macro-average rule: within a band the macro average covers only labels with at
least five positives IN THAT BAND on the paired subset, and the number of such
labels is reported next to the margin. Two robustness label sets ride along in
the long-format output: "fixed3" (Antibacterial, Antifungal, Antiviral, the three
adequately powered in every band) and "all5". The published tables use "adaptive".

Scoring conventions — everything is post-hoc re-scoring of cached probabilities:
  * Metrics on the 0-100 scale, as the manuscript prints them.
  * The headline band score and margin are the AP of the SEED-AVERAGED
    probability matrix, because the ESCAPE arm is itself a two-checkpoint
    ensemble and the comparison must be ensemble against ensemble. Columns
    suffixed _seedmean / _seedsd instead score each seed and then average the
    metric. The two conventions do not agree; both are written out.
  * Bootstrap: percentile 95% intervals from resampling peptides WITHIN each
    band (the bands are disjoint), RandomState(--seed). The same resample
    indices are reused for the ESCAPE arm, every transform, both protocols and
    every label set, so each margin in a band is PAIRED and the shared test-set
    sampling variance cancels. The indices are drawn before any arm is scored,
    so one protocol's numbers do not depend on whether the other was requested.
  * fast_ap returns 0.5 for a degenerate column. In the sparsest bands a few
    resamples lose every Antiparasitic positive, which forces the paired delta
    to zero there rather than making it missing; the count is reported per band.

Scope and limits: ECC has no fold-matched run, so the table covers BR, LP, PCC.
Full-fold absolute scores are a reference only — ESCAPE has no predictions
outside the 5,495 paired peptides, so every margin is a paired-subset quantity.
Homology is controlled by stratifying the predefined split, not by holding out
whole identity clusters. Nothing is refitted and no GPU is used.

Reads data/final/final_test.csv (or .parquet), data/preds_prob/ (full protocol),
results/analysis_v2/fold_matched/preds/ (matched protocol),
results/analysis_v2/escape_repro/escape_test_subset_preds.npz and
results/analysis_v2/homology/test_max_identity.csv; plus, where present,
homology/stratified_ap.csv and fold_matched/fold_matched_vs_escape.csv, which
are used only for cross-checks.

Writes to results/analysis_v2/homology_bands/ — creates new files, overwrites
nothing else.

Usage:
    python scripts/homology_bands_rebuild.py
    python scripts/homology_bands_rebuild.py --protocol matched
    python scripts/homology_bands_rebuild.py --n_bootstraps 5000 --seed 7
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table
from src.data.preds_cache import SEEDS, load_test_probs
from src.utils import RunLogger
from src.utils.metrics import fast_ap

DATA_DIR = REPO_ROOT / "data" / "final"
HOMOLOGY_DIR = REPO_ROOT / "results" / "analysis_v2" / "homology"
FOLD_MATCHED_DIR = REPO_ROOT / "results" / "analysis_v2" / "fold_matched"
ESCAPE_DIR = REPO_ROOT / "results" / "analysis_v2" / "escape_repro"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "homology_bands"

# ECC has no fold-matched run, so it cannot appear in the matched table; these
# are the three transforms the published tables report.
TRANSFORMS = ["BR", "LP", "PCC"]

BAND_EDGES = [0.0, 0.30, 0.50, 0.70, 0.90, 1.0001]
BANDS = ["<30%", "30-50%", "50-70%", "70-90%", ">=90%"]
POOLED = "All"
STORED_TO_BAND = {"<30%": "<30%", "30-40%": "30-50%", "40-50%": "30-50%",
                  "50-70%": "50-70%", "70-90%": "70-90%", ">=90%": ">=90%"}

MIN_POS_IN_BAND = 5
FIXED_LABEL_SET = ["Antibacterial", "Antifungal", "Antiviral"]
LABEL_SETS = ["adaptive", "fixed3", "all5"]
PP = 100.0

# Split sizes and per-label test positives as reported in the manuscript.
# Asserted rather than assumed: a changed split would otherwise be invisible.
N_TEST_EXPECTED = 16489
N_PAIRED_EXPECTED = 5495
EXPECTED_TEST_POSITIVES = {"Antibacterial": 3187, "Antifungal": 1316,
                           "Antiviral": 946, "Antiparasitic": 77,
                           "Antimicrobial": 4235}

# Margins in points exactly as printed in the two manuscript tables, as a
# regression check that this rebuild still reproduces them. BR / LP / PCC, on
# the adaptive label set, which is the set both tables use.
PUBLISHED_MARGINS = {
    "full": {"<30%": (9.65, 11.22, 10.04), "30-50%": (18.82, 18.21, 18.82),
             "50-70%": (13.75, 13.78, 13.16), "70-90%": (4.70, 8.14, 5.73),
             ">=90%": (3.82, 3.24, 4.14), "All": (5.57, 6.08, 6.01)},
    "matched": {"<30%": (6.84, 8.26, 7.08), "30-50%": (18.64, 17.38, 16.89),
                "50-70%": (11.43, 10.69, 10.94), "70-90%": (0.81, 3.64, 2.52),
                ">=90%": (1.57, 1.93, 1.63), "All": (2.86, 3.69, 3.26)},
}
# ESCAPE absolutes from the supplementary matched-protocol table. The ESCAPE arm
# does not depend on the protocol, so these also check a full-protocol run.
PUBLISHED_ESCAPE = {"<30%": 67.40, "30-50%": 53.07, "50-70%": 63.00,
                    "70-90%": 70.61, ">=90%": 79.57, "All": 72.18}
# Tolerance for a check against an artefact read at full precision, as opposed
# to against a value transcribed into the manuscript at two decimals.
ARTEFACT_TOL = 0.02


# ── loading: every alignment assumption is verified before anything is scored ──
def load_test_split():
    """Test-split hashes and label matrix, with the published counts verified."""
    te = read_table(DATA_DIR / "final_test.csv", columns=["Hash"] + list(LABEL_COLS))
    te["Hash"] = te["Hash"].astype(str)
    assert len(te) == N_TEST_EXPECTED, f"test split has {len(te)} rows"
    Y = te[list(LABEL_COLS)].values.astype(np.int32)
    got = dict(zip(LABEL_COLS, Y.sum(0).tolist()))
    assert got == EXPECTED_TEST_POSITIVES, f"test positives {got} differ from published"
    print(f"  final_test rows {len(te):,}; positives per label {got}")
    return te["Hash"].values, Y


def load_escape(hashes, Y_full):
    """
    Reproduced ESCAPE probabilities and the positional index of their peptides.

    Returns (sel, probs), sel mapping each ESCAPE row to its test-split row.
    Three things are checked before that join is used: every ESCAPE hash is
    present and unique in the test split, the npz label order is the canonical
    one, and the ground truth carried in the npz is bit-identical to the
    test-split labels pulled through sel.
    """
    z = np.load(ESCAPE_DIR / "escape_test_subset_preds.npz", allow_pickle=True)
    e_hash = z["hashes"].astype(str)
    e_labels = [str(x) for x in z["labels"]]
    e_prob = np.asarray(z["ensemble"], dtype=np.float64)
    e_true = np.asarray(z["y_true"], dtype=np.int32)
    assert len(e_hash) == N_PAIRED_EXPECTED, f"{len(e_hash)} ESCAPE rows"
    assert e_labels == list(LABEL_COLS), f"ESCAPE label order {e_labels}"

    pos_of = {h: i for i, h in enumerate(hashes)}
    assert len(pos_of) == len(hashes), "duplicate Hash in the test split"
    missing = [h for h in e_hash if h not in pos_of]
    assert not missing, f"{len(missing)} ESCAPE hashes absent from the test split"
    sel = np.array([pos_of[h] for h in e_hash])
    assert (hashes[sel] == e_hash).all()
    assert np.array_equal(Y_full[sel], e_true), \
        "ground truth disagrees between the test split and the ESCAPE npz"
    print(f"  ESCAPE subset {len(e_hash):,} peptides; hash join and label order OK, "
          f"ground truth bit-identical ({len(e_hash)} x {len(LABEL_COLS)} cells)")
    return sel, e_prob


def load_bands(hashes):
    """
    Per-peptide max identity and its five-band assignment.

    The five-band assignment is checked peptide by peptide against the six-band
    stratum stored by scripts/homology_analysis.py with 30-40% and 40-50%
    merged, so the merge is the only difference between the two schemes.
    """
    hb = pd.read_csv(HOMOLOGY_DIR / "test_max_identity.csv")
    hb["Hash"] = hb["Hash"].astype(str)
    assert len(hb) == len(hashes), f"test_max_identity.csv has {len(hb)} rows"
    ident = hb.set_index("Hash")["max_identity"].reindex(hashes)
    assert ident.notna().all(), "a test peptide has no cached max_identity"
    ident = ident.values.astype(np.float64)

    band = pd.cut(ident, bins=BAND_EDGES, labels=BANDS,
                  right=False, include_lowest=True).astype(str)
    stored = hb.set_index("Hash")["stratum"].reindex(hashes).values
    assert (band == np.array([STORED_TO_BAND[s] for s in stored])).all(), \
        "the five-band recomputation disagrees with merging the stored six strata"
    print("  band check: five bins from max_identity reproduce the stored six "
          "strata with 30-40% U 40-50% merged, peptide for peptide")
    return ident, band


def load_matched_probs(transforms, seeds, n_rows):
    """
    Fold-matched ensemble probabilities, (P_fold1 + P_fold2) / 2, one per seed.

    Written by scripts/fold_matched_protocol.py. The SHA-256 that script stored
    over the float32 view of each matrix is re-verified here, as its own
    load_saved() does, so a corrupt or half-written cache cannot pass silently.
    """
    out = {}
    for t in transforms:
        arrs = []
        for s in seeds:
            path = FOLD_MATCHED_DIR / "preds" / f"{t.lower()}_ensemble_seed{s}.npy"
            if not path.exists():
                raise FileNotFoundError(
                    f"No fold-matched predictions at {path}. Run `python "
                    f"scripts/fold_matched_protocol.py --strategies "
                    f"{' '.join(transforms)}` first, or pass --protocol full.")
            d = np.load(path, allow_pickle=True).item()
            assert d["strategy"] == t and int(d["seed"]) == s and d["arm"] == "ensemble", \
                f"{path.name} does not hold the {t} seed {s} ensemble arm"
            assert list(d["label_cols"]) == list(LABEL_COLS), \
                f"label order mismatch in {path.name}"
            P = np.asarray(d["test_probs"], dtype=np.float64)
            assert P.shape == (n_rows, len(LABEL_COLS)), f"{path.name} shape {P.shape}"
            if "sha256" in d:
                digest = hashlib.sha256(
                    np.ascontiguousarray(P, dtype=np.float32).tobytes()).hexdigest()
                assert digest == d["sha256"], (
                    f"SHA-256 mismatch for {path.name}: stored {d['sha256'][:12]}, "
                    f"recomputed {digest[:12]}. The cache may be corrupt.")
            arrs.append(P)
        out[t] = arrs
    print(f"  fold-matched cache: arm='ensemble', {len(transforms)} transforms x "
          f"{len(seeds)} seeds, SHA-256 re-verified")
    return out


def verify_positional_alignment(Y_full, probs, tag, min_stored, max_permuted):
    """
    Control for the POSITIONAL row alignment of a prediction matrix.

    The .npy matrices carry no row keys: their alignment to the test split is
    positional. A correctly aligned matrix must score far above chance against
    the test labels and must collapse to roughly the label prevalence under a
    row permutation. RandomState(0) is the only randomness here besides the
    bootstrap. The thresholds are loose sanity bounds, not tuned quantities.
    """
    n_lab = Y_full.shape[1]
    perm = np.random.RandomState(0).permutation(len(Y_full))
    stored = float(np.mean([fast_ap(Y_full[:, j], probs[:, j]) for j in range(n_lab)]))
    permuted = float(np.mean([fast_ap(Y_full[:, j], probs[perm, j]) for j in range(n_lab)]))
    prevalence = float(Y_full.mean(0).mean())
    print(f"  alignment control, {tag}: mAP-{n_lab} as stored {stored * PP:.2f}, "
          f"rows permuted {permuted * PP:.2f}, prevalence {prevalence * PP:.2f}")
    assert stored > min_stored and permuted < max_permuted, \
        f"positional alignment of {tag} looks wrong"
    return {"arm": tag, "map_as_stored": stored * PP,
            "map_row_permuted": permuted * PP, "mean_label_prevalence": prevalence * PP}


# ── scoring ───────────────────────────────────────────────────────────────────
def ap_over_resamples(y, score, idx_mat):
    """AP of one label on each bootstrap resample; idx_mat is (n_bootstraps, n)."""
    return np.array([fast_ap(y[i], score[i]) for i in idx_mat])


def band_label_set(Y, mask):
    """Labels with at least MIN_POS_IN_BAND positives inside the masked rows."""
    return [lab for j, lab in enumerate(LABEL_COLS)
            if Y[mask, j].sum() >= MIN_POS_IN_BAND]


def band_counts_table(band_full, band_sub, Y_full, Y_sub):
    """Full-fold and paired-subset population of every band — the correction."""
    n_full, n_sub = len(Y_full), len(Y_sub)
    rows = []
    for b in BANDS:
        mf, ms = band_full == b, band_sub == b
        row = {"band": b,
               "n_full_fold": int(mf.sum()),
               "pct_full_fold": round(100.0 * mf.sum() / n_full, 2),
               "n_paired_subset": int(ms.sum()),
               "pct_paired_subset": round(100.0 * ms.sum() / n_sub, 2),
               "subset_coverage_pct": round(100.0 * ms.sum() / max(int(mf.sum()), 1), 2)}
        for j, lab in enumerate(LABEL_COLS):
            row[f"npos_full_{lab}"] = int(Y_full[mf, j].sum())
        for j, lab in enumerate(LABEL_COLS):
            row[f"npos_subset_{lab}"] = int(Y_sub[ms, j].sum())
        rows.append(row)
    counts = pd.DataFrame(rows)
    assert counts.n_full_fold.sum() == n_full, "bands do not sum to the test split"
    assert counts.n_paired_subset.sum() == n_sub, "bands do not sum to the subset"
    return counts


def score_bands(Y_full, Y_sub, band_full, band_sub, e_prob, probs_full_fold,
                probs_sub, probs_sub_seed, probs_full_seed, protocols,
                transforms, seeds, n_bootstraps, boot_seed):
    """
    Per-band absolute scores and paired margins, for every label set.

    One bootstrap index matrix is drawn per band BEFORE any arm is scored and is
    then handed to every arm, so the ESCAPE arm, each transform, each protocol
    and each label set all see identical resamples and every delta is paired.
    The pooled "All" row runs through the same code path with the mask set to
    every row; its adaptive label set is all five labels, each having well over
    MIN_POS_IN_BAND positives in the paired subset.

    Returns (long DataFrame, paired label sets, full-fold label sets, notes).
    """
    rows, degenerate, labels_used, labels_used_full = [], [], {}, {}

    for b in BANDS + [POOLED]:
        if b == POOLED:
            ms, mf = np.arange(len(Y_sub)), np.arange(len(Y_full))
        else:
            ms, mf = np.where(band_sub == b)[0], np.where(band_full == b)[0]
        n_b = len(ms)
        Yb, Ybf = Y_sub[ms], Y_full[mf]
        labels_used[b] = band_label_set(Y_sub, ms)
        labels_used_full[b] = band_label_set(Y_full, mf)

        rng = np.random.RandomState(boot_seed)
        idx_mat = rng.randint(0, n_b, size=(n_bootstraps, n_b))

        # How often does a resample lose every positive of a label? fast_ap then
        # returns 0.5 for BOTH arms, so the paired delta is forced to 0 rather
        # than dropped. Reported: it widens the interval for the sparse labels.
        for j, lab in enumerate(LABEL_COLS):
            if Yb[:, j].sum() == 0:
                continue
            n_degen = int((Yb[idx_mat, j].sum(1) == 0).sum())
            if n_degen:
                degenerate.append(
                    f"{b}/{lab}: {n_degen}/{n_bootstraps} resamples contain 0 "
                    f"positives (AP falls back to 0.5 for both arms, so the paired "
                    f"delta is 0 there); n_pos in band = {int(Yb[:, j].sum())}")

        # Per-label AP, point estimate and bootstrap vector, for every arm.
        arms = {("escape", "ESCAPE"): e_prob}
        for proto in protocols:
            for t in transforms:
                arms[(proto, t)] = probs_sub[(proto, t)]
        ap_point, ap_boot = {}, {}
        for key, P in arms.items():
            Pb = P[ms]
            for j, lab in enumerate(LABEL_COLS):
                ap_point[(key, lab)] = fast_ap(Yb[:, j], Pb[:, j])
                ap_boot[(key, lab)] = ap_over_resamples(Yb[:, j], Pb[:, j], idx_mat)

        # Absolute APs on the full-fold band, and per-seed APs on both row sets.
        # Paired quantities index the (n_paired, L) matrices with ms; full-fold
        # quantities index the (n_test, L) matrices with mf.
        ap_point_seed, ap_full_fold, ap_full_fold_seed = {}, {}, {}
        for proto in protocols:
            for t in transforms:
                Pf = probs_full_fold[(proto, t)][mf]
                for j, lab in enumerate(LABEL_COLS):
                    ap_full_fold[(proto, t, lab)] = fast_ap(Ybf[:, j], Pf[:, j])
                for s in seeds:
                    Ps = probs_sub_seed[(proto, t, s)][ms]
                    Pfs = probs_full_seed[(proto, t, s)][mf]
                    for j, lab in enumerate(LABEL_COLS):
                        ap_point_seed[(proto, t, s, lab)] = fast_ap(Yb[:, j], Ps[:, j])
                        ap_full_fold_seed[(proto, t, s, lab)] = fast_ap(Ybf[:, j], Pfs[:, j])

        for set_name in LABEL_SETS:
            lab_set = {"adaptive": labels_used[b], "fixed3": FIXED_LABEL_SET,
                       "all5": list(LABEL_COLS)}[set_name]
            if not lab_set:
                continue
            esc_pt = float(np.mean([ap_point[(("escape", "ESCAPE"), l)] for l in lab_set]))
            esc_bv = np.mean([ap_boot[(("escape", "ESCAPE"), l)] for l in lab_set], axis=0)
            for proto in protocols:
                for t in transforms:
                    our_pt = float(np.mean([ap_point[((proto, t), l)] for l in lab_set]))
                    our_bv = np.mean([ap_boot[((proto, t), l)] for l in lab_set], axis=0)
                    lo, hi = np.percentile(our_bv - esc_bv, [2.5, 97.5])
                    per_seed = [float(np.mean([ap_point_seed[(proto, t, s, l)]
                                               for l in lab_set])) for s in seeds]
                    per_seed_delta = [v - esc_pt for v in per_seed]
                    ff = float(np.mean([ap_full_fold[(proto, t, l)] for l in lab_set]))
                    ff_seed = [float(np.mean([ap_full_fold_seed[(proto, t, s, l)]
                                              for l in lab_set])) for s in seeds]
                    rec = {
                        "band": b, "label_set": set_name, "n_labels": len(lab_set),
                        "labels": "|".join(lab_set), "protocol": proto, "transform": t,
                        "n_full_fold": int(len(mf)), "n_paired_subset": int(n_b),
                        "escape_mAP_subset": round(esc_pt * PP, 3),
                        "ours_mAP_subset": round(our_pt * PP, 3),
                        "ours_mAP_subset_seedmean": round(float(np.mean(per_seed)) * PP, 3),
                        "ours_mAP_subset_seedsd": round(float(np.std(per_seed, ddof=1)) * PP, 3),
                        "ours_mAP_full_fold": round(ff * PP, 3),
                        "ours_mAP_full_fold_seedmean": round(float(np.mean(ff_seed)) * PP, 3),
                        "ours_mAP_full_fold_seedsd": round(float(np.std(ff_seed, ddof=1)) * PP, 3),
                        "margin": round((our_pt - esc_pt) * PP, 3),
                        "ci_lo": round(float(lo) * PP, 3),
                        "ci_hi": round(float(hi) * PP, 3),
                        "significant": bool(lo > 0 or hi < 0),
                        "margin_seedmean": round(float(np.mean(per_seed_delta)) * PP, 3),
                        "margin_seedsd": round(float(np.std(per_seed_delta, ddof=1)) * PP, 3),
                    }
                    for s, d in zip(seeds, per_seed_delta):
                        rec[f"margin_seed{s}"] = round(d * PP, 3)
                    rows.append(rec)
        print(f"  band {b:8s} scored (paired n={n_b:5d}, fold n={len(mf):5d})")

    return pd.DataFrame(rows), labels_used, labels_used_full, degenerate


# ── cross-checks, against the manuscript and against this repo's own artefacts ─
def crosscheck_published(res, protocols, transforms, tol):
    """Margins and ESCAPE absolutes against the values printed in the manuscript."""
    checks = []
    for proto in protocols:
        for band, published in PUBLISHED_MARGINS[proto].items():
            for t, v in zip(["BR", "LP", "PCC"], published):
                sub = res[(res.band == band) & (res.label_set == "adaptive")
                          & (res.protocol == proto) & (res["transform"] == t)]
                if t not in transforms or not len(sub):
                    continue
                got = float(sub["margin"].iloc[0])
                checks.append({"check": f"margin {band}/{t} ({proto}) vs published table",
                               "reference": v, "recomputed": got,
                               "agrees": bool(abs(got - v) < tol), "kind": "check"})
    for band, v in PUBLISHED_ESCAPE.items():
        sub = res[(res.band == band) & (res.label_set == "adaptive")
                  & (res.protocol == protocols[0])]
        if not len(sub):
            continue
        got = float(sub["escape_mAP_subset"].iloc[0])
        checks.append({"check": f"ESCAPE mAP {band} vs published table",
                       "reference": v, "recomputed": got,
                       "agrees": bool(abs(got - v) < tol), "kind": "check"})
    return checks


def crosscheck_stratified_ap(res, transforms):
    """
    Full-fold band mAP-5 against results/analysis_v2/homology/stratified_ap.csv.

    That file averages the per-seed AP over seeds before the macro average, so
    it must be compared with the _seedmean column rather than with the AP of the
    seed-averaged probability matrix. Its 30-40% and 40-50% strata have no
    counterpart here, having been merged. The "same cell" rows are
    informational: they quantify how far the two seed conventions sit apart.
    """
    path = HOMOLOGY_DIR / "stratified_ap.csv"
    if not path.exists():
        print(f"  (skipped: {path.relative_to(REPO_ROOT)} not present)")
        return []
    ref = pd.read_csv(path)
    checks = []
    for band, stratum in [("<30%", "<30%"), ("50-70%", "50-70%"), ("70-90%", "70-90%"),
                          (">=90%", ">=90%"), (POOLED, "ALL")]:
        for t in transforms:
            m = ref[(ref.stratum == stratum) & (ref.Strategy == t)]
            r_ = res[(res.band == band) & (res.label_set == "all5")
                     & (res.protocol == "full") & (res["transform"] == t)]
            if not len(m) or not len(r_):
                continue
            v = round(float(m["mAP5"].iloc[0]) * PP, 3)
            seedmean = float(r_["ours_mAP_full_fold_seedmean"].iloc[0])
            probavg = float(r_["ours_mAP_full_fold"].iloc[0])
            checks.append({"check": f"full-fold mAP-5 {band} {t} vs stratified_ap.csv "
                                    f"(mean-over-seeds convention)",
                           "reference": v, "recomputed": seedmean,
                           "agrees": bool(abs(seedmean - v) < ARTEFACT_TOL),
                           "kind": "check"})
            checks.append({"check": "  ... same cell, AP of the seed-AVERAGED "
                                    "probabilities (table convention)",
                           "reference": v, "recomputed": probavg,
                           "agrees": bool(abs(probavg - v) < ARTEFACT_TOL),
                           "kind": "informational (expected to differ)"})
    return checks


def crosscheck_fold_matched(res, transforms):
    """Pooled matched-protocol mAP-5 margin against fold_matched_vs_escape.csv."""
    path = FOLD_MATCHED_DIR / "fold_matched_vs_escape.csv"
    if not path.exists():
        print(f"  (skipped: {path.relative_to(REPO_ROOT)} not present)")
        return []
    fme = pd.read_csv(path)
    checks = []
    for t in transforms:
        m = fme[(fme.strategy == f"{t} fold-matched") & (fme.label == "mAP-5")]
        r_ = res[(res.band == POOLED) & (res.label_set == "all5")
                 & (res.protocol == "matched") & (res["transform"] == t)]
        if not len(m) or not len(r_):
            continue
        v = round(float(m["delta"].iloc[0]) * PP, 3)
        got = float(r_["margin"].iloc[0])
        checks.append({"check": f"pooled matched mAP-5 margin {t} vs "
                                f"fold_matched_vs_escape.csv",
                       "reference": v, "recomputed": got,
                       "agrees": bool(abs(got - v) < 0.05), "kind": "check"})
    return checks


def band_gradient(res, protocols, transforms):
    """Is the margin monotone in sequence identity? Reported, not assumed."""
    grad = {}
    for ls in ("adaptive", "fixed3"):
        for proto in protocols:
            for t in transforms:
                seq = [float(res[(res.band == b) & (res.label_set == ls)
                                 & (res.protocol == proto)
                                 & (res["transform"] == t)]["margin"].iloc[0])
                       for b in BANDS]
                mono = all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
                peak = BANDS[int(np.argmax(seq))]
                grad[f"{ls}/{proto}/{t}"] = {"margins_by_band": dict(zip(BANDS, seq)),
                                             "monotone_decreasing": bool(mono),
                                             "argmax_band": peak}
                print(f"    {ls:8s} {proto:7s} {t:3s}: "
                      + "  ".join(f"{b}={v:+.2f}" for b, v in zip(BANDS, seq))
                      + f"   monotone={mono}  peak={peak}")
    return grad


def render_table(res, label_set, protocol, transforms):
    """The published layout: both counts, labels averaged, ESCAPE, margins."""
    sub = res[(res.label_set == label_set) & (res.protocol == protocol)]
    out = []
    for b in BANDS + [POOLED]:
        s = sub[sub.band == b]
        if not len(s):
            continue
        r0 = s.iloc[0]
        rec = {"band": b, "n_full_fold": r0.n_full_fold, "n_paired": r0.n_paired_subset,
               "labels_averaged": r0.n_labels, "ESCAPE": r0.escape_mAP_subset}
        for t in transforms:
            st = s[s["transform"] == t]
            if not len(st):
                continue
            st = st.iloc[0]
            rec[t] = st.ours_mAP_subset
            rec[f"d{t}"] = (f"{st.margin:+.2f} [{st.ci_lo:+.2f}, {st.ci_hi:+.2f}]"
                            + ("" if st.significant else " ns"))
        out.append(rec)
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["full", "matched", "both"], default="both",
                        help="full: models fitted on fold1+fold2. matched: the "
                             "fold-matched single-fold ensemble. both (default) "
                             "produces the main and the supplementary table.")
    parser.add_argument("--transforms", nargs="+", default=TRANSFORMS,
                        help="ECC has no fold-matched run and cannot be combined "
                             "with --protocol matched or both.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--n_bootstraps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42,
                        help="RandomState seed for the bootstrap resample indices.")
    parser.add_argument("--crosscheck_tol", type=float, default=0.3,
                        help="Tolerance in points against values transcribed "
                             "into the manuscript at two decimals.")
    args = parser.parse_args()

    protocols = ["full", "matched"] if args.protocol == "both" else [args.protocol]
    transforms, seeds = list(args.transforms), list(args.seeds)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("1. LOADING AND ALIGNMENT VERIFICATION")
    print("=" * 78)
    hashes, Y_full = load_test_split()
    sel, e_prob = load_escape(hashes, Y_full)
    Y_sub = Y_full[sel]
    _ident, band_full = load_bands(hashes)
    band_sub = band_full[sel]

    # The full-data cache stays in the float32 the loader returns and the
    # fold-matched cache in its stored float64: casting either would change tie
    # ordering inside fast_ap, and so the published digits.
    cache, matched, alignment = {}, {}, []
    if "full" in protocols:
        cache = load_test_probs(transforms, seeds)      # SHA-256 verified inside
        for t in transforms:
            for p in cache[t]:
                assert p.shape == (len(Y_full), len(LABEL_COLS)), (t, p.shape)
        print(f"  full-data cache: SHA-256 verified, {len(transforms)} transforms "
              f"x {len(seeds)} seeds")
        alignment.append(verify_positional_alignment(
            Y_full, np.mean(np.stack(cache[transforms[0]]), axis=0),
            f"{transforms[0]} full-data, seed-averaged", 0.70, 0.25))
    if "matched" in protocols:
        matched = load_matched_probs(transforms, seeds, len(Y_full))
        alignment.append(verify_positional_alignment(
            Y_full, matched[transforms[0]][0],
            f"{transforms[0]} fold-matched ensemble, seed {seeds[0]}", 0.60, 0.30))

    probs_full_fold, probs_sub, probs_sub_seed, probs_full_seed = {}, {}, {}, {}
    for proto, src in (("full", cache), ("matched", matched)):
        if proto not in protocols:
            continue
        for t in transforms:
            avg = np.mean(np.stack(src[t]), axis=0)
            probs_full_fold[(proto, t)] = avg
            probs_sub[(proto, t)] = avg[sel]
            for k, s in enumerate(seeds):
                probs_full_seed[(proto, t, s)] = src[t][k]
                probs_sub_seed[(proto, t, s)] = src[t][k][sel]

    print("\n" + "=" * 78)
    print(f"2. BAND COUNTS: FULL FOLD ({len(Y_full):,}) vs PAIRED SUBSET ({len(Y_sub):,})")
    print("=" * 78)
    counts = band_counts_table(band_full, band_sub, Y_full, Y_sub)
    print(counts[["band", "n_full_fold", "n_paired_subset",
                  "subset_coverage_pct"]].to_string(index=False))

    print("\n" + "=" * 78)
    print(f"3. PER-BAND SCORES AND PAIRED MARGINS ({args.n_bootstraps} resamples, "
          f"RandomState({args.seed}), drawn within band and shared across arms)")
    print("=" * 78)
    res, labels_used, labels_used_full, degenerate = score_bands(
        Y_full, Y_sub, band_full, band_sub, e_prob, probs_full_fold, probs_sub,
        probs_sub_seed, probs_full_seed, protocols, transforms, seeds,
        args.n_bootstraps, args.seed)

    print(f"\n--- labels macro-averaged per band (>= {MIN_POS_IN_BAND} positives "
          f"in band) ---")
    for b in BANDS + [POOLED]:
        print(f"  {b:8s} paired rule -> {len(labels_used[b])}: "
              f"{'|'.join(labels_used[b])}")
        print(f"  {b:8s} fold   rule -> {len(labels_used_full[b])}: "
              f"{'|'.join(labels_used_full[b])}")
    print(f"  fixed robustness set, all bands: {'|'.join(FIXED_LABEL_SET)}")

    print("\n" + "=" * 78)
    print("4. CROSS-CHECKS")
    print("=" * 78)
    checks = crosscheck_published(res, protocols, transforms, args.crosscheck_tol)
    if "full" in protocols:
        checks += crosscheck_stratified_ap(res, transforms)
    if "matched" in protocols:
        checks += crosscheck_fold_matched(res, transforms)
    chk = pd.DataFrame(checks)
    substantive = chk[chk["kind"] == "check"] if len(chk) else chk
    n_fail = int((~substantive.agrees).sum()) if len(substantive) else 0
    if len(chk):
        print(chk.to_string(index=False))
    print(f"\n  substantive cross-checks passed: "
          f"{len(substantive) - n_fail}/{len(substantive)}")
    print("  (the '... same cell' rows are EXPECTED to disagree: scoring the "
          "seed-averaged probability matrix is not the same number as averaging "
          "the per-seed metric. The tables use the former, because the ESCAPE "
          "arm is itself a checkpoint ensemble.)")

    print("\n  BAND GRADIENT (is the margin monotone in sequence identity?)")
    grad = band_gradient(res, protocols, transforms)

    print("\n" + "=" * 78)
    print("5. TABLES")
    print("=" * 78)
    for ls in LABEL_SETS:
        for proto in protocols:
            tbl = render_table(res, ls, proto, transforms)
            if not len(tbl):
                continue
            tbl.to_csv(OUT_DIR / f"table_{ls}_{proto}.csv", index=False)
            if ls != "adaptive":
                continue
            print("\n" + "-" * 78)
            print(f"label set = {ls}, protocol = "
                  + ("full-data (65,870 in context)" if proto == "full"
                     else "fold-matched (two single-fold models, averaged)"))
            print(f"mAP on the 0-100 scale, scored on the {len(Y_sub):,} paired "
                  f"peptides; ns marks an interval that includes zero")
            print("-" * 78)
            print(tbl.to_string(index=False))

    # Traceability of the headline remote-homologue number: LP below 30% identity.
    trace = {f"{r.protocol}/{r.label_set}": {
        "margin": float(r.margin), "ci": [float(r.ci_lo), float(r.ci_hi)],
        "n_labels": int(r.n_labels), "labels": r["labels"],
        "n_paired_subset": int(r.n_paired_subset), "n_full_fold": int(r.n_full_fold),
        "escape_mAP": float(r.escape_mAP_subset), "ours_mAP": float(r.ours_mAP_subset),
        "significant": bool(r.significant)}
        for _, r in res[(res.band == "<30%") & (res["transform"] == "LP")].iterrows()}

    print("\nDEGENERATE-RESAMPLE NOTES (AP falls back to 0.5 when a resample "
          "loses every positive):")
    for d in degenerate:
        print("  " + d)
    if not degenerate:
        print("  none — every resample kept a positive for every scored label")

    # ── save ──────────────────────────────────────────────────────────────────
    res.to_csv(OUT_DIR / "band_margins_long.csv", index=False)
    counts.to_csv(OUT_DIR / "band_counts.csv", index=False)
    if len(chk):
        chk.to_csv(OUT_DIR / "crosschecks.csv", index=False)

    (OUT_DIR / "homology_bands_summary.json").write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/homology_bands_rebuild.py",
        "seeds": seeds,
        "protocols": protocols,
        "transforms": transforms,
        "n_bootstraps": args.n_bootstraps,
        "bootstrap_seed": args.seed,
        "n_test_full_fold": int(len(Y_full)),
        "n_paired_subset": int(len(Y_sub)),
        "protocol_description": {
            "full": "one model per seed fitted on fold1 + fold2 (65,870 in-context "
                    "rows); data/preds_prob/",
            "matched": "(P_fold1 + P_fold2) / 2 per seed, each arm fitted on a single "
                       "fold (32,948 and 32,922 rows), mirroring the baseline's "
                       "averaging of two released checkpoints; "
                       "results/analysis_v2/fold_matched/preds/",
        },
        "band_definition": "max MMseqs2 identity (fident, -s 7.5, qcov >= 0.5) of each "
                           "test peptide to any fold1+fold2 in-context peptide, 0.0 if "
                           "no hit survives the coverage filter; left-closed right-open "
                           "bins [0,.30) [.30,.50) [.50,.70) [.70,.90) [.90,1]; as in "
                           "scripts/homology_analysis.py with 30-40% and 40-50% merged",
        "macro_average_rule": f"within a band, labels with >= {MIN_POS_IN_BAND} "
                              f"positives in that band on the paired subset",
        "bootstrap": f"{args.n_bootstraps} resamples, percentile 95% interval, "
                     f"RandomState({args.seed}), drawn within each band and shared "
                     f"across every arm, so each margin is paired",
        "escape_arm": "mean of the two released ESCAPE checkpoints "
                      "(escape_test_subset_preds.npz key 'ensemble')",
        "seed_convention": "headline scores and margins are the AP of the "
                           "seed-averaged probability matrix; the _seedmean columns "
                           "average the per-seed AP instead and do not agree with it",
        "alignment_controls": alignment,
        "band_counts": counts.to_dict(orient="records"),
        "labels_used_paired": labels_used,
        "labels_used_full_fold": labels_used_full,
        "band_gradient": grad,
        "remote_homologue_trace_LP_below_30pct": trace,
        "crosschecks_passed": int(len(substantive) - n_fail),
        "crosschecks_total": int(len(substantive)),
        "degenerate_resample_notes": degenerate,
        "known_limitations": [
            "ECC has no fold-matched run, so the tables cover BR, LP and PCC.",
            "Margins exist only on the paired subset; the full-fold columns have no "
            "ESCAPE counterpart.",
            "Homology is controlled by stratifying the predefined split, not by "
            "holding out whole identity clusters.",
            "Antiparasitic is too sparse in the low-identity bands to carry a stable "
            "AP, which is why the adaptive label set drops it there.",
        ],
    }, indent=2, default=float))

    print(f"\nSaved → {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(
        script_name="homology_bands_rebuild.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
