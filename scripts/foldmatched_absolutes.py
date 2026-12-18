"""
Absolute mAP under the full-data and the fold-matched training protocols.

Section 3.2 reports the fold-matched experiment as a delta against the
reproduced ESCAPE baseline (72.18 mAP-5 on the covered peptides). This script
prints the absolutes behind those deltas: mAP-5, mAP-4 and per-label average
precision for every problem transform, under both protocols, on both row sets,
so no reader has to add a delta to 72.18 to recover a score.

Manuscript elements this backs, each recomputed and checked against the printed
value at the end of the run (MANUSCRIPT_MAP5, MANUSCRIPT_MARGIN_MAP5 below):
  * the TabPFN reference column of the tree-baseline table: BR 77.01 +/- 0.17
    and LP 77.79 +/- 0.23 full-data, BR 73.93 +/- 0.22 and LP 75.40 +/- 0.02
    fold-matched, mAP-5 on all 16,489 test rows under convention A below;
  * the matched-protocol margins BR +2.86, LP +3.69 and PCC +3.26 mAP-5 over the
    reproduced baseline on the 5,495 covered peptides, convention B. Only the
    point estimates are recomputed, as columns of the absolutes table; the
    paired intervals on those differences already come from
    scripts/fold_matched_protocol.py (matched arms) and
    scripts/escape_paired_compare.py (full-data), and are not duplicated here;
  * the single-checkpoint figures quoted for the baseline (65.03 and 67.62
    against 72.18 ensembled), and the per-arm rows from which each transform's
    own fold1/fold2 ensembling gain follows.

Protocols
  full-data     one model fitted on fold1 + fold2 (65,870 in-context rows),
                read from data/preds_prob/<t>/<t>_seed<s>.npy
  fold-matched  arms fold1 (32,948 rows), fold2 (32,922 rows) and
                ensemble = (P_fold1 + P_fold2) / 2, mirroring how the baseline
                averages its two released checkpoints, read from
                results/analysis_v2/fold_matched/preds/<t>_<arm>_seed<s>.npy
Row sets      the peptides the baseline's released structural maps cover, which
              are the only rows a like-for-like comparison can use, and the
              whole held-out fold.
Transforms    BR, LP, CC, ECC, PCC. ECC was never fitted under the matched
              protocol, so its fold-matched cells are reported as NOT RUN
              rather than quietly omitted; so is any other transform whose
              fold-matched predictions are incomplete.
Conventions   two seed aggregations, side by side, because they do not agree and
              different manuscript elements rest on different ones.
  A. mean_of_per_seed_metrics       score each seed, then average the metric;
                                    carries a sample sd. The absolutes use it.
  B. metric_of_seed_averaged_probs  average the three probability matrices, then
                                    score once; one number, so no sd. The two
                                    scripts named above use it, so the published
                                    margins are in it.

Statistics
  * metrics on the 0-100 scale, as in the manuscript; sample standard deviation
    (ddof=1) over seeds 42 / 1665 / 8914;
  * 2,000-resample percentile bootstrap 95% intervals over test peptides, with
    the resample indices SHARED across every arm scored on the same row set, so
    arms are compared on identical resamples;
  * under convention A the bootstrap statistic is seed-averaged: inside one
    resample the AP is computed per seed and then averaged, matching
    src/utils/metrics.py::compute_bootstrap_ci_seed_averaged. Seeds are repeated
    measurements of one test set, not extra data;
  * RandomState(42) for the resample indices. The only other random draw is a
    seeded RandomState(0) row permutation used as an alignment control.

Caveats kept deliberately
  * The margin columns on the full-row-set rows are not like-for-like: our score
    covers 16,489 peptides and the baseline's covers its own 5,495. They are a
    reference figure, flagged by margin_is_paired, and carry no interval because
    none would be defensible. The published frontier margin is of this kind.
  * mAP-5 includes Antimicrobial, the deterministic OR of the four activities,
    whose AP near 0.98 lifts every arm uniformly; mAP-4 is reported throughout.
  * Margins are given against both our own re-run of the released checkpoints
    (72.18) and the published value (72.12).

Everything is a post-hoc transform of stored probabilities. No model is fitted,
no GPU is used, and the prediction caches are read, never written. The run
behind the manuscript numbers took about 200 s of CPU time.

Reads data/final/final_test.csv (or the Parquet copy), data/preds_prob/,
results/analysis_v2/fold_matched/preds/ and
results/analysis_v2/escape_repro/escape_test_subset_preds.npz, plus that
directory's reproduction_fidelity.csv and paired_compare_meta.json when present,
which are used only to cross-check. Writes to
results/analysis_v2/foldmatched_absolutes/ -- creates new files, overwrites
nothing.

Usage:
    python scripts/foldmatched_absolutes.py
    python scripts/foldmatched_absolutes.py --n_bootstraps 5000
    python scripts/foldmatched_absolutes.py --transforms BR LP --n_bootstraps 500
"""
import os

# Optional BLAS thread cap. It has to be set before NumPy is imported, so it is
# an environment variable rather than a flag: AMP_NUM_THREADS=2 keeps this
# CPU-only job off every core of a shared machine. It changes run time only,
# never the numbers.
_THREADS = os.environ.get("AMP_NUM_THREADS")
if _THREADS:
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_var, _THREADS)

import argparse          # noqa: E402
import datetime          # noqa: E402
import hashlib           # noqa: E402
import json              # noqa: E402
import pathlib           # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402

import numpy as np       # noqa: E402
import pandas as pd      # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table                      # noqa: E402
from src.data.preds_cache import ANALYSIS_LABELS, SEEDS, STRATEGIES, load_run  # noqa: E402
from src.utils import RunLogger                                  # noqa: E402
from src.utils.metrics import fast_ap                            # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "final"
FM_PRED_DIR = REPO_ROOT / "results" / "analysis_v2" / "fold_matched" / "preds"
ESC_DIR = REPO_ROOT / "results" / "analysis_v2" / "escape_repro"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "foldmatched_absolutes"

M4 = [LABEL_COLS.index(c) for c in ANALYSIS_LABELS]
M5 = list(range(len(LABEL_COLS)))

PROTO_FULL = "full-data"
PROTO_FM = "fold-matched"
PROTO_ESC = "ESCAPE(reproduced)"
FULL_ARM = "full-data"
FM_ARMS = ["fold1", "fold2", "ensemble"]

MODE_A = "mean_of_per_seed_metrics"
MODE_B = "metric_of_seed_averaged_probs"
MODE_ESC = "single_model"

# Per-label AP as printed in the ESCAPE paper. Duplicated from
# scripts/escape_paired_compare.py, which is the script that reproduced them;
# the optional reproduction_fidelity.csv is cross-checked against these below.
ESCAPE_PUBLISHED = {"Antibacterial": 0.942, "Antifungal": 0.634, "Antiviral": 0.698,
                    "Antiparasitic": 0.376, "Antimicrobial": 0.956}

# Values as printed in the revised manuscript, recomputed by manuscript_check().
# mAP-5 (mean, sd over seeds), convention A, full test-row set.
MANUSCRIPT_MAP5 = {("BR", PROTO_FULL): (77.01, 0.17),
                   ("LP", PROTO_FULL): (77.79, 0.23),
                   ("BR", PROTO_FM): (73.93, 0.22),
                   ("LP", PROTO_FM): (75.40, 0.02)}
# Paired matched-protocol mAP-5 margin over the reproduced baseline, convention
# B, covered-peptide row set.
MANUSCRIPT_MARGIN_MAP5 = {"BR": 2.86, "LP": 3.69, "PCC": 3.26}
MANUSCRIPT_ESCAPE_MAP5 = 72.18


def say(msg=""):
    print(msg, flush=True)


# ─── bootstrap-friendly AP ───────────────────────────────────────────────────
# fast_ap scores one array; a bootstrap of 2,000 resamples x 68 probability
# matrices x 5 labels would re-sort every resample. These two helpers sort once
# per (arm, label) and then score a resample from row multiplicities, which is
# what makes a shared-resample bootstrap over this many arms affordable.
# The equivalence with fast_ap is asserted at run time by selftest_ap_counts().

def ap_prepare(score, y):
    """Fixed descending-score order and the positive positions inside it."""
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    y_ord = np.asarray(y, dtype=np.int64)[order]
    pos_idx = np.flatnonzero(y_ord == 1)
    return order, y_ord, pos_idx


def ap_from_counts(prep, cnt):
    """
    Average precision of a bootstrap resample, given the multiplicity cnt[i] of
    each original row.

    A resample is the original score ordering with row i repeated cnt[i] times.
    Writing C_{j-1} and T_{j-1} for the number of drawn rows and of drawn
    POSITIVES strictly above block j, the m-th copy of row j sits at rank
    C_{j-1}+m with T_{j-1}+m true positives at or above it, so

        AP = (1/n_pos) * sum_{j: y_j=1} sum_{m=1..c_j} (T_{j-1}+m)/(C_{j-1}+m).

    Identical to fast_ap on the expanded resample up to tie-breaking among rows
    with exactly equal scores. Returns 0.5 for a degenerate resample, matching
    fast_ap.
    """
    order, y_ord, pos_idx = prep
    c = cnt[order]
    C = np.cumsum(c)
    T = np.cumsum(np.where(y_ord == 1, c, 0))
    n_pos = int(T[-1])
    n_tot = int(C[-1])
    if n_pos == 0 or n_pos == n_tot:
        return 0.5
    cj_all = c[pos_idx]
    keep = cj_all > 0
    cj = cj_all[keep]
    Cprev = (C[pos_idx] - cj_all)[keep]
    Tprev = (T[pos_idx] - cj_all)[keep]
    total = 0.0
    for m in range(1, int(cj.max()) + 1):
        sel = cj >= m
        total += float(np.sum((Tprev[sel] + m) / (Cprev[sel] + m)))
    return total / n_pos


def selftest_ap_counts(rng_seed=7, n_trials=12):
    """ap_from_counts must agree with src/utils/metrics.py::fast_ap."""
    rng = np.random.RandomState(rng_seed)
    worst = 0.0
    for _ in range(n_trials):
        n = rng.randint(300, 1200)
        y = (rng.rand(n) < rng.uniform(0.02, 0.4)).astype(np.int64)
        s = rng.rand(n)
        prep = ap_prepare(s, y)
        idx = rng.randint(0, n, n)
        cnt = np.bincount(idx, minlength=n)
        worst = max(worst, abs(ap_from_counts(prep, cnt) - fast_ap(y[idx], s[idx])))
    return worst


def label_aps(Y, P):
    """Per-label AP as a (L,) array, on the 0-1 scale."""
    return np.array([fast_ap(Y[:, j], P[:, j]) for j in range(Y.shape[1])])


# ─── loading, with the cache fingerprints verified ───────────────────────────

def _sha(p):
    """Same fingerprint convention as scripts/fold_matched_protocol.py."""
    return hashlib.sha256(
        np.ascontiguousarray(p, dtype=np.float32).tobytes()).hexdigest()


def load_fold_matched(transform, arm, seed, n_rows, pred_dir=FM_PRED_DIR):
    """One fold-matched arm, label order and SHA-256 fingerprint verified."""
    path = pathlib.Path(pred_dir) / f"{transform.lower()}_{arm}_seed{seed}.npy"
    d = np.load(path, allow_pickle=True).item()
    assert list(d["label_cols"]) == list(LABEL_COLS), f"label order mismatch in {path}"
    P = np.asarray(d["test_probs"], dtype=np.float64)
    assert P.shape == (n_rows, len(LABEL_COLS)), f"shape {P.shape} in {path}"
    if "sha256" in d:
        assert _sha(P) == d["sha256"], f"SHA-256 mismatch in {path}"
    return P


def fold_matched_available(transforms, seeds, pred_dir=FM_PRED_DIR):
    """Transforms whose fold-matched predictions are complete, and the rest."""
    have, missing = [], []
    for t in transforms:
        paths = [pathlib.Path(pred_dir) / f"{t.lower()}_{arm}_seed{s}.npy"
                 for arm in FM_ARMS for s in seeds]
        (have if all(p.exists() for p in paths) else missing).append(t)
    return have, missing


def load_escape(esc_dir=ESC_DIR):
    """The reproduced baseline predictions on the covered test peptides."""
    npz = pathlib.Path(esc_dir) / "escape_test_subset_preds.npz"
    if not npz.exists():
        raise SystemExit(
            f"Missing {npz}. Run `python scripts/escape_inference.py "
            f"--mode test_subset` first; it produces the baseline predictions "
            f"this script is scored against."
        )
    z = np.load(npz, allow_pickle=True)
    return {
        "hashes": z["hashes"].astype(str),
        "labels": [str(x) for x in z["labels"]],
        "y_true": z["y_true"].astype(np.int64),
        "probs": {a: np.asarray(z[a], dtype=np.float64)
                  for a in ("fold1", "fold2", "ensemble")},
    }


# ─── shared-resample bootstrap ───────────────────────────────────────────────

def boot_curves(Y_full, rs_idx, arm_map, escape_map, n_boot, boot_seed):
    """
    {key: (n_boot, L) seed-averaged per-label AP over the resamples}.

    One resample of the rows per iteration, handed to EVERY arm, so any two keys
    here are scored on identical resamples and a difference taken between them
    would be paired. Under convention A the arm holds the three seeds and the
    statistic is their mean within the resample; under convention B it holds the
    single seed-averaged matrix.
    """
    n = len(rs_idx)
    n_lab = Y_full.shape[1]
    Y = Y_full[rs_idx]
    preps = {k: [[ap_prepare(P[rs_idx, j], Y[:, j]) for j in range(n_lab)] for P in pl]
             for k, pl in arm_map.items()}
    for k, P in (escape_map or {}).items():
        preps[k] = [[ap_prepare(P[:, j], Y[:, j]) for j in range(n_lab)]]
    out = {k: np.empty((n_boot, n_lab)) for k in preps}
    rng = np.random.RandomState(boot_seed)
    t0 = time.time()
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        cnt = np.bincount(idx, minlength=n)
        for k, seed_preps in preps.items():
            acc = np.zeros(n_lab)
            for sp in seed_preps:
                for j in range(n_lab):
                    acc[j] += ap_from_counts(sp[j], cnt)
            out[k][b] = acc / len(seed_preps)
        if (b + 1) % 500 == 0:
            say(f"    ... {b + 1}/{n_boot} resamples  ({time.time() - t0:.0f}s)")
    return out


def ci(curve, cols):
    """95% percentile interval of the macro over `cols`, on the 0-100 scale."""
    v = curve[:, cols].mean(axis=1) * 100
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


# ─── point estimates ─────────────────────────────────────────────────────────

def seed_rows(per_seed, proto, t, arm, rs_name, n_seeds):
    s = per_seed[(per_seed["protocol"] == proto) & (per_seed["transform"] == t)
                 & (per_seed["arm"] == arm) & (per_seed["row_set"] == rs_name)]
    assert len(s) == n_seeds, (proto, t, arm, rs_name, len(s))
    return s


def point_stats(key, rs_name, per_seed, arms, Y_full, rowsets, n_seeds):
    """(per-label AP mean, per-label sd, n_seeds) on the 0-100 scale."""
    proto, t, arm, mode = key
    if mode == MODE_A:
        cols = [f"AP_{c}" for c in LABEL_COLS]
        v = seed_rows(per_seed, proto, t, arm, rs_name, n_seeds)[cols].values
        return v.mean(0), v.std(0, ddof=1), n_seeds
    idx = rowsets[rs_name]
    return (label_aps(Y_full[idx], arms[key][0][idx]) * 100,
            np.full(len(LABEL_COLS), np.nan), 1)


# ─── console tables ──────────────────────────────────────────────────────────

_ROW = "{:<7}{:<19}{:<10}"


def _arm_label(r):
    return _ROW.format(r["transform"], r["protocol"], r["arm"])


def show_absolutes(agg, rs_name, mode, n_rows):
    """mAP-5 and mAP-4 for every arm, one row set and one seed convention."""
    say()
    say("=" * 110)
    say(f"ABSOLUTE mAP (0-100)  |  row set {rs_name} (n = {n_rows:,})  |  "
        f"convention {'A' if mode == MODE_A else 'B'}: {mode}")
    say("=" * 110)
    say(_ROW.format("", "", "") + "".join(
        f"{m:>8}{'sd':>7}{'95% CI':>20}" for m in ("mAP-5", "mAP-4")))
    d = agg[(agg["row_set"] == rs_name)
            & ((agg["agg_mode"] == mode) | (agg["agg_mode"] == MODE_ESC))]
    for _, r in d.iterrows():
        if r["status"] != "OK":
            say(_arm_label(r) + f"{'NOT RUN':>8}")
            continue
        cells = ""
        for m in ("mAP5", "mAP4"):
            sdv = "" if pd.isna(r[f"{m}_sd"]) else f"{r[f'{m}_sd']:.3f}"
            txt = f"[{r[f'{m}_ci_lo']:.2f}, {r[f'{m}_ci_hi']:.2f}]"
            cells += f"{r[f'{m}_mean']:8.2f}{sdv:>7}{txt:>20}"
        say(_arm_label(r) + cells)


def show_per_label(agg, row_sets):
    say()
    say("=" * 110)
    say("PER-LABEL AP (0-100), convention A, mean over seeds, sd in brackets")
    say("=" * 110)
    for rs_name in row_sets:
        say(f"-- row set {rs_name} " + "-" * 60)
        say(_ROW.format("", "", "") + "".join(f"{c[:13]:>17}" for c in LABEL_COLS))
        d = agg[(agg["row_set"] == rs_name)
                & ((agg["agg_mode"] == MODE_A) | (agg["agg_mode"] == MODE_ESC))]
        for _, r in d.iterrows():
            if r["status"] != "OK":
                say(_arm_label(r) + "".join(f"{'NOT RUN':>17}" for _ in LABEL_COLS))
                continue
            cells = []
            for c in LABEL_COLS:
                sdv = r[f"AP_{c}_sd"]
                cells.append(f"{r[f'AP_{c}_mean']:.2f}"
                             + ("" if pd.isna(sdv) else f"({sdv:.2f})"))
            say(_arm_label(r) + "".join(f"{x:>17}" for x in cells))


def show_margins(agg, rs_sub, rs_full, escape_m5, published_m5):
    """
    Margin columns of the absolutes table, mAP-5, both seed conventions.

    Point estimates only. On the covered subset the two arms score the same
    peptides, so the difference is a like-for-like margin and the paired
    interval on it is in fold_matched_vs_escape.csv and
    paired_delta_vs_escape.csv. On the full row set the arms score different
    peptides, so the difference is a reference figure and nothing more.
    """
    for rs_name, note in (
            (rs_sub, f"LIKE-FOR-LIKE: same peptides as the baseline "
                     f"(reproduced {escape_m5:.2f}, published {published_m5:.2f})"),
            (rs_full, "NOT LIKE-FOR-LIKE: ours on every test row against the "
                      "baseline on its own covered subset. Deliberately given no "
                      "interval; shown because the published frontier margin was "
                      "computed this way.")):
        say()
        say("=" * 110)
        say(f"mAP-5 MARGIN OVER THE BASELINE  |  row set {rs_name}")
        say(note)
        say("=" * 110)
        say(_ROW.format("", "", "") + f"{'conv':<6}{'ours':>8}{'vs repro':>10}"
            f"{'vs publ':>10}")
        d = agg[(agg["row_set"] == rs_name) & (agg["status"] == "OK")
                & (agg["protocol"] != PROTO_ESC)]
        for _, r in d.iterrows():
            say(_arm_label(r)
                + f"{('A' if r['agg_mode'] == MODE_A else 'B'):<6}"
                f"{r['mAP5_mean']:8.2f}"
                f"{r['mAP5_margin_vs_escape_reproduced']:+10.2f}"
                f"{r['mAP5_margin_vs_escape_published']:+10.2f}")


def manuscript_check(agg, rs_full, rs_sub, escape_m5):
    """
    Recompute the figures the manuscript prints and report whether they match.

    Point estimates only, so the check is valid at any --n_bootstraps; a cell
    counts as reproduced when it agrees to the two decimals the manuscript
    prints. A mismatch is reported loudly rather than raised, because a user
    scoring a partial cache should still get the tables.
    """
    checks = []

    def add(what, printed, got):
        # reproduces is None when the cell was not scored in this run, which
        # happens when --transforms leaves it out; that is not a mismatch.
        checks.append({"quantity": what, "manuscript": printed,
                       "recomputed": None if got is None else round(float(got), 4),
                       "reproduces": None if got is None else round(got, 2) == printed})

    def one(frame, col, **eq):
        sel = frame
        for k, v in eq.items():
            sel = sel[sel[k] == v]
        return None if len(sel) != 1 else float(sel.iloc[0][col])

    ok_rows = agg[agg["status"] == "OK"]
    for (t, proto), (m_val, m_sd) in MANUSCRIPT_MAP5.items():
        where = dict(transform=t, protocol=proto, row_set=rs_full, agg_mode=MODE_A,
                     arm=FULL_ARM if proto == PROTO_FULL else "ensemble")
        add(f"{t} {proto} mAP-5 ({rs_full}, conv A)",
            m_val, one(ok_rows, "mAP5_mean", **where))
        add(f"{t} {proto} mAP-5 sd over seeds",
            m_sd, one(ok_rows, "mAP5_sd", **where))

    for t, m_val in MANUSCRIPT_MARGIN_MAP5.items():
        add(f"{t} matched margin mAP-5 ({rs_sub}, conv B)", m_val,
            one(ok_rows, "mAP5_margin_vs_escape_reproduced", transform=t,
                protocol=PROTO_FM, arm="ensemble", row_set=rs_sub,
                agg_mode=MODE_B))
    add("reproduced baseline mAP-5", MANUSCRIPT_ESCAPE_MAP5, escape_m5)

    say()
    say("=" * 110)
    say("MANUSCRIPT CROSS-CHECK - values as printed vs recomputed here")
    say("=" * 110)
    say(f"{'quantity':<52}{'printed':>10}{'recomputed':>13}")
    for c in checks:
        got = "n/a" if c["recomputed"] is None else f"{c['recomputed']:.4f}"
        verdict = {None: "  not scored in this run", True: "  ok",
                   False: "  MISMATCH"}[c["reproduces"]]
        say(f"{c['quantity']:<52}{c['manuscript']:>10}{got:>13}{verdict}")
    bad = [c for c in checks if c["reproduces"] is False]
    scored = [c for c in checks if c["reproduces"] is not None]
    skipped = ("" if len(scored) == len(checks)
               else f" ({len(checks) - len(scored)} not scored in this run)")
    say(f"\n  WARNING: {len(bad)} of {len(scored)} manuscript figures did not "
        f"reproduce; check the prediction caches before quoting this run."
        if bad else f"\n  all {len(scored)} manuscript figures reproduce{skipped}.")
    return checks


# ─── main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transforms", nargs="+", default=list(STRATEGIES),
                        help="Problem transforms to score (default: all five).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                        help="Model seeds of the cached runs.")
    parser.add_argument("--n_bootstraps", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=42,
                        help="Seed for the resampler (not a model seed).")
    parser.add_argument("--fm_pred_dir", type=pathlib.Path, default=FM_PRED_DIR,
                        help="Fold-matched prediction store.")
    parser.add_argument("--escape_dir", type=pathlib.Path, default=ESC_DIR,
                        help="Directory holding the reproduced baseline predictions.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    n_seeds = len(args.seeds)

    say("=" * 92)
    say("Absolute mAP under the full-data and fold-matched protocols")
    say("=" * 92)
    say("CPU only: no model is fitted and no GPU is touched.")

    worst = selftest_ap_counts()
    assert worst < 1e-10, f"bootstrap AP fast path disagrees with fast_ap by {worst:g}"
    say(f"[selftest] ap_from_counts vs metrics.fast_ap, max |diff| over 12 random "
        f"resamples: {worst:.3e}  (OK)")

    # ── ground truth and the covered-peptide row set ─────────────────────────
    test_df = read_table(DATA_DIR / "final_test.csv")
    test_df["Hash"] = test_df["Hash"].astype(str)
    Y_full = test_df[LABEL_COLS].values.astype(np.int64)
    n_full = len(test_df)
    say(f"[data] final_test: {n_full:,} rows x {test_df.shape[1]} cols; positives "
        f"{dict(zip(LABEL_COLS, Y_full.sum(0).tolist()))}")

    esc = load_escape(args.escape_dir)
    escape_probs = esc["probs"]
    e_true = esc["y_true"]
    pos_of = {h: i for i, h in enumerate(test_df["Hash"].values)}
    assert len(pos_of) == n_full, "duplicate Hash in the test table"
    SEL = np.array([pos_of[h] for h in esc["hashes"]])
    assert (test_df["Hash"].values[SEL] == esc["hashes"]).all(), "Hash alignment failed"
    assert esc["labels"] == list(LABEL_COLS), \
        f"baseline label order {esc['labels']} != {list(LABEL_COLS)}"
    assert np.array_equal(Y_full[SEL], e_true), "ground truth disagrees with the npz"
    n_sub = len(SEL)
    say(f"[align] covered subset: {n_sub:,} hashes, all unique, all present in the "
        f"test table; label order identical; ground-truth matrices bit-identical.")

    rs_sub, rs_full = f"subset_{n_sub}", f"full_{n_full}"
    rowsets = {rs_sub: SEL, rs_full: np.arange(n_full)}

    # Positional alignment of the .npy matrices to the table rows is not implied
    # by the Hash join above: a wrong row order would destroy AP silently. Score
    # one cached run as stored and again under a seeded row permutation.
    probe = np.asarray(load_run(args.transforms[0], args.seeds[0])["test_probs"],
                       dtype=np.float64)
    assert probe.shape == (n_full, len(LABEL_COLS))
    aligned = float(label_aps(Y_full, probe).mean())
    perm = np.random.RandomState(0).permutation(n_full)
    scrambled = float(label_aps(Y_full, probe[perm]).mean())
    prevalence = float(Y_full.mean(0).mean())
    say(f"[align] positional control, {args.transforms[0]} seed{args.seeds[0]} "
        f"full-data test_probs: mAP-5 as stored {aligned * 100:.2f}, rows permuted "
        f"{scrambled * 100:.2f}, mean label prevalence {prevalence * 100:.2f}. "
        f"Stored order is the correct one.")

    fm_have, fm_missing = fold_matched_available(args.transforms, args.seeds,
                                                 args.fm_pred_dir)
    if not fm_have:
        raise SystemExit(
            f"No complete fold-matched predictions under {args.fm_pred_dir}. Run "
            f"`python scripts/fold_matched_protocol.py` first."
        )
    probe_fm = load_fold_matched(fm_have[0], "ensemble", args.seeds[0], n_full,
                                 args.fm_pred_dir)
    aligned_fm = float(label_aps(Y_full, probe_fm).mean())
    scram_fm = float(label_aps(Y_full, probe_fm[perm]).mean())
    say(f"[align] same control on fold-matched {fm_have[0]} ensemble "
        f"seed{args.seeds[0]}: {aligned_fm * 100:.2f} as stored vs "
        f"{scram_fm * 100:.2f} permuted.")
    assert aligned > 0.6 and scrambled < 0.3 and aligned_fm > 0.6 and scram_fm < 0.3

    # ── every arm ────────────────────────────────────────────────────────────
    # key = (protocol, transform, arm) -> one (n_full, L) matrix per seed.
    raw = {}
    for t in args.transforms:
        ps = []
        for s in args.seeds:
            d = load_run(t, s)
            assert list(d["label_cols"]) == list(LABEL_COLS), f"label order, {t} {s}"
            P = np.asarray(d["test_probs"], dtype=np.float64)
            assert P.shape == (n_full, len(LABEL_COLS)), f"shape, {t} {s}"
            ps.append(P)
        raw[(PROTO_FULL, t, FULL_ARM)] = ps
    for t in fm_have:
        for arm in FM_ARMS:
            raw[(PROTO_FM, t, arm)] = [
                load_fold_matched(t, arm, s, n_full, args.fm_pred_dir)
                for s in args.seeds]

    # Under convention A an arm holds the seeds; under B the single seed-averaged
    # matrix, so one bootstrap routine serves both.
    arms = {}
    for k, plist in raw.items():
        arms[k + (MODE_A,)] = plist
        arms[k + (MODE_B,)] = [np.mean(np.stack(plist), axis=0)]
    escape_keys = {(PROTO_ESC, "ESCAPE", a, MODE_ESC): escape_probs[a]
                   for a in FM_ARMS}
    say(f"[load] {len(raw)} arms x {n_seeds} seeds; {len(arms)} (arm, convention) "
        f"keys. SHA-256 re-verified on load for both prediction stores.")
    if fm_missing:
        say(f"[load] no fold-matched predictions for {', '.join(fm_missing)}; "
            f"those cells are reported as NOT RUN.")

    # ── cross-check the reproduced baseline before using it ──────────────────
    esc_ap = label_aps(e_true, escape_probs["ensemble"])
    esc_m5, esc_m4 = float(esc_ap.mean()), float(esc_ap[M4].mean())
    pub_m5 = float(np.mean([ESCAPE_PUBLISHED[c] for c in LABEL_COLS]))
    pub_m4 = float(np.mean([ESCAPE_PUBLISHED[c] for c in ANALYSIS_LABELS]))
    say()
    say("-" * 92)
    say(f"Baseline cross-check - recomputed from escape_test_subset_preds.npz "
        f"['ensemble'], n = {n_sub:,}")
    say("-" * 92)
    fid_path = pathlib.Path(args.escape_dir) / "reproduction_fidelity.csv"
    fid = pd.read_csv(fid_path).set_index("label") if fid_path.exists() else None
    if fid is not None:
        bad = {c: (float(fid.loc[c, "published_AP"]), ESCAPE_PUBLISHED[c])
               for c in LABEL_COLS
               if abs(float(fid.loc[c, "published_AP"]) - ESCAPE_PUBLISHED[c]) > 1e-9}
        assert not bad, f"published AP disagrees with {fid_path}: {bad}"
    for j, c in enumerate(LABEL_COLS):
        extra = ("" if fid is None else
                 f"   stored reproduced_AP {fid.loc[c, 'reproduced_AP'] * 100:6.2f}"
                 f"   n+ {int(fid.loc[c, 'n_pos'])}")
        say(f"   {c:<15} recomputed {esc_ap[j] * 100:6.2f}   published "
            f"{ESCAPE_PUBLISHED[c] * 100:6.2f}{extra}")
    meta_path = pathlib.Path(args.escape_dir) / "paired_compare_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        assert abs(esc_m5 - meta["macro_reproduced"]) < 1e-9, \
            f"recomputed {esc_m5} != {meta_path} macro_reproduced"
    say(f"   reproduced mAP-5 = {esc_m5 * 100:.2f}  (published {pub_m5 * 100:.2f})")
    say(f"   reproduced mAP-4 = {esc_m4 * 100:.2f}  (mAP-4 derived from the "
        f"published per-label APs = {pub_m4 * 100:.2f}; the baseline paper does "
        f"not print an mAP-4)")
    esc_single = {a: float(label_aps(e_true, escape_probs[a]).mean())
                  for a in ("fold1", "fold2")}
    say(f"   single released checkpoints: fold1 {esc_single['fold1'] * 100:.2f}, "
        f"fold2 {esc_single['fold2'] * 100:.2f}; the baseline's own ensembling gain "
        f"{(esc_m5 - np.mean(list(esc_single.values()))) * 100:+.2f}")
    assert abs(esc_m5 * 100 - MANUSCRIPT_ESCAPE_MAP5) < 0.01, esc_m5

    # ── per-seed point estimates ─────────────────────────────────────────────
    per_seed_rows = []
    for (proto, t, arm), plist in raw.items():
        for rs_name, rs_idx in rowsets.items():
            Y = Y_full[rs_idx]
            for s, P in zip(args.seeds, plist):
                a = label_aps(Y, P[rs_idx])
                per_seed_rows.append({
                    "protocol": proto, "transform": t, "arm": arm,
                    "row_set": rs_name, "n_rows": len(rs_idx), "seed": s,
                    **{f"AP_{c}": a[j] * 100 for j, c in enumerate(LABEL_COLS)},
                    "mAP5": a[M5].mean() * 100, "mAP4": a[M4].mean() * 100})
    for arm, P in escape_probs.items():
        a = label_aps(e_true, P)
        per_seed_rows.append({
            "protocol": PROTO_ESC, "transform": "ESCAPE", "arm": arm,
            "row_set": rs_sub, "n_rows": n_sub, "seed": -1,
            **{f"AP_{c}": a[j] * 100 for j, c in enumerate(LABEL_COLS)},
            "mAP5": a[M5].mean() * 100, "mAP4": a[M4].mean() * 100})
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(OUT_DIR / "per_seed_scores.csv", index=False)

    # ── shared resamples, one draw per row set, reused by every arm ──────────
    say()
    say("-" * 92)
    say(f"bootstrap: {args.n_bootstraps} resamples per row set, "
        f"RandomState({args.bootstrap_seed}), indices SHARED across every arm "
        f"within a row set, so all arms are scored on identical resamples")
    say("-" * 92)
    say(f"  {rs_sub} (n = {n_sub:,}) ...")
    boot_sub = boot_curves(Y_full, SEL, arms, escape_keys,
                           args.n_bootstraps, args.bootstrap_seed)
    say(f"  {rs_full} (n = {n_full:,}) ...")
    boot_full = boot_curves(Y_full, np.arange(n_full), arms, None,
                            args.n_bootstraps, args.bootstrap_seed)
    boot = {rs_sub: boot_sub, rs_full: boot_full}

    # ── aggregate table ──────────────────────────────────────────────────────
    # Margins against the baseline are carried as plain columns: the point
    # estimate is what the manuscript quotes, and a paired interval on the
    # difference is already produced by scripts/fold_matched_protocol.py (matched
    # arms) and scripts/escape_paired_compare.py (full-data arms), so it is not
    # recomputed here. margin_is_paired marks the rows where a paired comparison
    # is even possible, which is the covered subset only.
    esc_point = {"mAP5": esc_m5 * 100, "mAP4": esc_m4 * 100}
    esc_pub = {"mAP5": pub_m5 * 100, "mAP4": pub_m4 * 100}

    rows = []
    for key in list(arms) + list(escape_keys):
        proto, t, arm, mode = key
        is_esc = proto == PROTO_ESC
        for rs_name, rs_idx in rowsets.items():
            if is_esc and rs_name != rs_sub:
                continue
            if is_esc:
                a = label_aps(e_true, escape_probs[arm]) * 100
                sdv, nseed = np.full(len(LABEL_COLS), np.nan), 1
            else:
                a, sdv, nseed = point_stats(key, rs_name, per_seed, arms, Y_full,
                                            rowsets, n_seeds)
            cur = boot[rs_name][key]
            r = {"protocol": proto, "transform": t, "arm": arm, "agg_mode": mode,
                 "row_set": rs_name, "n_rows": n_sub if is_esc else len(rs_idx),
                 "status": "OK", "n_seeds": nseed,
                 "margin_is_paired": rs_name == rs_sub}
            for j, c in enumerate(LABEL_COLS):
                r[f"AP_{c}_mean"] = float(a[j])
                r[f"AP_{c}_sd"] = float(sdv[j])
                r[f"AP_{c}_ci_lo"], r[f"AP_{c}_ci_hi"] = ci(cur, [j])
            for tag, cols in (("mAP5", M5), ("mAP4", M4)):
                r[f"{tag}_mean"] = float(a[cols].mean())
                r[f"{tag}_sd"] = (
                    float(seed_rows(per_seed, proto, t, arm, rs_name,
                                    n_seeds)[tag].std(ddof=1))
                    if mode == MODE_A else np.nan)
                r[f"{tag}_ci_lo"], r[f"{tag}_ci_hi"] = ci(cur, cols)
                r[f"{tag}_margin_vs_escape_reproduced"] = (r[f"{tag}_mean"]
                                                           - esc_point[tag])
                r[f"{tag}_margin_vs_escape_published"] = (r[f"{tag}_mean"]
                                                          - esc_pub[tag])
            rows.append(r)

    # Explicit NOT RUN cells, so a missing fold-matched run is visible in the
    # table rather than inferred from an absent row.
    for t in fm_missing:
        for arm in FM_ARMS:
            for mode in (MODE_A, MODE_B):
                for rs_name, rs_idx in rowsets.items():
                    rows.append({"protocol": PROTO_FM, "transform": t, "arm": arm,
                                 "agg_mode": mode, "row_set": rs_name,
                                 "n_rows": len(rs_idx), "status": "NOT RUN",
                                 "n_seeds": 0})

    agg = pd.DataFrame(rows)
    ord_p = {PROTO_ESC: 0, PROTO_FM: 1, PROTO_FULL: 2}
    ord_t = {t: i for i, t in enumerate(["ESCAPE"] + list(args.transforms))}
    ord_a = {"fold1": 0, "fold2": 1, "ensemble": 2, FULL_ARM: 3}
    agg = agg.sort_values(
        by=["row_set", "agg_mode", "transform", "protocol", "arm"],
        key=lambda s: s.map(ord_t) if s.name == "transform"
        else (s.map(ord_p) if s.name == "protocol"
              else (s.map(ord_a) if s.name == "arm" else s))).reset_index(drop=True)
    agg.to_csv(OUT_DIR / "absolute_scores.csv", index=False)

    # ── console report ───────────────────────────────────────────────────────
    for mode in (MODE_A, MODE_B):
        for rs_name in (rs_sub, rs_full):
            show_absolutes(agg, rs_name, mode,
                           n_sub if rs_name == rs_sub else n_full)
    show_per_label(agg, (rs_sub, rs_full))
    show_margins(agg, rs_sub, rs_full, esc_m5 * 100, pub_m5 * 100)
    checks = manuscript_check(agg, rs_full, rs_sub, esc_m5 * 100)

    # ── machine-readable summary ─────────────────────────────────────────────
    res = {
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/foldmatched_absolutes.py",
        "protocol": (
            "Absolute mAP-5, mAP-4 and per-label AP for every problem transform "
            "under the full-data protocol (one model on fold1+fold2) and the "
            "fold-matched protocol (fold1, fold2 and their probability average), "
            "on the covered-peptide subset and on the whole test fold. Intervals "
            "are percentile bootstrap over test peptides, the resample indices "
            "shared across all arms within a row set; under convention A the "
            "statistic is seed-averaged within each resample. Margins against "
            "the baseline are point estimates only. Cache-only: no model is "
            "fitted and no GPU is used."
        ),
        "scale": "0-100",
        "device": "cpu",
        "seeds": list(args.seeds),
        "transforms": list(args.transforms),
        "n_bootstraps": args.n_bootstraps,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_resamples_shared_across_arms": True,
        "row_sets": {rs_sub: n_sub, rs_full: n_full},
        "agg_mode_A": MODE_A + " (has a sample sd over seeds)",
        "agg_mode_B": MODE_B + " (escape_paired_compare / fold_matched_protocol "
                               "convention; a single number, no sd)",
        "alignment_verified_by": (
            "peptide-Hash join of escape_test_subset_preds.npz against the test "
            "table (all covered hashes matched, ground-truth matrices "
            "bit-identical), plus a seeded row-permutation control on both "
            "prediction stores and SHA-256 verification of every cached matrix"),
        "alignment_mAP5_as_stored": aligned * 100,
        "alignment_mAP5_rows_permuted": scrambled * 100,
        "alignment_mean_label_prevalence_pct": prevalence * 100,
        "escape_reproduced_mAP5_subset": esc_m5 * 100,
        "escape_reproduced_mAP4_subset": esc_m4 * 100,
        "escape_published_mAP5": pub_m5 * 100,
        "escape_published_mAP4_derived": pub_m4 * 100,
        "escape_fold1_only_mAP5": esc_single["fold1"] * 100,
        "escape_fold2_only_mAP5": esc_single["fold2"] * 100,
        "fold_matched_not_run": list(fm_missing),
        "paired_intervals_on_differences": (
            "not computed here; see results/analysis_v2/fold_matched/"
            "fold_matched_vs_escape.csv and results/analysis_v2/escape_repro/"
            "paired_delta_vs_escape.csv"),
        "manuscript_check": checks,
        "outputs": ["absolute_scores.csv", "per_seed_scores.csv",
                    "foldmatched_absolutes.json"],
        "wall_time_s": round(time.time() - t_start, 2),
    }
    (OUT_DIR / "foldmatched_absolutes.json").write_text(
        json.dumps(res, indent=2, default=str))

    say(f"\nwall clock {time.time() - t_start:.1f}s  ->  {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(
        script_name="foldmatched_absolutes.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
