"""
Paired uncertainty and difficulty controls for the next-assay prioritisation table.

That table reports Hit@1 for BR, LP-joint and PCC-joint at m = 0, 1, 2 revealed
positives. Two things are missing from it on its own: (i) the differences between
rankers carry no PAIRED uncertainty statement, so it is unknown whether the gap at
m = 1, or the reversal at m = 2, is real; (ii) eligibility collapses
4,235 -> 1,035 -> 250 and the candidate set 4 -> 3 -> 2 as m grows, so a rising
Hit@1 may be an EASIER TASK on a DIFFERENT population rather than evidence that
conditioning on observed labels helps.

Both are answered without re-fitting any model, by scoring the cached joints and
the cached BR marginals. build_scenarios, permuted_observed, candidates_for,
degenerate_mask and score_scenarios are imported from scripts/pu_next_assay.py, so
the repository holds exactly one definition of the PU protocol.

Parts
  0 / 0b  Row alignment (joints, prediction cache, test table and, when present,
          the ESCAPE prediction subset must index the same peptides in the same
          order), then reproduction of the stored pu_next_assay Hit@1.
  1       Paired bootstrap differences between every pair of arms within each m,
          with the resamples SHARED across arms so the common test-set sampling
          variance cancels.
  2       True conditioning minus the permuted control at each m -- the comparison
          that holds the candidate set, and so the difficulty, fixed -- plus a
          Monte-Carlo stability check over independent donor draws (2b) and a
          diagnostic on the structure of the control itself (2c).
  3       FIXED COHORT: the 250 peptides eligible at m = 2, re-scored at m = 0, 1
          and 2. The population is held constant; only the conditioning and the
          candidate-set size change.
  4       Difficulty bookkeeping: eligible n, candidate-set size, chance rate,
          target composition, each arm's Hit@1 raw and as a gap over chance.

Arms: random (uniform scores, a ranker-independent chance reference); BR (cached
Binary Relevance marginals, which cannot use the observed labels); *-joint (the
joint conditioned on the peptide's own observed positives); *-uncond (the same
joint, peptides and candidate set but NOT conditioned, so joint minus uncond is
the pure effect of conditioning, free of the model-identity confound that BR vs
joint carries); *-perm (the joint conditioned on a DONOR peptide's positive).

THE PERMUTED CONTROL. scripts/pu_next_assay.py documents a defect in the control
used for the original submission and the correction applied at revision: the
permuted arm now removes the labels it conditioned on, exactly as the true arm
does, so both rank L - m candidates at the same chance level. That script is
canonical; this one imports its helpers and mirrors its --permuted_mode flag
rather than keeping a second copy. The default "fixed" is the published revision
behaviour; --permuted_mode broken reproduces the original submission's control.
Part 2c quantifies why the correction was needed: under "broken" a donor label
that differs from the peptide's own revealed label sits in the candidate list at a
conditional posterior of 1.0, is ranked first by construction, and the held-out
target cannot be Hit@1, so

    perm Hit@1 == P(donor set == true revealed set) x real Hit@1 | donor == true

holds exactly. The diagnostic reports both sides. Under "fixed" that identity is
expected to FAIL, because the donor label is no longer a candidate; the failure is
the signature of the correction, not an error.

Metrics. Hit@1: is the held-out target ranked first among the candidates?
anyhit@1: is the TOP-RANKED candidate a true positive, whichever one it is? Hit@1
asks about one *designated* held-out activity, whereas a screener asks "if I run
the single next assay this model recommends, does it come back positive?". On
peptides with several positives the two diverge, so both are reported.

Caveats that matter when reading the output
  * Hit@1 is NOT comparable across m: the candidate set shrinks and the eligible
    population changes. Chance level, eligible n and candidate-set size are on
    every row. The interpretable quantities are the margin over the permuted
    control at FIXED m, and the fixed-cohort progression in part 3.
  * Ties at the target score are resolved optimistically: rank_of_target is
    1 + (scores > target).sum(), which awards rank 1 on a tie.
    scripts/pu_next_assay.py reports the conservative variant; not repeated here.
  * anyhit@1 chance and ceiling are properties of a candidate SET and are computed
    per arm. Under --permuted_mode fixed the permuted arm's candidate set differs
    from the others, so its anyhit@1 chance differs and anyhit@1 differences
    against it are not like-for-like. Hit@1 differences are, since both sets have
    L - m members and both contain the target.
  * The random arm draws once per seed from one RandomState, so the number of
    --seeds changes which draws it gets.

Values this backs, as reported in the manuscript (0-100 scale, 95% percentile
intervals from 2,000 shared resamples):
  PCC-joint minus BR    -0.09 [-0.28, +0.10] at m = 0
                        +1.32 [-0.06, +2.74] at m = 1
                        -0.27 [-1.33, +0.53] at m = 2   (none significant)
  the same at m = 1 on anyhit@1    +3.38 [+2.29, +4.51] (significant)
  PCC-joint minus the permuted control, --permuted_mode fixed
                       +12.27 [+10.37, +14.30] at m = 1
                        +0.40 [ -1.20,  +2.00] at m = 2 (not resolvable)
  the same under --permuted_mode broken, for comparison with the original
  submission       +13.20 [+11.17, +15.33] at m = 1
  fixed cohort of 250 peptides scored at every m: the BR arm's gap over chance
  moves from -17.40 at m = 0 to +40.00 at m = 2.

Cache-only and CPU-only: no model is fitted and no accelerator is touched, so
there is no --device flag. Cap BLAS threads with OMP_NUM_THREADS if needed.

Reads:  results/analysis_v2/prioritization/joints/{lp,pcc}_joint_seed<seed>.npy
        data/preds_prob/ (BR marginals, via src.data.preds_cache)
        data/final/final_test (labels and Hash, via src.data.loader.read_table)
        results/analysis_v2/pu_next_assay/pu_next_assay_summary.csv   (optional)
        results/analysis_v2/escape_repro/escape_test_subset_preds.npz (optional)
Writes: results/analysis_v2/paired_prioritization/ -- creates its own directory.

Usage:
    python scripts/paired_prioritization.py
    python scripts/paired_prioritization.py --permuted_mode broken
    python scripts/paired_prioritization.py --n_bootstraps 5000 --n_perm_draws 50
"""
import argparse
import datetime
import json
import pathlib
import sys

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loader import LABEL_COLS, read_table
from src.data.preds_cache import (
    ANALYSIS_LABELS,
    SEEDS,
    label_indices,
    load_labels,
    load_test_probs,
)
from src.utils import RunLogger
from src.utils.prioritization import condition_joint_multi, rank_of_target

# The PU protocol has exactly one definition, in scripts/pu_next_assay.py.
from scripts.pu_next_assay import (
    build_scenarios,
    candidates_for,
    degenerate_mask,
    permuted_observed,
    score_scenarios,
)

OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "paired_prioritization"
JOINT_DIR = REPO_ROOT / "results" / "analysis_v2" / "prioritization" / "joints"
DATA_DIR = REPO_ROOT / "data" / "final"
DEFAULT_STORED_PU = (REPO_ROOT / "results" / "analysis_v2" / "pu_next_assay"
                     / "pu_next_assay_summary.csv")
DEFAULT_ESCAPE_NPZ = (REPO_ROOT / "results" / "analysis_v2" / "escape_repro"
                      / "escape_test_subset_preds.npz")

CHILD_IDX = label_indices(ANALYSIS_LABELS)      # [0, 1, 2, 3] within LABEL_COLS
L = len(ANALYSIS_LABELS)
MS = (0, 1, 2)
SCALE = 100.0                                   # manuscript 0-100 scale

ARM_ORDER = ["random", "BR", "LP-uncond", "PCC-uncond", "LP-joint", "PCC-joint",
             "LP-perm", "PCC-perm"]
# Printed to stdout; the full pairwise set always goes to the CSV.
KEY_PAIRS = {"LP-joint - BR", "PCC-joint - BR", "PCC-joint - LP-joint",
             "LP-joint - LP-uncond", "PCC-joint - PCC-uncond",
             "LP-perm - LP-joint", "PCC-perm - PCC-joint",
             "LP-uncond - BR", "PCC-uncond - BR"}


# ---------------------------------------------------------------------------
# per-scenario indicators and the shared-resample bootstrap
# ---------------------------------------------------------------------------
def hit_indicator(scores, candidates, targets):
    """0/1 per scenario: is the held-out target ranked first among `candidates`?"""
    tpos = np.array([list(u).index(t) for u, t in zip(candidates, targets)])
    return (rank_of_target(scores, tpos) == 1).astype(np.float64)


def anyhit_indicator(scores, candidates, Y, rows):
    """0/1 per scenario: is the top-ranked candidate a true positive (any one)?"""
    truth = Y[rows[:, None], candidates]
    top = np.argmax(scores, axis=1)      # ties -> lowest column, fixed across arms
    return truth[np.arange(len(scores)), top].astype(np.float64)


def make_counts(n, n_boot, seed):
    """
    (n_boot, n) multiplicity matrix.

    ONE resample set per (cohort, m), shared by every arm, so every difference
    taken from it is paired on the same peptides and the common test-set sampling
    variance cancels.
    """
    rng = np.random.RandomState(seed)
    counts = np.zeros((n_boot, n), dtype=np.float32)
    for b in range(n_boot):
        counts[b] = np.bincount(rng.randint(0, n, n), minlength=n)
    return counts


def boot_means(counts, H):
    """H: (n, n_arms) per-peptide values -> (n_boot, n_arms) resampled means."""
    return (counts @ H) / H.shape[0]


def pct_ci(v, lo=2.5, hi=97.5):
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def two_sided_p(d):
    """Bootstrap two-sided pseudo-p for a difference distribution."""
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def sd_seeds(v):
    """Across-seed SD, ddof=1; NaN when a single seed was requested."""
    return round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else float("nan")


# ---------------------------------------------------------------------------
# Part 0 - alignment verification
# ---------------------------------------------------------------------------
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def verify_alignment(Y4, joints, br_first, seed0, escape_npz):
    """
    Confirm that joints, prediction cache and labels index the same test rows.

    A silent row shift would leave every downstream number plausible but wrong, so
    three independent checks run: the ESCAPE subset's peptide hashes must locate
    rows of the test table whose labels agree cell for cell; each arm's marginal
    AUROC must sit well above chance; and the same marginal with its rows shuffled
    must collapse to ~0.5. The marginal of a conditioned-on-nothing joint must also
    track the corresponding cached marginal closely.
    """
    rep = {}
    df_test = read_table(DATA_DIR / "final_test.csv", columns=["Hash"] + LABEL_COLS)
    rep["final_test_n_rows"] = int(len(df_test))
    rep["final_test_label_positives"] = {c: int(df_test[c].sum()) for c in LABEL_COLS}

    if escape_npz is not None and pathlib.Path(escape_npz).exists():
        z = np.load(escape_npz, allow_pickle=True)
        h_esc = np.asarray(z["hashes"]).astype(str)
        lab_esc = [str(x) for x in np.asarray(z["labels"])]
        y_esc = np.asarray(z["y_true"])
        pos = pd.Index(df_test["Hash"].astype(str)).get_indexer(h_esc)
        rep["escape_hashes_n"] = int(len(h_esc))
        rep["escape_hashes_all_found_in_final_test"] = bool((pos >= 0).all())
        if (pos >= 0).all():
            y_csv = df_test.loc[pos, lab_esc].values
            rep["escape_labels_match_csv_rows"] = bool(np.array_equal(y_csv, y_esc))
            rep["escape_label_mismatch_cells"] = int((y_csv != y_esc).sum())
        rep["escape_label_order"] = lab_esc
    else:
        rep["escape_check"] = (f"skipped: {escape_npz} not present (run "
                               "scripts/escape_inference.py to produce it)")

    rep[f"auroc_BR_cache_seed{seed0}"] = {
        ANALYSIS_LABELS[k]: round(auroc(Y4[:, k], br_first[:, k]), 4)
        for k in range(L)}
    for kind, js in joints.items():
        marg = condition_joint_multi(js[0].astype(np.float64), {}, L)
        rep[f"auroc_{kind}_joint_marginal_seed{seed0}"] = {
            ANALYSIS_LABELS[k]: round(auroc(Y4[:, k], marg[:, k]), 4)
            for k in range(L)}
        perm = np.random.RandomState(0).permutation(len(marg))
        rep[f"auroc_{kind}_joint_ROWSHUFFLED_control_seed{seed0}"] = {
            ANALYSIS_LABELS[k]: round(auroc(Y4[:, k], marg[perm, k]), 4)
            for k in range(L)}
        key = f"corr_{kind}_jointmarg_vs_{kind}_cache_seed{seed0}"
        try:
            cache = load_test_probs([kind.upper()], [seed0])[kind.upper()][0]
            rep[key] = {ANALYSIS_LABELS[k]: round(float(np.corrcoef(
                marg[:, k], cache[:, CHILD_IDX[k]])[0, 1]), 4) for k in range(L)}
        except Exception as exc:                        # pragma: no cover
            rep[key] = f"unavailable: {exc}"
    return rep


# ---------------------------------------------------------------------------
# arm construction
# ---------------------------------------------------------------------------
def permuted_candidates(perm_obs, unobserved, n_scen, mode):
    """
    Candidate set for the permuted arm, per --permuted_mode.

    fixed  : the labels NOT conditioned on, exactly as the true arm does. Callers
             assert that the donor set never contains the target, so the target is
             always inside this set.
    broken : the TRUE arm's candidate set, reproducing the original submission.
    """
    if mode == "broken":
        return unobserved
    cands = candidates_for(perm_obs, n_scen)
    assert cands.shape == unobserved.shape, (cands.shape, unobserved.shape)
    return cands


def build_arms(Y, br, joints, m, scen_m, mode, n_seeds, perm_seed_base,
               random_arm_seed):
    """Score every arm at one m. Returns scores, candidate sets and donor sets."""
    rows, targets, observed, unobserved = scen_m
    n_scen, n_cand = unobserved.shape
    arms, cands = {}, {}

    # BR cannot use the observed labels at all.
    arms["BR"] = [np.take_along_axis(p[rows], unobserved, axis=1) for p in br]
    cands["BR"] = unobserved

    empty = np.zeros((n_scen, 0), dtype=np.int64)
    for kind, js in joints.items():
        k = kind.upper()
        arms[f"{k}-joint"] = [score_scenarios(j, rows, observed, unobserved)
                              for j in js]
        arms[f"{k}-uncond"] = [score_scenarios(j, rows, empty, unobserved)
                               for j in js]
        cands[f"{k}-joint"] = cands[f"{k}-uncond"] = unobserved

    perm_obs = permuted_observed(
        Y, rows, targets, m, np.random.RandomState(perm_seed_base + m))
    n_degenerate, perm_cands = 0, unobserved
    if m > 0:
        n_degenerate = int(degenerate_mask(perm_obs, targets).sum())
        assert n_degenerate == 0, ("donor set contains the target; it would be "
                                   "removed from its own candidate set")
        perm_cands = permuted_candidates(perm_obs, unobserved, n_scen, mode)
        for kind, js in joints.items():
            k = f"{kind.upper()}-perm"
            arms[k] = [score_scenarios(j, rows, perm_obs, perm_cands) for j in js]
            cands[k] = perm_cands

    rngr = np.random.RandomState(random_arm_seed)       # chance reference
    arms["random"] = [rngr.rand(n_scen, n_cand) for _ in range(n_seeds)]
    cands["random"] = unobserved
    return arms, cands, perm_obs, n_degenerate


def control_diagnostic(scen, hits, masks, perm_obs_store, mode, models):
    """
    Part 2c - is the permuted control destroying information, or just crippled?

    See the module docstring. The identity columns agree exactly under
    --permuted_mode broken and are expected to disagree under fixed.
    """
    out = []
    for m in sorted(perm_obs_store):
        rows, targets, observed, unobserved = scen[m]
        pobs = perm_obs_store[m]
        same = np.array([set(a.tolist()) == set(b.tolist())
                         for a, b in zip(observed, pobs)])
        inside = np.array([len(set(b.tolist()) & set(u.tolist())) > 0
                           for b, u in zip(pobs, unobserved)])
        for cohort in ("full", "cohort"):
            msk = masks[(cohort, m)]
            for kind in models:
                if f"{kind}-perm" not in hits[m]:
                    continue
                hp = hits[m][f"{kind}-perm"].mean(axis=0)
                hr = hits[m][f"{kind}-joint"].mean(axis=0)
                s_, i_ = same & msk, (~same) & msk

                def mean_or_nan(v, sel):
                    return round(float(v[sel].mean() * SCALE), 4) if sel.sum() \
                        else float("nan")

                out.append({
                    "permuted_mode": mode, "cohort": cohort, "m": m,
                    "model": kind, "n": int(msk.sum()),
                    "frac_donor_set_equals_true_observed":
                        round(float(same[msk].mean()), 4),
                    "frac_donor_label_inside_true_candidate_set":
                        round(float(inside[msk].mean()), 4),
                    "perm_hit@1_when_donor_equals_true": mean_or_nan(hp, s_),
                    "perm_hit@1_when_donor_differs": mean_or_nan(hp, i_),
                    "real_hit@1_when_donor_equals_true": mean_or_nan(hr, s_),
                    "real_hit@1_when_donor_differs": mean_or_nan(hr, i_),
                    "n_donor_equals_true": int(s_.sum()),
                    "n_donor_differs": int(i_.sum()),
                    "identity_predicted_perm_hit@1": round(float(
                        same[msk].mean() *
                        (hr[s_].mean() if s_.sum() else 0.0) * SCALE), 4),
                    "identity_actual_perm_hit@1":
                        round(float(hp[msk].mean() * SCALE), 4),
                })
    df = pd.DataFrame(out)
    if len(df):
        df["identity_abs_error"] = (df["identity_predicted_perm_hit@1"] -
                                    df["identity_actual_perm_hit@1"]).abs().round(6)
    return df


# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--permuted_mode", choices=("fixed", "broken"), default="fixed",
                    help="fixed: the permuted arm ranks the labels it did NOT "
                         "condition on (the published revision). broken: the "
                         "original submission's behaviour. Mirrors the flag of "
                         "scripts/pu_next_assay.py.")
    ap.add_argument("--boot_seed", type=int, default=42,
                    help="base seed for the shared resamples; (cohort, m) uses "
                         "boot_seed + 1000*m, +500000 for the fixed cohort")
    ap.add_argument("--perm_seed_base", type=int, default=1234,
                    help="donor-draw seed base; the draw uses perm_seed_base + m, "
                         "as in scripts/pu_next_assay.py")
    ap.add_argument("--n_perm_draws", type=int, default=20,
                    help="extra donor draws for the Monte-Carlo stability check "
                         "(part 2b); 0 disables it")
    ap.add_argument("--perm_draw_seed_base", type=int, default=777000,
                    help="seed base for the extra draws; draw d at m uses "
                         "perm_draw_seed_base + 100*m + d")
    ap.add_argument("--random_arm_seed", type=int, default=99,
                    help="seed for the uniform-score chance-reference arm")
    ap.add_argument("--stored_pu", type=pathlib.Path, default=DEFAULT_STORED_PU,
                    help="pu_next_assay summary CSV for part 0b; skipped if absent")
    ap.add_argument("--escape_npz", type=pathlib.Path, default=DEFAULT_ESCAPE_NPZ,
                    help="ESCAPE prediction subset for part 0; skipped if absent")
    return ap.parse_args()


def load_inputs(seeds):
    """Labels, cached BR marginals and cached joints, with sanity checks."""
    _, Y5 = load_labels()
    Y = Y5[:, CHILD_IDX].astype(np.int64)
    br = [p[:, CHILD_IDX].astype(np.float64)
          for p in load_test_probs(["BR"], seeds)["BR"]]
    joints = {k: [np.load(JOINT_DIR / f"{k}_joint_seed{s}.npy") for s in seeds]
              for k in ("lp", "pcc")
              if all((JOINT_DIR / f"{k}_joint_seed{s}.npy").exists() for s in seeds)}
    if not joints:
        raise FileNotFoundError(
            f"No cached joints for seeds {seeds} under {JOINT_DIR}. They are the "
            "same files scripts/pu_next_assay.py reads.")
    for k, js in joints.items():
        for s, j in zip(seeds, js):
            rs = j.astype(np.float64).sum(axis=1)
            assert np.allclose(rs, 1.0, atol=1e-4), (k, s, rs.min(), rs.max())
    print(f"Y_test {Y.shape}   BR cache {br[0].shape}   "
          f"joints {[(k, v[0].shape) for k, v in joints.items()]}", flush=True)
    print(f"joint rows sum to 1 (atol 1e-4) for all {len(joints) * len(seeds)} "
          "files: OK", flush=True)
    return Y, br, joints


def reproduction_check(hits, stored_pu, mode):
    """
    Part 0b - recomputed Hit@1 must match the stored pu_next_assay run.

    The permuted arms are reported separately from the rest. A stored CSV written
    before --permuted_mode existed has no such column, so its permuted rows may
    have come from the other mode; the two groups then disagree by exactly the
    correction rather than by a reproduction failure, and conflating them would
    hide a genuine mismatch in the arms that must agree to machine precision.
    """
    repro = {}
    if stored_pu is None or not pathlib.Path(stored_pu).exists():
        print(f"\nPROTOCOL REPRODUCTION skipped: {stored_pu} not present "
              "(run scripts/pu_next_assay.py to produce it)")
        return repro
    st = pd.read_csv(stored_pu)
    tagged = "permuted_mode" in st.columns
    n_rows_all = len(st)
    if tagged:
        st = st[st["permuted_mode"] == mode]
    if len(st) == 0:
        # Guard against a vacuous PASS. With no surviving rows every lookup
        # below falls through, repro stays empty, and the worst difference
        # defaults to 0.0 -- which prints exactly like a perfect reproduction
        # while having compared nothing at all.
        print(f"\nPROTOCOL REPRODUCTION NOT CHECKED: {stored_pu} has "
              f"{n_rows_all} rows but none with permuted_mode={mode!r}. "
              "Nothing was compared. Re-run scripts/pu_next_assay.py with "
              f"--permuted_mode {mode} to produce a file this can check "
              "against.")
        return {"_status": "not_checked",
                "_reason": f"no stored rows with permuted_mode={mode}",
                "_stored_rows_before_filter": n_rows_all}
    for m in MS:
        for name in hits[m]:
            row = st[(st.m == m) & (st.ranker == name)]
            if len(row) != 1:
                continue            # the random and *-uncond arms are not stored
            stored, mine = float(row["hit@1"].iloc[0]), float(hits[m][name].mean())
            repro[f"m{m}_{name}"] = {"stored": round(stored, 6),
                                     "recomputed": round(mine, 6),
                                     "abs_diff": round(abs(mine - stored), 8)}

    def worst(keys):
        return max((repro[k]["abs_diff"] for k in keys), default=0.0)

    perm_keys = [k for k in repro if k.endswith("-perm")]
    other_keys = [k for k in repro if k not in perm_keys]
    if not other_keys:
        # The non-permuted arms are the ones that must agree to machine
        # precision. If none of them matched a stored row, there is no
        # reproduction evidence here, whatever the permuted arms did.
        print(f"\nPROTOCOL REPRODUCTION NOT CHECKED: {stored_pu} matched no "
              "non-permuted arm (BR, LP-joint, PCC-joint at m = 0, 1, 2). "
              "Nothing was verified to machine precision.")
        repro["_status"] = "not_checked"
        repro["_reason"] = "no non-permuted arm matched a stored row"
        return repro
    repro["_worst_abs_diff_non_permuted_arms"] = worst(other_keys)
    repro["_worst_abs_diff_permuted_arms"] = worst(perm_keys)
    repro["_stored_file_tags_permuted_mode"] = bool(tagged)
    print(f"\nPROTOCOL REPRODUCTION vs {stored_pu} (permuted_mode={mode}): "
          f"{len(other_keys)} non-permuted cells, worst |recomputed - stored| "
          f"Hit@1 = {worst(other_keys):.2e}; {len(perm_keys)} permuted cells, "
          f"worst = {worst(perm_keys):.2e}")
    if perm_keys and not tagged:
        print("  NOTE: the stored file has no permuted_mode column, so its "
              "permuted rows predate the correction documented in "
              "scripts/pu_next_assay.py. A non-zero permuted difference here is "
              "that correction, not a reproduction failure.")
    return repro


def build_cohort_masks(scen, meta):
    """
    Part 3 - the fixed cohort is the peptides eligible at m = 2.

    The target is the peptide's lowest-prevalence positive and does not depend on
    m, so the cohort must be the same peptides with the same targets at every m.
    Otherwise part 3 is not a fixed-cohort comparison at all, so it is asserted.
    """
    cohort_rows = scen[2][0]
    cohort_set = set(int(r) for r in cohort_rows)
    masks = {("full", m): np.ones(meta[m]["n_eligible"], bool) for m in MS}
    masks.update({("cohort", m): np.array([int(r) in cohort_set for r in scen[m][0]])
                  for m in MS})
    ref = None
    for m in MS:
        assert masks[("cohort", m)].sum() == len(cohort_rows), m
        rr, tg = scen[m][0][masks[("cohort", m)]], scen[m][1][masks[("cohort", m)]]
        if ref is None:
            ref = (rr, tg)
        else:
            assert np.array_equal(rr, ref[0]) and np.array_equal(tg, ref[1]), m
    print(f"\nFixed cohort = peptides eligible at m=2: n = {len(cohort_rows)}; "
          "rows and targets identical across m = 0, 1, 2: OK")
    return masks, len(cohort_rows)


def tabulate(Y, scen, hits, hits_any, cands_by_m, perm_hits, masks, meta, args):
    """Parts 1, 2, 2b and 4: per-arm metrics, paired differences, MC stability."""
    mode = args.permuted_mode
    rows_metric, rows_pair, rows_mc = [], [], []
    for cohort in ("full", "cohort"):
        for m in MS:
            msk = masks[(cohort, m)]
            rows, targets = scen[m][0], scen[m][1]
            chance, n = meta[m]["chance_hit@1"], int(msk.sum())
            counts = make_counts(n, args.n_bootstraps, args.boot_seed + 1000 * m +
                                 (0 if cohort == "full" else 500000))
            present = [a for a in ARM_ORDER if a in hits[m]]
            H = np.stack([hits[m][a][:, msk].mean(axis=0) for a in present], axis=1)
            HA = np.stack([hits_any[m][a][:, msk].mean(axis=0) for a in present],
                          axis=1)
            bm, bma = boot_means(counts, H), boot_means(counts, HA)
            tgt_counts = {ANALYSIS_LABELS[t]: int((targets[msk] == t).sum())
                          for t in range(L) if (targets[msk] == t).sum() > 0}

            for ai, a in enumerate(present):
                # anyhit chance and ceiling belong to THIS arm's candidate set,
                # which differs for the permuted arm under --permuted_mode fixed.
                truth = Y[rows[:, None], cands_by_m[m][a]][msk]
                anychance = float(truth.mean()) * SCALE     # random pick of one
                ps = hits[m][a][:, msk].mean(axis=1) * SCALE
                psa = hits_any[m][a][:, msk].mean(axis=1) * SCALE
                lo, hi = pct_ci(bm[:, ai] * SCALE)
                alo, ahi = pct_ci(bma[:, ai] * SCALE)
                rows_metric.append({
                    "permuted_mode": mode, "cohort": cohort, "m": m, "arm": a,
                    "n_eligible": n,
                    "n_candidates": int(cands_by_m[m][a].shape[1]),
                    "chance_hit@1": round(chance * SCALE, 4),
                    "hit@1_mean": round(float(ps.mean()), 4),
                    "hit@1_sd_seeds_ddof1": sd_seeds(ps),
                    "hit@1_boot_lo": round(lo, 4), "hit@1_boot_hi": round(hi, 4),
                    "gap_over_chance": round(float(ps.mean() - chance * SCALE), 4),
                    "anyhit@1_mean": round(float(psa.mean()), 4),
                    "anyhit@1_sd_seeds_ddof1": sd_seeds(psa),
                    "anyhit@1_boot_lo": round(alo, 4),
                    "anyhit@1_boot_hi": round(ahi, 4),
                    "anyhit@1_chance": round(anychance, 4),
                    "anyhit@1_gap_over_chance": round(float(psa.mean() - anychance), 4),
                    "anyhit@1_ceiling": round(
                        float((truth.sum(axis=1) > 0).mean()) * SCALE, 4),
                    "mean_n_positive_candidates": round(
                        float(truth.sum(axis=1).mean()), 4),
                    "hit@1_per_seed": [round(float(v), 4) for v in ps],
                    "anyhit@1_per_seed": [round(float(v), 4) for v in psa],
                    "target_composition": json.dumps(tgt_counts),
                })

            # Parts 1 and 2: every pairwise paired difference, shared resamples.
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    a, b = present[i], present[j]
                    d = (bm[:, j] - bm[:, i]) * SCALE                # b - a
                    da = (bma[:, j] - bma[:, i]) * SCALE
                    lo, hi = pct_ci(d)
                    alo, ahi = pct_ci(da)
                    psd = (hits[m][b][:, msk].mean(axis=1) -
                           hits[m][a][:, msk].mean(axis=1)) * SCALE
                    rows_pair.append({
                        "permuted_mode": mode, "cohort": cohort, "m": m,
                        "comparison": f"{b} - {a}", "n_eligible": n, "paired": True,
                        "delta_hit@1": round(
                            float((H[:, j] - H[:, i]).mean()) * SCALE, 4),
                        "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                        "sd_seeds_ddof1": sd_seeds(psd),
                        "boot_p_two_sided": round(two_sided_p(d), 4),
                        "significant_95": bool(lo > 0 or hi < 0),
                        "delta_anyhit@1": round(
                            float((HA[:, j] - HA[:, i]).mean()) * SCALE, 4),
                        "anyhit_ci_lo": round(alo, 4), "anyhit_ci_hi": round(ahi, 4),
                        "anyhit_significant_95": bool(alo > 0 or ahi < 0),
                        "delta_per_seed": [round(float(v), 4) for v in psd],
                    })

            # Part 2b: Monte-Carlo stability of the control over donor draws.
            for key, draws in perm_hits.get(m, {}).items():
                vals = [float(np.mean(ph[:, msk])) * SCALE for ph in draws]
                realv = float(np.mean(
                    hits[m][key.replace("-perm", "-joint")][:, msk])) * SCALE
                rows_mc.append({
                    "permuted_mode": mode, "cohort": cohort, "m": m, "arm": key,
                    "n_perm_draws": len(vals),
                    "perm_hit@1_canonical_draw": round(
                        float(np.mean(hits[m][key][:, msk])) * SCALE, 4),
                    "perm_hit@1_mean_over_draws": round(float(np.mean(vals)), 4),
                    "perm_hit@1_sd_over_draws_ddof1": sd_seeds(vals),
                    "perm_hit@1_min": round(float(np.min(vals)), 4),
                    "perm_hit@1_max": round(float(np.max(vals)), 4),
                    "real_hit@1": round(realv, 4),
                    "margin_mean_over_draws": round(float(realv - np.mean(vals)), 4),
                })
    return (pd.DataFrame(rows_metric), pd.DataFrame(rows_pair),
            pd.DataFrame(rows_mc))


def report(df_metric, df_pair, df_permdiag, df_mc, n_cohort, mode):
    """Human-readable summary; the CSVs carry the full tables."""
    pd.set_option("display.width", 250)
    for cohort in ("full", "cohort"):
        note = ("all eligible peptides at each m" if cohort == "full"
                else f"the {n_cohort} peptides eligible at m=2, fixed")
        print("\n" + "=" * 100)
        print(f"  PART 4 - DIFFICULTY BOOKKEEPING, cohort = {cohort} ({note})")
        print("=" * 100)
        sub = df_metric[df_metric.cohort == cohort]
        print(sub[["m", "arm", "n_eligible", "n_candidates", "chance_hit@1",
                   "hit@1_mean", "hit@1_sd_seeds_ddof1", "hit@1_boot_lo",
                   "hit@1_boot_hi", "gap_over_chance", "anyhit@1_chance",
                   "anyhit@1_mean", "anyhit@1_boot_lo", "anyhit@1_boot_hi",
                   "anyhit@1_ceiling"]].to_string(index=False))
        for m in MS:
            print(f"    targets at m={m}: "
                  f"{sub[sub.m == m].iloc[0]['target_composition']}")

        print(f"\n  PARTS 1 & 2 - paired differences, shared resamples "
              f"(key comparisons; full set in paired_differences.csv)")
        key = df_pair[(df_pair.cohort == cohort) &
                      (df_pair.comparison.isin(KEY_PAIRS))]
        print(key[["m", "comparison", "n_eligible", "delta_hit@1", "ci_lo", "ci_hi",
                   "boot_p_two_sided", "significant_95", "delta_anyhit@1",
                   "anyhit_ci_lo", "anyhit_ci_hi",
                   "anyhit_significant_95"]].to_string(index=False))

    if len(df_permdiag):
        print("\n" + "=" * 100)
        print(f"  PART 2c - DIAGNOSTIC on the permuted control (mode={mode})")
        print("=" * 100)
        print(df_permdiag.to_string(index=False))
        print("  identity_abs_error is ~0 by construction under 'broken' and is "
              "expected to be non-zero under 'fixed'.")
    if len(df_mc):
        print("\n" + "=" * 100)
        print("  PART 2b - permutation Monte-Carlo stability (0-100)")
        print("=" * 100)
        print(df_mc.to_string(index=False))


def headline_numbers(df_pair, df_metric, models):
    """The quantities the manuscript quotes, read back out of the tables."""
    def pick(m, comparison, field):
        r = df_pair[(df_pair.cohort == "full") & (df_pair.m == m) &
                    (df_pair.comparison == comparison)]
        return None if len(r) == 0 else float(r.iloc[0][field])

    out = {}
    for kind in models:
        for m in MS:
            vs_br = f"{kind}-joint - BR"
            out[f"full_m{m}_{kind}joint_minus_BR_hit1"] = {
                "delta": pick(m, vs_br, "delta_hit@1"),
                "ci_lo": pick(m, vs_br, "ci_lo"), "ci_hi": pick(m, vs_br, "ci_hi")}
            out[f"full_m{m}_{kind}joint_minus_BR_anyhit1"] = {
                "delta": pick(m, vs_br, "delta_anyhit@1"),
                "ci_lo": pick(m, vs_br, "anyhit_ci_lo"),
                "ci_hi": pick(m, vs_br, "anyhit_ci_hi")}
            # The table stores perm - joint; the manuscript quotes joint - perm,
            # so the sign flips and the interval endpoints swap.
            vs_perm = f"{kind}-perm - {kind}-joint"
            d = pick(m, vs_perm, "delta_hit@1")
            if d is not None:
                out[f"full_m{m}_{kind}joint_minus_perm_hit1"] = {
                    "delta": round(-d, 4),
                    "ci_lo": round(-pick(m, vs_perm, "ci_hi"), 4),
                    "ci_hi": round(-pick(m, vs_perm, "ci_lo"), 4)}
    out["fixed_cohort_gap_over_chance"] = {
        f"m{int(r['m'])}_{r['arm']}": float(r["gap_over_chance"])
        for _, r in df_metric[df_metric.cohort == "cohort"].iterrows()}
    return out


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = args.permuted_mode
    print(f"permuted_mode={mode}   seeds={args.seeds}   "
          f"n_bootstraps={args.n_bootstraps}", flush=True)

    Y, br, joints = load_inputs(args.seeds)
    models = [k.upper() for k in joints]
    align = verify_alignment(Y, joints, br[0], args.seeds[0], args.escape_npz)
    print("\nALIGNMENT VERIFICATION\n" + json.dumps(align, indent=2), flush=True)

    scen, hits, hits_any, cands_by_m = {}, {}, {}, {}
    perm_hits, perm_obs_store, meta, degen = {}, {}, {}, {}
    for m in MS:
        scen[m] = build_scenarios(Y, m)
        rows, targets, observed, unobserved = scen[m]
        n_scen, n_cand = unobserved.shape
        # build_scenarios' candidate set must be the complement of the revealed
        # set, which is the same rule the permuted arm applies to the donor set.
        assert np.array_equal(candidates_for(observed, n_scen), unobserved)
        meta[m] = {"n_eligible": int(n_scen), "n_candidates": int(n_cand),
                   "chance_hit@1": 1.0 / n_cand}
        print(f"\nm={m}: eligible={n_scen}  candidates={n_cand}  "
              f"chance={1.0 / n_cand:.4f}", flush=True)

        arms, cands, perm_obs, degen[m] = build_arms(
            Y, br, joints, m, scen[m], mode, len(args.seeds),
            args.perm_seed_base, args.random_arm_seed)
        cands_by_m[m] = cands
        if m > 0:
            perm_obs_store[m] = perm_obs

        hits[m] = {a: np.stack([hit_indicator(sc, cands[a], targets) for sc in mats])
                   for a, mats in arms.items()}          # (n_seeds, n_scenarios)
        hits_any[m] = {a: np.stack([anyhit_indicator(sc, cands[a], Y, rows)
                                    for sc in mats]) for a, mats in arms.items()}

        # Part 2b: independent donor draws, for Monte-Carlo stability.
        if m > 0 and args.n_perm_draws > 0:
            perm_hits[m] = {}
            for d in range(args.n_perm_draws):
                po = permuted_observed(Y, rows, targets, m, np.random.RandomState(
                    args.perm_draw_seed_base + 100 * m + d))
                assert int(degenerate_mask(po, targets).sum()) == 0
                pc = permuted_candidates(po, unobserved, n_scen, mode)
                for kind, js in joints.items():
                    perm_hits[m].setdefault(f"{kind.upper()}-perm", []).append(
                        np.stack([hit_indicator(score_scenarios(j, rows, po, pc),
                                                pc, targets) for j in js]))

    repro = reproduction_check(hits, args.stored_pu, mode)
    masks, n_cohort = build_cohort_masks(scen, meta)
    df_permdiag = control_diagnostic(scen, hits, masks, perm_obs_store, mode, models)
    df_metric, df_pair, df_mc = tabulate(Y, scen, hits, hits_any, cands_by_m,
                                         perm_hits, masks, meta, args)
    report(df_metric, df_pair, df_permdiag, df_mc, n_cohort, mode)

    df_metric.to_csv(OUT_DIR / "prioritization_arms.csv", index=False)
    df_pair.to_csv(OUT_DIR / "paired_differences.csv", index=False)
    if len(df_mc):
        df_mc.to_csv(OUT_DIR / "permutation_mc.csv", index=False)
    if len(df_permdiag):
        df_permdiag.to_csv(OUT_DIR / "permuted_control_diagnostic.csv", index=False)

    (OUT_DIR / "paired_prioritization.json").write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/paired_prioritization.py",
        "protocol": ("hold out the lowest-prevalence positive as target; reveal "
                     "the m highest-prevalence remaining positives; rank the "
                     "candidates. The permuted control conditions on a donor "
                     "peptide's positive instead. Protocol helpers are imported "
                     "from scripts/pu_next_assay.py."),
        "bootstrap": ("paired percentile bootstrap over eligible peptides; one "
                      "resample set per (cohort, m), shared across all arms"),
        "scale": "0-100",
        "preds_cache": "data/preds_prob/ (see MANIFEST.json)",
        "joints": str(JOINT_DIR.relative_to(REPO_ROOT)),
        "labels": ANALYSIS_LABELS,
        "seeds": args.seeds,
        "n_bootstraps": args.n_bootstraps,
        "boot_seed": args.boot_seed,
        "permuted_mode": mode,
        "perm_seed_base": args.perm_seed_base,
        "n_perm_draws": args.n_perm_draws,
        "perm_draw_seed_base": args.perm_draw_seed_base,
        "random_arm_seed": args.random_arm_seed,
        "degenerate_scenarios_donor_label_equals_target": degen,
        "fixed_cohort_n": n_cohort,
        "device": "cpu (cache-only; no model is fitted)",
        "alignment_verification": align,
        "protocol_reproduction_vs_stored": repro,
        "headline": headline_numbers(df_pair, df_metric, models),
    }, indent=2, default=float))

    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(
        script_name="paired_prioritization.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
