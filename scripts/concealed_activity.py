"""
How the concealed activity is chosen in the PU next-assay analysis, and what it costs.

A referee asked how the concealed ("target") activity was selected in §3.6: all 77
antiparasitic test positives appear as targets, but only 2,157 of the 3,187
antibacterial ones do, which looks like a non-uniform selection.

It is not a draw at all. `scripts/pu_next_assay.build_scenarios` conceals the
peptide's LOWEST-prevalence confirmed activity under the fixed order Antibacterial >
Antifungal > Antiviral > Antiparasitic. The rule is deterministic and identical
across seeds, and it is the least favourable choice, since the rarer activities are
the harder ones to rank. Antibacterial is therefore concealed only for the peptides
carrying no rarer confirmed activity, while antiparasitic, being last in the order,
is concealed whenever present. That follows from the ordering, not from the
k-distribution: most antiparasitic positives also carry another activity, so "all 77"
is not explained by them having nothing else to conceal.

What is computed:

  1. Protocol confirmation: the selection function quoted verbatim from the shipped
     source via `inspect`, scanned for any RNG token, and re-run with the global
     numpy seed set to each model seed, which leaves the scenario arrays identical.
  2. Observed vs uniform: per-activity target counts against what a uniform
     per-peptide draw would give, with a chi-square goodness-of-fit test, exact
     per-activity z-scores, and three simulated uniform draws for reference. A
     closed-form check confirms the rule reproduces the observed counts exactly,
     activity a being the target iff a is present and no rarer activity is. This is
     the part that answers the referee.
  3. The distribution of k (confirmed activities per peptide) over the eligible
     peptides, overall and conditional on carrying each activity.
  4. Seed sensitivity, separately for the model seeds and for a counterfactual
     uniform draw, so the two sources of variation are not conflated.
  5. Robustness run: §3.6 repeated with EVERY confirmed activity concealed in turn
     ("all_targets") against the published rule ("baseline"), reporting Hit@1, MRR
     and pooled PU-AP under both weightings, with paired cluster-bootstrap 95%
     percentile intervals.

Backs §2.10 (the selection rule) and the §3.6 sentence "Concealing every confirmed
activity in turn rather than only the rarest raises Hit@1 from 70.89 to 80.62 at
m = 0, from 73.33 to 86.22 at m = 1 and from 90.00 to 96.06 at m = 2 on the same
peptides, so the figures above are a floor." Those are BR Hit@1: baseline per
evaluation (one evaluation per peptide there, so the weightings coincide) against
all_targets per peptide.

WEIGHTING. Under all_targets a peptide with k confirmed activities contributes k
evaluations, so per-evaluation pooling silently reweights towards multi-activity
peptides. Both weightings are reported for every row; only the per-peptide one keeps
the peptide as the unit and so is comparable to the baseline arm.

PERMUTED CONTROL. The *-perm arms use the CORRECTED candidate set of
scripts/pu_next_assay.py: the permuted arm ranks the labels it did not condition on,
so a donor label cannot be forced to a posterior of exactly 1.0 and ranked first by
construction. That script documents the defect and offers --permuted_mode broken to
reproduce the original submission. No manuscript number depends on the permuted
values reported here.

Reads data/final/final_{fold1,fold2,test}.{parquet,csv} -- all three, because
src.data.preds_cache.load_labels() builds the label matrix from the full split and
raises if any is missing -- the cached BR probabilities under data/preds_prob/
(load_test_probs re-verifies each run's stored SHA-256), and the LP/PCC joints under
results/analysis_v2/prioritization/joints/, which scripts/assay_prioritization.py
writes with --fit_lp --fit_pcc. A joint family whose per-seed files are absent is
skipped, exactly as scripts/pu_next_assay.py does; with no joints at all the BR rows,
which carry the quoted figures, still compute. The
hash-level alignment check against the ESCAPE test-subset npz is skipped with a note
when that file has not been produced.

Writes to results/analysis_v2/concealed_activity/ — creates new files, overwrites
nothing elsewhere. Cache-only: no model inference, no GPU, CPU throughout.

Usage:
    python scripts/concealed_activity.py
    python scripts/concealed_activity.py --n_bootstraps 5000
    python scripts/concealed_activity.py --ms 0 1 --draw_seeds 1 2 3 4 5
"""
import argparse
import datetime
import inspect
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table
from src.data.preds_cache import (
    ANALYSIS_LABELS,
    SEEDS,
    label_indices,
    load_labels,
    load_test_probs,
)
from src.utils import RunLogger
from src.utils import prioritization as prioritization_mod
from src.utils.prioritization import (
    average_precision_flat,
    condition_joint_multi,
    rank_of_target,
)

# The baseline arm IS the published protocol, imported rather than reimplemented so
# the two cannot drift apart. scripts/collate_benchmark.py imports across scripts the
# same way.
from scripts.pu_next_assay import (
    PREVALENCE_ORDER,
    build_scenarios,
    candidates_for,
    degenerate_mask,
    permuted_observed,
    score_scenarios,
)

OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "concealed_activity"
JOINT_DIR = REPO_ROOT / "results" / "analysis_v2" / "prioritization" / "joints"
DATA_DIR = REPO_ROOT / "data" / "final"
ESCAPE_NPZ = (REPO_ROOT / "results" / "analysis_v2" / "escape_repro"
              / "escape_test_subset_preds.npz")

CHILD_IDX = label_indices(ANALYSIS_LABELS)
L = len(ANALYSIS_LABELS)
BASELINE_ARM = "baseline_lowest_prevalence"
ALLTARGETS_ARM = "all_targets"
ARMS = (BASELINE_ARM, ALLTARGETS_ARM)

# Fixed row permutation for the joint-alignment control. Not a knob: its only job is
# to be a different ordering of the same rows.
ALIGN_CONTROL_SEED = 0


# ── verification ─────────────────────────────────────────────────────────────────
def verify_alignment(Y5, Y, joints, br, escape_npz):
    """
    Row alignment between the test table, the prediction cache and the joints.

    Three independent checks, all of which must pass before any number below means
    anything:

      (a) hashes. The ESCAPE test-subset npz carries peptide hashes; mapping them to
          positional rows of final_test must recover exactly the labels that file
          stores. Skipped when the npz is absent (it needs a GPU run of
          scripts/escape_inference.py --mode test_subset).
      (b) joints. The unconditional marginal of each joint must discriminate the
          positional labels, and a row-permuted copy of that same marginal must not.
          A joint misaligned with the labels would look like the permuted control.
          Joint rows must also sum to one.
      (c) counts. Per-label test positives, reported so they can be read against the
          manuscript's own counts rather than assumed.
    """
    out = {}
    hashes = read_table(DATA_DIR / "final_test.csv", columns=["Hash"])["Hash"].values
    out["n_test_rows_table"] = int(len(hashes))
    out["n_test_rows_labels"] = int(Y5.shape[0])
    out["n_test_rows_br"] = int(br[0].shape[0])

    escape_npz = pathlib.Path(escape_npz)
    if escape_npz.exists():
        z = np.load(escape_npz, allow_pickle=True)
        e_hash, e_y = z["hashes"], z["y_true"]
        idx = pd.Series(np.arange(len(hashes)), index=hashes).reindex(e_hash).values
        out["escape_hashes_all_found"] = bool(~pd.isna(idx).any())
        out["escape_n_hashes"] = int(len(e_hash))
        out["escape_labels_match_table"] = bool(
            np.array_equal(Y5[idx.astype(int)], e_y.astype(Y5.dtype)))
    else:
        out["escape_check"] = f"skipped: {escape_npz.name} not present"

    perm = np.random.RandomState(ALIGN_CONTROL_SEED).permutation(len(Y))
    for kind, js in joints.items():
        j = js[0].astype(np.float64)
        out[f"n_test_rows_joint_{kind}"] = int(j.shape[0])
        marg = condition_joint_multi(j, {}, L)          # unconditional marginals
        for k, lab in enumerate(ANALYSIS_LABELS):
            out[f"auc_{kind}_aligned_{lab}"] = float(roc_auc_score(Y[:, k], marg[:, k]))
            out[f"auc_{kind}_rowpermuted_{lab}"] = float(
                roc_auc_score(Y[:, k], marg[perm, k]))
        out[f"{kind}_rows_sum_to_one_max_abs_dev"] = float(np.abs(j.sum(axis=1) - 1).max())
    for k, lab in enumerate(ANALYSIS_LABELS):
        out[f"auc_br_aligned_{lab}"] = float(roc_auc_score(Y[:, k], br[0][:, k]))
    for k, lab in enumerate(LABEL_COLS):
        out[f"test_positives_{lab}"] = int(Y5[:, k].sum())
    return out


def protocol_confirmation(Y, seeds):
    """
    Confirm the selection rule is deterministic, directly from the shipped source.

    Quotes the two scenario builders in the repository verbatim, checks the one that
    chooses the concealed activity for any RNG token, and re-runs it with the global
    numpy seed set to each model seed in turn. Were the selection a draw, the
    scenario arrays would differ between those runs.
    """
    src = inspect.getsource(build_scenarios)
    tokens = sorted(t for t in ("rand", "rng", "shuffle", "choice", "seed") if t in src)

    ref = build_scenarios(Y, 0)
    same = True
    for s in seeds:
        np.random.seed(s)                       # deliberately perturb global RNG state
        same &= all(np.array_equal(a, b)
                    for a, b in zip(ref, build_scenarios(Y, 0)))
    return {
        "rule": ("deterministic: the target is the peptide's LOWEST-prevalence "
                 "confirmed activity under the fixed order Antibacterial > "
                 "Antifungal > Antiviral > Antiparasitic; the revealed set is the m "
                 "highest-prevalence of the rest"),
        "is_random_draw": False,
        "prevalence_order": list(PREVALENCE_ORDER),
        "only_rng_in_pu_next_assay": (
            "np.random.RandomState(perm_seed_base + m), used ONLY for the permuted "
            "donor control, never for target selection"),
        "rng_tokens_in_build_scenarios": tokens,
        "build_scenarios_contains_rng": bool(tokens),
        "selection_identical_under_global_seeds": bool(same),
        "global_seeds_tested": list(seeds),
        "code_pu_next_assay_build_scenarios": src,
        "code_src_utils_prioritization_build_scenarios": inspect.getsource(
            prioritization_mod.build_scenarios),
    }


# ── evaluation ───────────────────────────────────────────────────────────────────
def eval_vectors(scores, candidates, targets):
    """
    Per-evaluation Hit@1 and reciprocal rank, plus tie bookkeeping.

    rank_of_target is 1 + (scores > target).sum(), which awards rank 1 on a tie, so
    the number of evaluations tied at the target is reported alongside rather than
    left implicit.
    """
    tpos = np.array([list(u).index(t) for u, t in zip(candidates, targets)])
    rank = rank_of_target(scores, tpos)
    tgt = scores[np.arange(len(scores)), tpos][:, None]
    n_tied = int(((scores == tgt).sum(axis=1) > 1).sum()) if len(scores) else 0
    return (rank == 1).astype(np.float64), 1.0 / rank, n_tied


def rank_matrices(br, joints, rows, observed, candidates):
    """Seed-wise candidate score matrices for BR and each available joint family."""
    mats = {"BR": [np.take_along_axis(p[rows], candidates, axis=1) for p in br]}
    for kind, js in joints.items():
        mats[f"{kind.upper()}-joint"] = [
            score_scenarios(j, rows, observed, candidates) for j in js]
    return mats


# ── scenario builders (the counterfactuals this script adds) ─────────────────────
# Both keep the prevalence ordering, eligibility test and revealed-set convention of
# scripts.pu_next_assay.build_scenarios, so the only thing that differs from the
# baseline arm is WHICH activity is concealed.

def build_scenarios_alltargets(Y, m):
    """Robustness arm: every confirmed activity concealed in turn, one scenario each."""
    rows, targets, observed, unobserved = [], [], [], []
    for r in range(len(Y)):
        pos = [j for j in PREVALENCE_ORDER if Y[r, j] == 1]
        if len(pos) < m + 1:
            continue
        for target in pos:
            obs = [j for j in pos if j != target][:m]
            rows.append(r); targets.append(target); observed.append(obs)
            unobserved.append([j for j in range(L) if j not in obs])
    return (np.array(rows), np.array(targets),
            np.array(observed, dtype=np.int64).reshape(len(rows), m),
            np.array(unobserved, dtype=np.int64))


def build_scenarios_uniform(Y, m, draw_seed):
    """Counterfactual: the target drawn uniformly from the peptide's positives."""
    rng = np.random.RandomState(draw_seed)
    rows, targets, observed, unobserved = [], [], [], []
    for r in range(len(Y)):
        pos = [j for j in PREVALENCE_ORDER if Y[r, j] == 1]
        if len(pos) < m + 1:
            continue
        target = int(pos[rng.randint(len(pos))])
        obs = [j for j in pos if j != target][:m]
        rows.append(r); targets.append(target); observed.append(obs)
        unobserved.append([j for j in range(L) if j not in obs])
    return (np.array(rows), np.array(targets),
            np.array(observed, dtype=np.int64).reshape(len(rows), m),
            np.array(unobserved, dtype=np.int64))


# ── cluster bootstrap ────────────────────────────────────────────────────────────
# The resampled unit is the PEPTIDE and every evaluation belonging to a resampled
# peptide is carried with it, so the k evaluations an all_targets peptide contributes
# are never split across resamples.

def csr_index(rows, peptide_universe):
    """Map evaluations to their peptide and build CSR-style offsets."""
    pos = {int(p): i for i, p in enumerate(peptide_universe)}
    pid = np.array([pos[int(r)] for r in rows], dtype=np.int64)
    order = np.argsort(pid, kind="stable")
    counts = np.bincount(pid[order], minlength=len(peptide_universe))
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    return order, pid, counts, starts


def expand(sp, counts, starts, order):
    """Evaluation indices (into the original scenario arrays) for a peptide resample."""
    c = counts[sp]
    out_starts = np.concatenate(([0], np.cumsum(c)[:-1]))
    pos_in_sorted = (np.arange(int(c.sum())) - np.repeat(out_starts, c)
                     + np.repeat(starts[sp], c))
    return order[pos_in_sorted], c


def pct_ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _recs(df):
    return df.to_dict(orient="records")


def _summary(prefix, per_seed, lo, hi):
    """mean / sd / interval for one metric, as flat columns."""
    return {f"{prefix}_mean": round(float(np.mean(per_seed)), 4),
            f"{prefix}_sd": round(float(np.std(per_seed, ddof=1)), 5),
            f"{prefix}_ci_lo": round(lo, 4), f"{prefix}_ci_hi": round(hi, 4)}


# ── analysis blocks ──────────────────────────────────────────────────────────────
def counts_vs_uniform(Y, targets_baseline, draw_seeds):
    """
    Observed per-activity target counts against a uniform per-peptide draw.

    Under a uniform draw activity a is the target for peptide p with probability
    1/k_p, independently across peptides, so its count is Poisson-binomial: the
    expectation is sum_p 1/k_p over the peptides carrying a and the variance is
    sum_p (1/k_p)(1 - 1/k_p). Both are computed exactly rather than simulated; the
    simulated draws are reported alongside only to show the expectation is the right
    yardstick. The chi-square takes those expectations as cell means on L-1 degrees
    of freedom, giving a goodness-of-fit test against the uniform-draw hypothesis.
    """
    eligible = np.flatnonzero(Y.sum(axis=1) >= 1)
    k_all = Y[eligible].sum(axis=1)
    obs = np.array([int((targets_baseline == k).sum()) for k in range(L)])
    p_target = [1.0 / k_all[Y[eligible][:, k] == 1] for k in range(L)]
    exp = np.array([float(p.sum()) for p in p_target])
    var = np.array([float((p * (1 - p)).sum()) for p in p_target])
    chi2 = float((((obs - exp) ** 2) / exp).sum())
    p_chi2 = float(stats.chi2.sf(chi2, df=L - 1))

    df_counts = pd.DataFrame([{
        "activity": lab,
        "n_test_positives": int(Y[:, k].sum()),
        "observed_target_count": int(obs[k]),
        "expected_if_uniform": round(exp[k], 3),
        "sd_if_uniform": round(float(np.sqrt(var[k])), 3),
        "obs_over_exp": round(obs[k] / exp[k], 4),
        "z_vs_uniform": round(float((obs[k] - exp[k]) / np.sqrt(var[k])), 2),
        "frac_of_its_positives_used": round(obs[k] / int(Y[:, k].sum()), 4),
    } for k, lab in enumerate(ANALYSIS_LABELS)])

    sim_rows = []
    for ds in draw_seeds:
        _, t_u, _, _ = build_scenarios_uniform(Y, 0, ds)
        sim_rows.append({"draw_seed": ds,
                         **{lab: int((t_u == k).sum())
                            for k, lab in enumerate(ANALYSIS_LABELS)}})

    # Closed form implied by the rule: activity a is the target iff a is present and
    # no LOWER-prevalence activity is. If this reproduces the observed counts exactly
    # there is nothing left for a draw to explain.
    pred = []
    for a in range(L):
        mask = Y[:, a] == 1
        for b in range(a + 1, L):
            mask &= Y[:, b] == 0
        pred.append(int(mask.sum()))

    scalars = {
        "n_eligible_peptides": int(len(eligible)),
        "n_total_confirmed_activities": int(Y.sum()),
        "chi2_obs_vs_uniform": round(chi2, 2),
        "chi2_df": L - 1,
        "chi2_pvalue": p_chi2,
        "uniform_hypothesis_rejected": bool(p_chi2 < 1e-3),
        "closed_form_predicted_target_count": dict(zip(ANALYSIS_LABELS, pred)),
        "closed_form_matches_observed_exactly": bool(
            all(pred[a] == int(obs[a]) for a in range(L))),
    }
    return df_counts, pd.DataFrame(sim_rows), scalars, eligible, k_all


def k_distribution(Y, eligible, k_all):
    """Distribution of k over the eligible peptides, overall and per activity."""
    df_k = pd.DataFrame([{"k": kk, "n_peptides": int((k_all == kk).sum()),
                          "frac_of_eligible": round(float((k_all == kk).mean()), 4)}
                         for kk in range(1, L + 1)])
    cond_rows = []
    for a, lab in enumerate(ANALYSIS_LABELS):
        ks = k_all[Y[eligible][:, a] == 1]
        row = {"activity": lab, "n_positives": int(len(ks)),
               "mean_k": round(float(ks.mean()), 4)}
        for kk in range(1, L + 1):
            row[f"n_k{kk}"] = int((ks == kk).sum())
            row[f"frac_k{kk}"] = round(float((ks == kk).mean()), 4)
        cond_rows.append(row)

    # The rival explanation for "all 77 antiparasitic positives are targets": that
    # they are all single-activity peptides. Tested, not assumed.
    ap = ANALYSIS_LABELS.index("Antiparasitic")
    claim = bool((k_all[Y[eligible][:, ap] == 1] == 1).all())
    return df_k, pd.DataFrame(cond_rows), claim


def seed_sensitivity(Y, br, joints, seeds, draw_seeds):
    """
    Model-seed variation under the actual rule, and draw-seed variation under a
    counterfactual uniform draw, reported separately so they are not conflated.
    """
    rows0, tgt0, obs0, unobs0 = build_scenarios(Y, 0)
    seed_rows = []
    for name, mats in rank_matrices(br, joints, rows0, obs0, unobs0).items():
        hits = [eval_vectors(sc, unobs0, tgt0)[0] for sc in mats]
        scopes = [("pooled", np.ones(len(tgt0), dtype=bool))]
        scopes += [(lab, tgt0 == a) for a, lab in enumerate(ANALYSIS_LABELS)]
        for scope, sel in scopes:
            v = [float(h[sel].mean()) for h in hits]
            seed_rows.append({"ranker": name, "scope": scope, "n": int(sel.sum()),
                              **{f"hit@1_seed{s}": round(x, 4) for s, x in zip(seeds, v)},
                              "hit@1_mean": round(float(np.mean(v)), 4),
                              "hit@1_sd": round(float(np.std(v, ddof=1)), 5)})

    draw_rows = []
    for ds in draw_seeds:
        r_u, t_u, o_u, un_u = build_scenarios_uniform(Y, 0, ds)
        for name, mats in rank_matrices(br, joints, r_u, o_u, un_u).items():
            hits, rrs = [], []
            for sc in mats:
                h, rr, _ = eval_vectors(sc, un_u, t_u)
                hits.append(h); rrs.append(rr)
            draw_rows.append({
                "draw_seed": ds, "ranker": name,
                "hit@1": round(float(np.mean([h.mean() for h in hits])), 4),
                "MRR": round(float(np.mean([r_.mean() for r_ in rrs])), 4),
                **{f"hit@1_{lab}": round(float(np.mean([h[t_u == a].mean()
                                                        for h in hits])), 4)
                   for a, lab in enumerate(ANALYSIS_LABELS)},
                **{f"n_{lab}": int((t_u == a).sum())
                   for a, lab in enumerate(ANALYSIS_LABELS)}})
    return pd.DataFrame(seed_rows), pd.DataFrame(draw_rows)


def robustness_run(Y, br, joints, ms, n_boot, boot_seed, perm_seed_base):
    """
    Every confirmed activity concealed in turn, against the published rule.

    Within each m the peptide resamples are drawn ONCE and shared across both arms
    and every ranker, so any delta taken from these arrays is paired and the shared
    test-set sampling variance cancels. Per-activity intervals resample only the
    peptides carrying that activity, under their own seed.
    """
    main_rows, act_rows, degen = [], [], {}
    # ONE RandomState consumed across the whole `ms` loop, which is what the
    # published run did. The resample matrix drawn for a given m therefore
    # depends on which earlier m values were also requested: asking for m = 1
    # alone draws a different matrix than asking for 0, 1, 2 and reading the
    # m = 1 rows. Point estimates are unaffected; confidence intervals are not.
    # Re-seeding per m would fix the coupling but would move every published
    # interval, so the draw order is kept and the narrow case is flagged below.
    if list(ms) != [0, 1, 2]:
        print(f"  [warning] --ms {list(ms)} is not the published [0, 1, 2]. Point "
              "estimates are unchanged, but the bootstrap draw is sequential over "
              "m, so the confidence intervals below will NOT match the manuscript. "
              "Re-run with the default --ms to reproduce the published intervals.",
              flush=True)
    rng_boot = np.random.RandomState(boot_seed)
    store, sp_store, idx_store = {}, {}, {}

    for m in ms:
        peptide_universe = np.flatnonzero(Y.sum(axis=1) >= m + 1)
        P = len(peptide_universe)
        sp_mat = rng_boot.randint(0, P, size=(n_boot, P)).astype(np.int32)   # SHARED
        sp_store[m] = sp_mat

        arms = {BASELINE_ARM: build_scenarios(Y, m),
                ALLTARGETS_ARM: build_scenarios_alltargets(Y, m)}
        for arm, (rows, targets, observed, unobserved) in arms.items():
            S, C = unobserved.shape
            assert np.array_equal(candidates_for(observed, S), unobserved)
            order, pid, counts, starts = csr_index(rows, peptide_universe)
            idx_store[(m, arm)] = (order, counts, starts, P)

            perm_obs = permuted_observed(Y, rows, targets, m,
                                         np.random.RandomState(perm_seed_base + m))
            perm_cands = unobserved
            if m > 0:
                # Corrected permuted arm: rank the labels NOT conditioned on, so the
                # donor label cannot sit in the candidate set at a posterior of 1.0.
                perm_cands = candidates_for(perm_obs, S)
                degen[f"m{m}.{arm}"] = int(degenerate_mask(perm_obs, targets).sum())
                assert perm_cands.shape == unobserved.shape
                assert degen[f"m{m}.{arm}"] == 0, "target removed from its own candidates"

            rankers = rank_matrices(br, joints, rows, observed, unobserved)
            cands = {name: unobserved for name in rankers}
            if m > 0:
                for kind, js in joints.items():
                    rankers[f"{kind.upper()}-perm"] = [
                        score_scenarios(j, rows, perm_obs, perm_cands) for j in js]
                    cands[f"{kind.upper()}-perm"] = perm_cands

            print(f"\n  m={m}  arm={arm}  n_evaluations={S}  n_peptides={P}  "
                  f"candidates={C}  chance={1.0 / C:.4f}", flush=True)

            for name, mats in rankers.items():
                cand = cands[name]
                truth = Y[rows[:, None], cand].astype(np.float64).ravel()
                hits, rrs, ties = [], [], 0
                for sc in mats:
                    h, rr, nt = eval_vectors(sc, cand, targets)
                    hits.append(h); rrs.append(rr); ties = max(ties, nt)
                flat_s = [sc.ravel() for sc in mats]
                hit_m = np.mean(hits, axis=0)        # seed-averaged, per evaluation
                rr_m = np.mean(rrs, axis=0)

                # per-peptide weighting: average within a peptide first
                def per_pep(v):
                    return np.bincount(pid, weights=v, minlength=P) / np.maximum(counts, 1)

                pep_hit, pep_rr = per_pep(hit_m), per_pep(rr_m)
                store[(m, arm, name)] = {"hit_eval": hit_m, "rr_eval": rr_m,
                                         "hit_pep": pep_hit, "rr_pep": pep_rr}

                bh_ev = np.empty(n_boot); brr_ev = np.empty(n_boot)
                bh_pp = np.empty(n_boot); brr_pp = np.empty(n_boot)
                bap = np.empty(n_boot)
                for b in range(n_boot):
                    sp = sp_mat[b]
                    ei, _ = expand(sp, counts, starts, order)
                    bh_ev[b] = hit_m[ei].mean()
                    brr_ev[b] = rr_m[ei].mean()
                    bh_pp[b] = pep_hit[sp].mean()
                    brr_pp[b] = pep_rr[sp].mean()
                    cols = (ei[:, None] * C + np.arange(C)).ravel()
                    bap[b] = np.mean([average_precision_flat(fs[cols], truth[cols])
                                      for fs in flat_s])

                rec = {"m": m, "arm": arm, "ranker": name,
                       "n_evaluations": int(S), "n_peptides": int(P),
                       "n_candidates": int(cand.shape[1]),
                       "chance_hit@1": round(1.0 / C, 4)}
                rec.update(_summary("hit@1_perEval", [float(h.mean()) for h in hits],
                                    *pct_ci(bh_ev)))
                rec.update(_summary("hit@1_perPeptide",
                                    [float(per_pep(h).mean()) for h in hits],
                                    *pct_ci(bh_pp)))
                rec.update(_summary("MRR_perEval", [float(r_.mean()) for r_ in rrs],
                                    *pct_ci(brr_ev)))
                rec.update(_summary("MRR_perPeptide",
                                    [float(per_pep(r_).mean()) for r_ in rrs],
                                    *pct_ci(brr_pp)))
                rec.update(_summary("PU_AP",
                                    [average_precision_flat(fs, truth) for fs in flat_s],
                                    *pct_ci(bap)))
                rec["n_evals_with_tie_at_target"] = ties
                main_rows.append(rec)
                print(f"    {name:10s} "
                      f"hit@1(eval)={rec['hit@1_perEval_mean']:.4f} "
                      f"[{rec['hit@1_perEval_ci_lo']:.4f},{rec['hit@1_perEval_ci_hi']:.4f}]"
                      f"  hit@1(pep)={rec['hit@1_perPeptide_mean']:.4f} "
                      f"[{rec['hit@1_perPeptide_ci_lo']:.4f},"
                      f"{rec['hit@1_perPeptide_ci_hi']:.4f}]"
                      f"  MRR={rec['MRR_perEval_mean']:.4f}"
                      f"  PU-AP={rec['PU_AP_mean']:.4f}", flush=True)

                # per-activity breakdown, per-evaluation weighting within the activity
                for a, lab in enumerate(ANALYSIS_LABELS):
                    sel = targets == a
                    if sel.sum() == 0:
                        continue
                    sel_cols = (np.flatnonzero(sel)[:, None] * C + np.arange(C)).ravel()
                    pu_a = np.unique(rows[sel])
                    o_a, _, cnt_a, st_a = csr_index(rows[sel], pu_a)
                    spm = np.random.RandomState(boot_seed + 1000 * m + a).randint(
                        0, len(pu_a), size=(n_boot, len(pu_a)))
                    hv = np.mean([h[sel] for h in hits], axis=0)
                    rv = np.mean([r_[sel] for r_ in rrs], axis=0)
                    bh = np.empty(n_boot); brr = np.empty(n_boot)
                    for b in range(n_boot):
                        ei, _ = expand(spm[b], cnt_a, st_a, o_a)
                        bh[b] = hv[ei].mean(); brr[b] = rv[ei].mean()
                    rec_a = {"m": m, "arm": arm, "ranker": name, "target_activity": lab,
                             "n_evaluations": int(sel.sum()), "n_peptides": int(len(pu_a)),
                             "chance_hit@1": round(1.0 / C, 4)}
                    rec_a.update(_summary("hit@1", [float(h[sel].mean()) for h in hits],
                                          *pct_ci(bh)))
                    rec_a.update(_summary("MRR", [float(r_[sel].mean()) for r_ in rrs],
                                          *pct_ci(brr)))
                    rec_a["PU_AP_mean"] = round(float(np.nanmean(
                        [average_precision_flat(fs[sel_cols], truth[sel_cols])
                         for fs in flat_s])), 4)
                    act_rows.append(rec_a)

    return (pd.DataFrame(main_rows), pd.DataFrame(act_rows), degen,
            store, sp_store, idx_store)


def paired_deltas(df_main, store, sp_store, idx_store, ms, n_boot):
    """
    Paired bootstrap deltas on Hit@1, over the shared peptide resamples.

    Two contrasts: each non-BR ranker against BR within an arm, and all_targets
    against the baseline for the same ranker. The second is the manuscript's
    comparison; it is paired because both arms draw the same peptides in the same
    order within each m.
    """
    point_rows, boot_rows = [], []
    for m in ms:
        sub = df_main[df_main.m == m]
        for name in sorted(set(sub.ranker)):
            b = sub[(sub.arm == BASELINE_ARM) & (sub.ranker == name)]
            a = sub[(sub.arm == ALLTARGETS_ARM) & (sub.ranker == name)]
            if len(b) and len(a):
                for metric in ("hit@1_perEval_mean", "hit@1_perPeptide_mean",
                               "MRR_perEval_mean", "PU_AP_mean"):
                    point_rows.append({
                        "m": m, "ranker": name, "metric": metric,
                        "baseline": float(b[metric].iloc[0]),
                        "all_targets": float(a[metric].iloc[0]),
                        "delta": round(float(a[metric].iloc[0] - b[metric].iloc[0]), 4)})

    def emit(m, comparison, arm, wt, d, point):
        lo, hi = pct_ci(d)
        boot_rows.append({"m": m, "comparison": comparison, "arm": arm,
                          "weighting": wt, "metric": "hit@1",
                          "delta": round(float(point), 4),
                          "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                          "significant": bool(lo > 0 or hi < 0)})

    for m in ms:
        sp_mat = sp_store[m]
        ei_cache = {}
        for arm in ARMS:
            order, counts, starts, _ = idx_store[(m, arm)]
            ei_cache[arm] = [expand(sp_mat[b], counts, starts, order)[0]
                             for b in range(n_boot)]
        names = sorted({k[2] for k in store if k[0] == m})

        for arm in ARMS:
            for name in names:
                if name == "BR" or (m, arm, name) not in store:
                    continue
                base, cur = store[(m, arm, "BR")], store[(m, arm, name)]
                for wt, key in (("perEval", "hit_eval"), ("perPeptide", "hit_pep")):
                    idx = ei_cache[arm] if wt == "perEval" else sp_mat
                    d = np.array([cur[key][i].mean() - base[key][i].mean()
                                  for i in idx])
                    emit(m, f"{name} - BR", arm, wt, d,
                         cur[key].mean() - base[key].mean())

        for name in names:
            if any((m, arm, name) not in store for arm in ARMS):
                continue
            A, B = store[(m, ALLTARGETS_ARM, name)], store[(m, BASELINE_ARM, name)]
            for wt, key in (("perEval", "hit_eval"), ("perPeptide", "hit_pep")):
                if wt == "perEval":
                    d = np.array([A[key][ei_cache[ALLTARGETS_ARM][b]].mean() -
                                  B[key][ei_cache[BASELINE_ARM][b]].mean()
                                  for b in range(n_boot)])
                else:
                    d = np.array([A[key][sp].mean() - B[key][sp].mean() for sp in sp_mat])
                emit(m, f"all_targets - baseline [{name}]", "both", wt, d,
                     A[key].mean() - B[key].mean())
        del ei_cache
    return pd.DataFrame(point_rows), pd.DataFrame(boot_rows)


# ── entry point ──────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_bootstraps", type=int, default=2000,
                    help="cluster-bootstrap resamples per m")
    ap.add_argument("--boot_seed", type=int, default=42,
                    help="seed for the peptide resampler (not a model seed)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="model seeds whose cached predictions are averaged")
    ap.add_argument("--draw_seeds", type=int, nargs="+", default=SEEDS,
                    help="seeds for the counterfactual uniform target draw")
    ap.add_argument("--ms", type=int, nargs="+", default=[0, 1, 2],
                    help="numbers of revealed positives to evaluate. The bootstrap "
                         "draw is sequential over this list, so a narrowed list "
                         "reproduces the point estimates but not the published "
                         "confidence intervals")
    ap.add_argument("--perm_seed_base", type=int, default=1234,
                    help="donor-draw seed base, matching scripts/pu_next_assay.py; "
                         "the draw uses perm_seed_base + m")
    ap.add_argument("--escape_npz", type=pathlib.Path, default=ESCAPE_NPZ,
                    help="optional hash-level alignment check; skipped if absent")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _, Y5 = load_labels()
    Y = Y5[:, CHILD_IDX]
    br = [p[:, CHILD_IDX] for p in load_test_probs(["BR"], args.seeds)["BR"]]
    joints = {k: [np.load(JOINT_DIR / f"{k}_joint_seed{s}.npy") for s in args.seeds]
              for k in ("lp", "pcc")
              if all((JOINT_DIR / f"{k}_joint_seed{s}.npy").exists() for s in args.seeds)}
    print(f"joints available: {list(joints)}   seeds: {args.seeds}", flush=True)

    print("\n[0] alignment and fingerprint verification", flush=True)
    align = verify_alignment(Y5, Y, joints, br, args.escape_npz)
    for k, v in align.items():
        print(f"    {k} = {v}")

    print("\n[1] protocol confirmation (verbatim from the shipped source)", flush=True)
    proto = protocol_confirmation(Y, args.seeds)
    print(proto["code_pu_next_assay_build_scenarios"])
    print(f"  RNG tokens in build_scenarios: "
          f"{proto['rng_tokens_in_build_scenarios'] or 'none'}")
    print(f"  selection identical under global seeds {args.seeds}: "
          f"{proto['selection_identical_under_global_seeds']}")

    print("\n[2] observed vs expected target counts (m = 0)", flush=True)
    _, tgt0, _, _ = build_scenarios(Y, 0)
    df_counts, df_sim, counts_scalars, eligible, k_all = counts_vs_uniform(
        Y, tgt0, args.draw_seeds)
    print(df_counts.to_string(index=False))
    print(f"\n  chi-square (observed vs uniform expectation) = "
          f"{counts_scalars['chi2_obs_vs_uniform']:.1f}  "
          f"df={counts_scalars['chi2_df']}  p = {counts_scalars['chi2_pvalue']:.3e}")
    print("\n  counts a uniform draw actually produces:")
    print(df_sim.to_string(index=False))
    print(f"\n  closed-form check of the deterministic rule: "
          f"{counts_scalars['closed_form_matches_observed_exactly']}")

    print("\n[3] distribution of k over the eligible peptides", flush=True)
    df_k, df_kcond, ap_all_k1 = k_distribution(Y, eligible, k_all)
    print(df_k.to_string(index=False))
    print("\n  k-distribution conditional on carrying each activity:")
    print(df_kcond.to_string(index=False))
    print(f"\n  'all antiparasitic positives are single-activity peptides' = {ap_all_k1}")

    print("\n[4] seed sensitivity", flush=True)
    df_seed, df_draw = seed_sensitivity(Y, br, joints, args.seeds, args.draw_seeds)
    print("  (a) model seeds, under the ACTUAL deterministic rule (m=0):")
    print(df_seed.to_string(index=False))
    print("\n  (b) counterfactual UNIFORM draw (m=0):")
    print(df_draw.to_string(index=False))

    print("\n[5] robustness run -- every confirmed activity concealed in turn", flush=True)
    df_main, df_act, degen, store, sp_store, idx_store = robustness_run(
        Y, br, joints, args.ms, args.n_bootstraps, args.boot_seed, args.perm_seed_base)

    print(f"\n[6] paired deltas over {args.n_bootstraps} shared peptide resamples",
          flush=True)
    df_delta, df_pd = paired_deltas(df_main, store, sp_store, idx_store,
                                    args.ms, args.n_bootstraps)
    print(df_delta.to_string(index=False))
    print()
    print(df_pd.to_string(index=False))

    for df, name in ((df_counts, "counts_observed_vs_expected"),
                     (df_sim, "counts_uniform_simulated"),
                     (df_k, "k_distribution"),
                     (df_kcond, "k_distribution_by_activity"),
                     (df_seed, "seed_sensitivity_model_seeds"),
                     (df_draw, "seed_sensitivity_uniform_draw"),
                     (df_main, "robustness_pooled"),
                     (df_act, "robustness_by_activity"),
                     (df_delta, "robustness_paired_deltas"),
                     (df_pd, "paired_bootstrap_deltas")):
        df.to_csv(OUT_DIR / f"{name}.csv", index=False)

    (OUT_DIR / "concealed_activity_summary.json").write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/concealed_activity.py",
        "preds_cache": "data/preds_prob/ (see MANIFEST.json)",
        "labels": ANALYSIS_LABELS,
        "seeds": list(args.seeds),
        "draw_seeds": list(args.draw_seeds),
        "ms": list(args.ms),
        "n_bootstraps": args.n_bootstraps,
        "bootstrap_seed": args.boot_seed,
        "perm_seed_base": args.perm_seed_base,
        "device": "cpu (cache-only; no model inference)",
        "scale": "metrics on the 0-1 scale; multiply by 100 for the manuscript",
        "protocol": (
            "Target selection is scripts/pu_next_assay.build_scenarios, imported "
            "here: the peptide's lowest-prevalence confirmed activity, deterministic "
            "across seeds. The all_targets arm conceals every confirmed activity in "
            "turn, so a peptide with k positives contributes k evaluations and only "
            "the per-peptide weighting is comparable to the baseline arm. The "
            "permuted arm uses the CORRECTED candidate set of "
            "scripts/pu_next_assay.py."),
        "bootstrap_unit": (
            "peptide (cluster bootstrap); within each m the resamples are drawn once "
            "and SHARED across both arms and all rankers, so every reported delta is "
            "paired. Per-activity intervals resample only the peptides carrying that "
            "activity, under seed boot_seed + 1000*m + activity_index."),
        "alignment": align,
        "protocol_confirmation": proto,
        "counts_vs_uniform": {**counts_scalars,
                              "table": _recs(df_counts),
                              "uniform_simulated": _recs(df_sim)},
        "k_distribution": {"overall": _recs(df_k),
                           "by_activity": _recs(df_kcond),
                           "claim_antiparasitic_all_k1": ap_all_k1},
        "seed_sensitivity": {"model_seeds": _recs(df_seed),
                             "uniform_draw": _recs(df_draw)},
        "robustness": {"pooled": _recs(df_main),
                       "by_activity": _recs(df_act),
                       "degenerate_permuted_scenarios": degen},
        "paired_deltas": {"point_estimates": _recs(df_delta),
                          "bootstrap": _recs(df_pd)},
        "status": "complete",
    }, indent=2, default=str))
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(script_name="concealed_activity.py", log_dir=REPO_ROOT / "logs",
                   sample_interval_s=30.0, extra_meta={"argv": sys.argv}):
        main()
