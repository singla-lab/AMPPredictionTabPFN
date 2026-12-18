"""
PU next-assay ranking: hold out one positive, reveal m others, rank the rest.

Protocol:

  1. For each test peptide with at least one confirmed positive activity, hold out
     one positive activity as the TARGET.
  2. Reveal the m highest-prevalence remaining positives as OBSERVED (m = 0, 1, 2).
  3. Score every candidate activity with a conditional posterior
     P(a = 1 | x, observed positives), obtained by slicing the cached joint,
     renormalising and marginalising.
  4. Metrics: Hit@1, MRR, pooled PU average precision.
  5. Permuted control: replace the peptide's observed activity with a positive
     activity sampled from a DIFFERENT peptide. Same amount of conditioning
     information, link to this specific peptide severed.

Target selection. The target is the peptide's LOWEST-prevalence confirmed
activity and the revealed set is the m highest-prevalence of those remaining.
Global prevalence order (in-context set): Antibacterial 19.61% > Antifungal 8.10%
> Antiviral 5.74% > Antiparasitic 0.52%. The rule is deterministic and identical
across seeds. One scenario per peptide, giving eligible counts 4,235 / 1,035 / 250.
It is the least favourable choice, since the rarer activities are the harder ones
to rank; scripts/concealed_activity.py quantifies how much it gives up.

Reading the m-progression. Hit@1 necessarily rises with m because the candidate
set shrinks (4 -> 3 -> 2, chance 0.25 -> 0.333 -> 0.50) AND the eligible subset
changes (peptides with more positives are easier). Neither effect is model
quality. The interpretable quantity is the margin over the permuted control at
FIXED m. Chance level, eligible n, candidate-set size and the permuted control
are reported for every m; no raw Hit@1 appears without them.

Rankers:
  BR         cached Binary Relevance marginals; ignores the observed labels.
  LP-joint   LP powerset posterior conditioned on the observed positives.
  PCC-joint  PCC exact 2^L joint conditioned on the observed positives.
  *-perm     the same joint conditioned on a donor peptide's positive instead.

THE PERMUTED CONTROL, AND A DEFECT CORRECTED AT REVISION
--------------------------------------------------------
The version of this script used for the original submission built the permuted
arm's candidate list from the peptide's TRUE revealed set:

    unobs = [j for j in range(L) if j not in obs]     # obs = TRUE revealed

and then scored the permuted arm on that same list while conditioning the joint
on a DONOR peptide's positive. When the donor label differs from the peptide's
own revealed label, the donor label is still inside the candidate list.
condition_joint_multi forces its conditional posterior to 1.0, so it is ranked
first by construction and the held-out target cannot be Hit@1. The forced column
equals 1.000000000000 in all 175 (m = 1) and 5 (m = 2) such scenarios, and
permuted Hit@1 on them is exactly 0. (The marginalisation renormalises and then
multiplies, so the value is 1.0 to within a couple of units in the last place
rather than bit-exactly 1.0 — far above any genuine probability either way.)

The correction: the permuted arm now removes the labels it conditioned on, exactly
as the true arm does. The candidate set is L - m in both arms, so chance level is
identical and the only difference between them is WHICH label was conditioned on.
The donor draw already rejects the target, so the target is always inside the
permuted candidate set; this is asserted at run time rather than assumed.

The reported permuted-control values changed as a result. Pass
--permuted_mode broken to reproduce the original submission's behaviour exactly;
the donor draw itself is unchanged, so for a given seed the two modes differ only
in the candidate set.

Writes to results/analysis_v2/pu_next_assay/. Creates new files; overwrites nothing.

Usage:
    python scripts/pu_next_assay.py
    python scripts/pu_next_assay.py --permuted_mode broken   # original behaviour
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

from src.data.preds_cache import (
    ANALYSIS_LABELS,
    SEEDS,
    label_indices,
    load_labels,
    load_test_probs,
)
from src.utils import RunLogger
from src.utils.prioritization import (
    average_precision_flat,
    condition_joint_multi,
    rank_of_target,
)

OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "pu_next_assay"
JOINT_DIR = REPO_ROOT / "results" / "analysis_v2" / "prioritization" / "joints"

CHILD_IDX = label_indices(ANALYSIS_LABELS)
L = len(ANALYSIS_LABELS)
PREVALENCE_ORDER = [0, 1, 2, 3]   # AB > AF > AV > AP, descending train prevalence


def build_scenarios(Y, m):
    """One scenario per eligible peptide (>= m+1 positives)."""
    rows, targets, observed, unobserved = [], [], [], []
    for r in range(len(Y)):
        pos = [j for j in PREVALENCE_ORDER if Y[r, j] == 1]
        if len(pos) < m + 1:
            continue
        target = pos[-1]                        # lowest-prevalence positive
        rest = [j for j in pos if j != target]  # prevalence-ordered already
        obs = rest[:m]
        unobs = [j for j in range(L) if j not in obs]
        rows.append(r); targets.append(target)
        observed.append(obs); unobserved.append(unobs)
    return (np.array(rows), np.array(targets),
            np.array(observed, dtype=np.int64).reshape(len(rows), m),
            np.array(unobserved, dtype=np.int64))


def permuted_observed(Y, rows, targets, m, rng):
    """
    Donor control: draw the observed labels from a different peptide's positives.
    Resampled so the donor set excludes the target, keeping the unobserved set
    the same size and the chance level directly comparable.
    """
    if m == 0:
        return np.zeros((len(rows), 0), dtype=np.int64)
    donors = [r for r in range(len(Y)) if Y[r].sum() >= m]
    out = np.empty((len(rows), m), dtype=np.int64)
    for i, (r, tgt) in enumerate(zip(rows, targets)):
        for _ in range(200):
            d = donors[rng.randint(len(donors))]
            if d == r:
                continue
            dpos = [j for j in PREVALENCE_ORDER if Y[d, j] == 1 and j != tgt]
            if len(dpos) >= m:
                out[i] = dpos[:m]
                break
        else:
            out[i] = [j for j in range(L) if j != tgt][:m]
    return out


def candidates_for(observed_sets, n_scen):
    """
    Candidate set implied by a conditioning set: every label NOT conditioned on.

    Applied to the TRUE revealed set this reproduces build_scenarios()'s
    `unobserved` exactly. Applied to the DONOR set it gives the permuted arm a
    candidate set of the same size (L - m), so chance level is identical and the
    conditioned label can no longer be ranked against the target at a posterior
    of 1.0.
    """
    out = np.empty((n_scen, L - observed_sets.shape[1]), dtype=np.int64)
    for i in range(n_scen):
        o = set(observed_sets[i].tolist())
        out[i] = [j for j in range(L) if j not in o]
    return out


def degenerate_mask(observed_sets, targets):
    """
    Scenarios where the conditioned set contains the target, so the target would
    be removed from its own candidate set. Empty by construction, asserted below.
    """
    return np.array([int(t) in set(o.tolist())
                     for o, t in zip(observed_sets, targets)])


def score_scenarios(joint, rows, observed, candidates):
    """Conditional posterior per scenario, restricted to `candidates`."""
    S, C = candidates.shape
    scores = np.empty((S, C), dtype=np.float64)
    key = [tuple(o) for o in observed]
    for k in sorted(set(key)):
        sel = np.array([i for i, kk in enumerate(key) if kk == k])
        marg = condition_joint_multi(joint[rows[sel]].astype(np.float64),
                                     {int(j): 1 for j in k}, L)
        scores[sel] = np.take_along_axis(marg, candidates[sel], axis=1)
    return scores


def metrics(scores, candidates, targets, Y, rows):
    """
    Hit@1 / MRR / PU-AP / mean rank, plus tie bookkeeping.

    rank_of_target is 1 + (scores > tgt).sum(), which awards rank 1 on a tie.
    With a label conditioned to exactly 1.0 ties become possible, so they are
    counted here and a conservative rank (ties count against the target) is
    reported alongside.
    """
    tpos = np.array([list(u).index(t) for u, t in zip(candidates, targets)])
    rank = rank_of_target(scores, tpos)
    tgt = scores[np.arange(len(scores)), tpos][:, None]
    n_tied = int(((scores == tgt).sum(axis=1) > 1).sum())
    rank_cons = (scores >= tgt).sum(axis=1)          # ties count against target
    truth = Y[rows[:, None], candidates].astype(float)
    return {
        "hit@1": float((rank == 1).mean()),
        "hit@1_conservative_ties": float((rank_cons == 1).mean()),
        "MRR": float((1.0 / rank).mean()),
        "PU_AP": average_precision_flat(scores.ravel(), truth.ravel()),
        "mean_rank": float(rank.mean()),
        "n_scenarios_with_tie_at_target": n_tied,
    }, rank


def boot_ci(vals, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    v = np.asarray(vals, dtype=float)
    b = np.array([v[rng.randint(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--permuted_mode", choices=("fixed", "broken"), default="fixed",
                    help="fixed: the permuted arm ranks the labels it did NOT "
                         "condition on (the published revision). broken: the "
                         "original submission's behaviour, in which the permuted "
                         "arm ranks the TRUE arm's candidate set.")
    ap.add_argument("--perm_seed_base", type=int, default=1234,
                    help="donor-draw seed base; the draw uses perm_seed_base + m")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _, Y5 = load_labels()
    Y = Y5[:, CHILD_IDX]
    br = [p[:, CHILD_IDX] for p in load_test_probs(["BR"], args.seeds)["BR"]]
    joints = {k: [np.load(JOINT_DIR / f"{k}_joint_seed{s}.npy") for s in args.seeds]
              for k in ("lp", "pcc")
              if all((JOINT_DIR / f"{k}_joint_seed{s}.npy").exists() for s in args.seeds)}
    print(f"joints available: {list(joints)}   permuted_mode={args.permuted_mode}",
          flush=True)

    rows_out, rank_store, degen = [], {}, {}
    for m in (0, 1, 2):
        rows, targets, observed, unobserved = build_scenarios(Y, m)
        S, C = unobserved.shape
        chance = 1.0 / C
        assert np.array_equal(candidates_for(observed, S), unobserved)
        print(f"\n{'='*80}\n  m = {m}   eligible peptides = {S}   "
              f"unobserved candidates = {C}   chance Hit@1 = {chance:.4f}\n{'='*80}",
              flush=True)

        rng = np.random.RandomState(args.perm_seed_base + m)
        perm_obs = permuted_observed(Y, rows, targets, m, rng)
        if m > 0:
            dg = degenerate_mask(perm_obs, targets)
            degen[m] = int(dg.sum())
            print(f"  degenerate scenarios (donor label == target): {degen[m]} / {S}")
            if args.permuted_mode == "fixed":
                perm_cands = candidates_for(perm_obs, S)
                assert perm_cands.shape == unobserved.shape
                assert degen[m] == 0, "target removed from its own candidate set"
            else:
                perm_cands = unobserved
        else:
            perm_cands = unobserved

        rankers = {"BR": [np.take_along_axis(p[rows], unobserved, axis=1) for p in br]}
        cands = {"BR": unobserved}
        for k, js in joints.items():
            rankers[f"{k.upper()}-joint"] = [
                score_scenarios(j, rows, observed, unobserved) for j in js]
            cands[f"{k.upper()}-joint"] = unobserved
            if m > 0:
                rankers[f"{k.upper()}-perm"] = [
                    score_scenarios(j, rows, perm_obs, perm_cands) for j in js]
                cands[f"{k.upper()}-perm"] = perm_cands

        for name, mats in rankers.items():
            per_seed, ranks = [], []
            for sc in mats:
                mt, rk = metrics(sc, cands[name], targets, Y, rows)
                per_seed.append(mt); ranks.append(rk)
            hit_vec = np.mean([(r == 1).astype(float) for r in ranks], axis=0)
            lo, hi = boot_ci(hit_vec, args.n_bootstraps)
            rows_out.append({
                "permuted_mode": args.permuted_mode,
                "m": m, "ranker": name, "n_eligible": S,
                "n_candidates": int(cands[name].shape[1]),
                "chance_hit@1": chance,
                "hit@1": float(np.mean([p["hit@1"] for p in per_seed])),
                "hit@1_ci_lower": lo, "hit@1_ci_upper": hi,
                "MRR": float(np.mean([p["MRR"] for p in per_seed])),
                "PU_AP": float(np.mean([p["PU_AP"] for p in per_seed])),
                "mean_rank": float(np.mean([p["mean_rank"] for p in per_seed])),
                "hit@1_conservative_ties": float(np.mean(
                    [p["hit@1_conservative_ties"] for p in per_seed])),
                "n_tie_scenarios_per_seed": [p["n_scenarios_with_tie_at_target"]
                                             for p in per_seed],
                "hit@1_per_seed": [round(p["hit@1"], 4) for p in per_seed]})
            rank_store[(m, name)] = hit_vec

        df = pd.DataFrame([r for r in rows_out if r["m"] == m])
        print(df[["ranker", "n_candidates", "hit@1", "hit@1_ci_lower",
                  "hit@1_ci_upper", "MRR", "PU_AP", "mean_rank"]]
              .round(4).to_string(index=False))
        print(f"  chance Hit@1 = {chance:.4f}   n = {S}   candidates = {C}")

        for k in joints:
            real, perm = f"{k.upper()}-joint", f"{k.upper()}-perm"
            if (m, perm) in rank_store:
                d = rank_store[(m, real)] - rank_store[(m, perm)]
                lo, hi = boot_ci(d, args.n_bootstraps)
                print(f"  MARGIN OVER PERMUTED CONTROL [{k.upper()}]: {d.mean():+.4f}"
                      f"  95% CI [{lo:+.4f}, {hi:+.4f}]"
                      f"  {'significant' if lo > 0 or hi < 0 else 'ns'}")

    pd.DataFrame(rows_out).to_csv(OUT_DIR / "pu_next_assay_summary.csv", index=False)

    # Hit@1 broken down by which activity was concealed. The pooled figure is
    # dominated by the commonest target, so the manuscript reports this split.
    tb = []
    for m in (0, 1, 2):
        rows, targets, observed, unobserved = build_scenarios(Y, m)
        C = unobserved.shape[1]
        for k, js in joints.items():
            mats = [score_scenarios(j, rows, observed, unobserved) for j in js]
            for t, lab in enumerate(ANALYSIS_LABELS):
                sel = targets == t
                if sel.sum() < 5:
                    continue
                tpos = np.array([list(u).index(tt) for u, tt in
                                 zip(unobserved[sel], targets[sel])])
                hs = [float((rank_of_target(sc[sel], tpos) == 1).mean()) for sc in mats]
                tb.append({"m": m, "ranker": f"{k.upper()}-joint", "target": lab,
                           "n": int(sel.sum()), "chance": 1.0 / C,
                           "hit@1": float(np.mean(hs))})
    df_t = pd.DataFrame(tb)
    if len(df_t):
        df_t.to_csv(OUT_DIR / "pu_next_assay_by_target.csv", index=False)
        print("\n" + "=" * 80)
        print("  Hit@1 by TARGET activity")
        print("=" * 80)
        prim = "PCC-joint" if "pcc" in joints else "LP-joint"
        print(df_t[df_t.ranker == prim][["m", "target", "n", "chance", "hit@1"]]
              .round(4).to_string(index=False))

    (OUT_DIR / "pu_next_assay_summary.json").write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/pu_next_assay.py",
        "protocol": ("hold out lowest-prevalence positive as target; reveal m "
                     "highest-prevalence remaining positives; rank all unobserved"),
        "permuted_mode": args.permuted_mode,
        "perm_seed_base": args.perm_seed_base,
        "degenerate_scenarios_donor_label_equals_target": degen,
        "labels": ANALYSIS_LABELS, "seeds": args.seeds,
        "rankers": sorted({r["ranker"] for r in rows_out}),
        "results": rows_out,
    }, indent=2, default=float))
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(script_name="pu_next_assay.py", log_dir=REPO_ROOT / "logs",
                   sample_interval_s=30.0, extra_meta={"argv": sys.argv}):
        main()
