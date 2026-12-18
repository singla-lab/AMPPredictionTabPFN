"""
Next-assay prioritisation under a positive-unlabelled (PU) protocol.

No such experiment exists in any branch of this repository. `main` contains only
a comment in 06_experiments/exp_024/run_pcc.py describing the intent and the
input artifact it produces (a 4-activity joint posterior). This script implements
the protocol that comment specifies:

    "given m known positives, condition on them, renormalise, marginalise
     to get P(a_next=1 | x, seen positives) — used for assay prioritisation"

Protocol (m = 1). A scenario is a (peptide, revealed activity) pair in which the
revealed activity is a TRUE positive for that peptide. The other three activities
are candidate assays whose labels are treated as unknown when ranking and are
revealed only for scoring. Metrics:

  * Hit@k   — within a scenario, does the top-k ranked candidate contain a true
              positive? Hit@1 is "if I run exactly one more assay for this
              peptide, does it come back positive?"
  * prec@k  — pooling all candidate (peptide, activity) pairs and ranking them
              globally, the fraction of the top-k that are positive. This is the
              fixed-budget screening view.
  * enrichment@k — prec@k divided by the base rate of the candidate pool.

Rankers compared:

  random          scenario-independent shuffle; the base rate, for reference.
  BR              P(a=1|x) from cached Binary Relevance. Cannot use the revealed
                  label, so this is the independence baseline that a dependence
                  claim has to beat.
  LP-joint        LP's powerset posterior conditioned on the revealed positive.
  PCC-joint       PCC's exact 2^L joint conditioned on the revealed positive.
  cond-BR         the discriminative conditional P(a=1 | x, y_revealed=1) taken
                  from the imputation study's cached predictions. Available for
                  m = 1 at no extra compute.

Writes to results/analysis_v2/prioritization/. Creates new files; overwrites nothing.

Usage:
    python scripts/assay_prioritization.py                       # cached rankers only
    python scripts/assay_prioritization.py --fit_lp
    python scripts/assay_prioritization.py --fit_lp --fit_pcc
"""
import argparse
import datetime
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, load_dataset
from src.data.preds_cache import (
    ANALYSIS_LABELS,
    SEEDS,
    label_indices,
    load_test_probs,
)
from src.models import LabelPowerset, ProbabilisticClassifierChain
from src.utils import RunLogger, set_global_seeds
from src.utils.prioritization import (
    bootstrap_hit_delta,
    build_scenarios,
    condition_joint,
    evaluate_ranker,
    scenario_arrays,
)

DATA_DIR = REPO_ROOT / "data" / "final"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "prioritization"
JOINT_DIR = OUT_DIR / "joints"
IMP_PREDS = REPO_ROOT / "results" / "analysis_v2" / "imputation" / "preds"
HOMOLOGY_CSV = REPO_ROOT / "results" / "analysis_v2" / "homology" / "test_max_identity.csv"

CHILD_IDX = label_indices(ANALYSIS_LABELS)
L = len(ANALYSIS_LABELS)
KS_HIT = (1, 2)
KS_PREC = (100, 250, 500, 1000, 2000, 5000)


def load_train_test():
    X1, Y1, feat = load_dataset(str(DATA_DIR / "final_fold1.csv"))
    X2, Y2, _ = load_dataset(str(DATA_DIR / "final_fold2.csv"), feature_cols=feat)
    X_te, Y_te, _ = load_dataset(str(DATA_DIR / "final_test.csv"), feature_cols=feat)
    X_tr = np.concatenate([X1, X2], axis=0)
    Y_tr = np.concatenate([Y1, Y2], axis=0)
    hashes = pd.read_csv(DATA_DIR / "final_test.csv", usecols=["Hash"])["Hash"].values
    return X_tr, Y_tr[:, CHILD_IDX], X_te, Y_te[:, CHILD_IDX], hashes


def fit_joint(kind, X_tr, Y_tr, X_te, seed, device, chunk_size):
    """Fit LP or PCC on the 4 activities and return its (n_test, 2^L) joint."""
    t0 = time.perf_counter()
    if kind == "lp":
        m = LabelPowerset(device=device, n_estimators=16, seed=seed,
                          ignore_pretraining_limits=True)
    else:
        m = ProbabilisticClassifierChain(device=device, n_estimators=16, seed=seed,
                                         ignore_pretraining_limits=True)
    m.fit(X_tr, Y_tr)
    print(f"    fit {kind} seed{seed}: {time.perf_counter()-t0:.1f}s", flush=True)
    t0 = time.perf_counter()
    parts = [m.predict_joint(X_te[s:s + chunk_size])
             for s in range(0, len(X_te), chunk_size)]
    joint = np.concatenate(parts, axis=0).astype(np.float32)
    print(f"    joint {kind} seed{seed}: {time.perf_counter()-t0:.1f}s  "
          f"shape={joint.shape}", flush=True)
    del m
    return joint


def get_joint(kind, seed, X_tr, Y_tr, X_te, args):
    """Load a cached joint if present, otherwise compute and cache it."""
    JOINT_DIR.mkdir(parents=True, exist_ok=True)
    p = JOINT_DIR / f"{kind}_joint_seed{seed}.npy"
    if p.exists():
        j = np.load(p)
        print(f"    loaded cached {p.name}  shape={j.shape}", flush=True)
        return j
    j = fit_joint(kind, X_tr, Y_tr, X_te, seed, args.device, args.chunk_size)
    np.save(p, j)
    return j


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=str, default="auto",
                    help="Device string passed to TabPFN. "
                         "'auto' picks a GPU when one is visible, else CPU. "
                         "Pass an explicit 'cuda:N' to pin a card.")
    ap.add_argument("--chunk_size", type=int, default=4000)
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--fit_lp", action="store_true", help="compute the LP joint (cheap)")
    ap.add_argument("--fit_pcc", action="store_true", help="compute the PCC joint (hours)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_global_seeds(args.seeds[0])

    print("Loading data ...", flush=True)
    X_tr, Y_tr, X_te, Y_te, hashes = load_train_test()
    print(f"  Train {X_tr.shape}  Test {X_te.shape}\n", flush=True)

    # ── scenarios ─────────────────────────────────────────────────────────────
    scen = build_scenarios(Y_te)
    rows, revealed, cand_idx, cand_true = scenario_arrays(scen, Y_te)
    S = len(scen)
    print(f"Scenarios (peptide x revealed positive): {S}")
    print(f"  candidate pairs: {cand_true.size}   positives: {int(cand_true.sum())}"
          f"   base rate: {cand_true.mean():.4f}")
    print(f"  Hit@1 ceiling (any candidate positive): "
          f"{(cand_true.sum(axis=1) > 0).mean():.4f}\n", flush=True)

    # ── build ranker score matrices, shape (S, L-1) ───────────────────────────
    rankers = {}

    rng = np.random.RandomState(0)
    rankers["random"] = [rng.rand(S, L - 1) for _ in args.seeds]

    br = load_test_probs(["BR"], args.seeds)["BR"]
    rankers["BR"] = [p[rows[:, None], np.array(CHILD_IDX)[cand_idx]] for p in br]

    # cond-BR: P(a | x, y_revealed = 1) from the imputation study
    cond = []
    ok = True
    for seed in args.seeds:
        mats = {}
        for k, lab in enumerate(ANALYSIS_LABELS):
            f = IMP_PREDS / f"given_{lab}_seed{seed}.npy"
            if not f.exists():
                ok = False
                break
            mats[k] = np.load(f, allow_pickle=True).item()["test_probs"]
        if not ok:
            break
        sc = np.empty((S, L - 1), dtype=np.float64)
        for k in range(L):
            sel = revealed == k
            sc[sel] = mats[k][rows[sel][:, None], cand_idx[sel]]
        cond.append(sc)
    if ok:
        rankers["cond-BR"] = cond
        print("cond-BR ranker built from imputation predictions.", flush=True)
    else:
        print("[skip] cond-BR: imputation predictions not found.", flush=True)

    for kind, flag in (("lp", args.fit_lp), ("pcc", args.fit_pcc)):
        have = all((JOINT_DIR / f"{kind}_joint_seed{s}.npy").exists() for s in args.seeds)
        if not (flag or have):
            print(f"[skip] {kind.upper()}-joint (pass --fit_{kind} to compute).", flush=True)
            continue
        print(f"\nBuilding {kind.upper()} joint rankers ...", flush=True)
        mats = []
        for seed in args.seeds:
            j = get_joint(kind, seed, X_tr, Y_tr, X_te, args)
            marg = np.empty((len(X_te), L, L), dtype=np.float32)   # [row, revealed, label]
            for k in range(L):
                marg[:, k, :] = condition_joint(j.astype(np.float64), k, L, 1)
            sc = marg[rows, revealed][np.arange(S)[:, None], cand_idx]
            mats.append(sc)
            del j, marg
        rankers[f"{kind.upper()}-joint"] = mats

    # ── evaluate ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 92)
    print("  NEXT-ASSAY PRIORITISATION — m = 1 revealed positive")
    print("=" * 92)
    per_seed_rows = []
    for name, mats in rankers.items():
        for seed, sc in zip(args.seeds, mats):
            r = evaluate_ranker(sc, cand_true, KS_HIT, KS_PREC)
            r.update({"ranker": name, "seed": seed})
            per_seed_rows.append(r)
    df = pd.DataFrame(per_seed_rows)
    cols = ["hit@1", "hit@2", "AP_pool"] + [f"prec@{k}" for k in KS_PREC] + \
           [f"enrich@{k}" for k in KS_PREC]
    agg = df.groupby("ranker")[cols].agg(["mean", "std"])
    print("\n-- mean +- sd over seeds --")
    show = pd.DataFrame({c: agg[(c, "mean")].round(4).astype(str) + " ± " +
                            agg[(c, "std")].round(4).astype(str)
                         for c in ["hit@1", "hit@2", "AP_pool", "prec@100",
                                   "prec@500", "prec@1000", "enrich@100", "enrich@1000"]})
    order = [r for r in ["random", "BR", "cond-BR", "LP-joint", "PCC-joint"]
             if r in show.index]
    print(show.reindex(order).to_string())

    # ── per revealed label ────────────────────────────────────────────────────
    print("\n-- Hit@1 by revealed activity (mean over seeds) --")
    rl_rows = []
    for name, mats in rankers.items():
        for seed, sc in zip(args.seeds, mats):
            for k, lab in enumerate(ANALYSIS_LABELS):
                sel = revealed == k
                if sel.sum() == 0:
                    continue
                r = evaluate_ranker(sc[sel], cand_true[sel], (1,), ())
                rl_rows.append({"ranker": name, "seed": seed, "revealed": lab,
                                "n_scenarios": int(sel.sum()),
                                "hit@1": r["hit@1"], "base_rate": r["base_rate"],
                                "ceiling": float((cand_true[sel].sum(axis=1) > 0).mean())})
    df_rl = pd.DataFrame(rl_rows)
    piv = df_rl.groupby(["ranker", "revealed"])["hit@1"].mean().unstack()[ANALYSIS_LABELS]
    meta = df_rl.groupby("revealed")[["n_scenarios", "ceiling"]].first()
    print(piv.reindex(order).round(4).to_string())
    print("\n  scenarios / Hit@1 ceiling per revealed activity:")
    print(meta.reindex(ANALYSIS_LABELS).round(4).to_string())

    # ── paired bootstrap vs BR ────────────────────────────────────────────────
    print("\n-- Paired bootstrap on Hit@1 vs the BR baseline (seed-pooled scores) --",
          flush=True)
    boot = []
    base = np.mean(rankers["BR"], axis=0)
    for name, mats in rankers.items():
        if name == "BR":
            continue
        r = bootstrap_hit_delta(base, np.mean(mats, axis=0), cand_true,
                                k=1, n_bootstraps=args.n_bootstraps)
        boot.append({"comparison": f"{name} - BR", **r})
    df_boot = pd.DataFrame(boot)
    sh = df_boot[["comparison", "delta", "ci_lower", "ci_upper", "pseudo_p",
                  "significant"]].copy()
    for c in ["delta", "ci_lower", "ci_upper"]:
        sh[c] = sh[c].map(lambda v: f"{v:+.4f}")
    print(sh.to_string(index=False))

    # ── homology stratification ───────────────────────────────────────────────
    df_hom = pd.DataFrame()
    if HOMOLOGY_CSV.exists():
        ident = pd.Series(hashes).map(
            pd.read_csv(HOMOLOGY_CSV).set_index("Hash")["max_identity"]).values
        strata = {"ALL": np.ones(S, bool),
                  ">=90% identity": ident[rows] >= 0.9,
                  "<40% identity": ident[rows] < 0.4,
                  "<30% identity": ident[rows] < 0.3}
        hr = []
        for sname, mask in strata.items():
            if mask.sum() < 50:
                continue
            for name, mats in rankers.items():
                v = [evaluate_ranker(sc[mask], cand_true[mask], (1,), ())["hit@1"]
                     for sc in mats]
                hr.append({"stratum": sname, "n_scenarios": int(mask.sum()),
                           "ranker": name, "hit@1": float(np.mean(v)),
                           "base_rate": float(cand_true[mask].mean()),
                           "ceiling": float((cand_true[mask].sum(axis=1) > 0).mean())})
        df_hom = pd.DataFrame(hr)
        print("\n-- Hit@1 by train/test sequence identity --")
        p2 = df_hom.pivot(index="stratum", columns="ranker", values="hit@1")
        info = df_hom.drop_duplicates("stratum").set_index("stratum")[
            ["n_scenarios", "base_rate", "ceiling"]]
        p2 = info.join(p2)
        print(p2.reindex([s for s in ["ALL", ">=90% identity", "<40% identity",
                                      "<30% identity"] if s in p2.index])
              [["n_scenarios", "base_rate", "ceiling"] + order].round(4).to_string())

    # ── save ──────────────────────────────────────────────────────────────────
    df.to_csv(OUT_DIR / "prioritization_per_seed.csv", index=False)
    df_rl.to_csv(OUT_DIR / "prioritization_by_revealed.csv", index=False)
    df_boot.to_csv(OUT_DIR / "prioritization_bootstrap_vs_br.csv", index=False)
    if len(df_hom):
        df_hom.to_csv(OUT_DIR / "prioritization_by_identity.csv", index=False)
    (OUT_DIR / "prioritization_summary.json").write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/assay_prioritization.py",
        "protocol": "m=1 revealed true positive; remaining activities are candidates",
        "labels": ANALYSIS_LABELS,
        "seeds": args.seeds,
        "n_scenarios": int(S),
        "n_candidate_pairs": int(cand_true.size),
        "base_rate": float(cand_true.mean()),
        "hit@1_ceiling": float((cand_true.sum(axis=1) > 0).mean()),
        "rankers": list(rankers),
        "mean_metrics": {k: agg[(k, "mean")].to_dict() for k in cols},
    }, indent=2, default=float))
    print(f"\nSaved → {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(script_name="assay_prioritization.py",
                   log_dir=REPO_ROOT / "logs", sample_interval_s=30.0,
                   extra_meta={"argv": sys.argv}):
        main()
