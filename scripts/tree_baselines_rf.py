"""
Random forest baseline on the same 330 descriptors and the same split as TabPFN.

Backs the random forest rows of the supplementary section "Conventional
tree-ensemble baselines". The default arm reproduces 71.69 +- 0.34 (BR) and
72.03 +- 0.10 (LP) on the full-data scope and 69.69 +- 0.33 (BR) and
71.15 +- 0.07 (LP) on the fold-matched scope, as mean +- sample standard
deviation over seeds 42, 1665 and 8914.

Protocol, mirroring the training protocol of the baseline the paper compares
against. Each transform is fitted on one fold and the two test probability
matrices are averaged:

    fold1      fit on fold 1 (32,948 rows), predict the held-out fold
    fold2      fit on fold 2 (32,922 rows), predict the held-out fold
    ensemble   (P_fold1 + P_fold2) / 2  -- the table's "fold-matched" scope
    fulldata   refit on fold1 + fold2 (65,870 rows) with the hyperparameters
               already selected on the folds -- the table's "full data" scope

Two tuning arms:

    default    scikit-learn's own library defaults, unchanged
    tuned      --n_configs random configurations per (transform, arm) cell,
               ranked on validation average precision at a cheap tree count,
               the top --top_k_refine re-ranked at more trees, and the winner
               refitted at --n_trees_tuned once per seed. The run behind the
               manuscript evaluated 30 of 30 configurations in all four cells.

Selection never touches the held-out fold: a configuration trained on fold 1 is
scored on fold 2 and the reverse, and the full-data cell reuses whichever of the
two fold configurations had the higher validation macro AP. No scaling or
imputation is applied; forests are invariant to monotone rescaling of the inputs.

Known limitation, stated because it bounds what the tuned arm shows:
n_estimators is NOT part of the sampled space. It is the most expensive axis, so
it is fixed per stage (search --n_trees_search, refinement --n_trees_refine,
final --n_trees_tuned, library default 100). The --stages tree_curve pass
measures what that costs on the validation fold. A separate sweep of the selected
configuration to 1,000 trees moved validation mAP-5 by at most 0.21 points across
both transforms and both arms (the four deltas are 0.1698, 0.1525, 0.1980 and
0.2022; binary relevance, fold 1: 66.95 at 200 trees, 67.12 at 1,000), so the
cap is not what separates these forests from TabPFN.

CPU only: scikit-learn's forest has no GPU path, so there is no --device. The
published numbers are from scikit-learn 1.7.2. The fitted trees are fully
determined by random_state and do not depend on --n_jobs, but predict_proba
accumulates per-tree probabilities across threads, so its last bits move by
about 1e-16 between runs and a metric's fourth decimal can follow. That is
orders of magnitude below the seed-to-seed spread the table reports; it is a
property of the original run too, not something introduced here.

One deviation from the run that produced the published numbers: it picked the
final tuned tree count by projecting fit cost against a wall-clock budget and
arrived at 200. Here 200 is simply the default of --n_trees_tuned, so the tuned
arm no longer depends on how fast the machine is. Nothing else about the
fitting or the metric changed; the only other difference is thread pinning,
described above.

Reads data/final/ only. Writes results/analysis_v2/tree_baselines/randomforest/;
cached probability matrices under preds/ are reused only after their SHA-256 and
their recorded configuration both check out.

Usage:
    python scripts/tree_baselines_rf.py
    python scripts/tree_baselines_rf.py --stages default
    python scripts/tree_baselines_rf.py --n_configs 10 --n_trees_tuned 100 --n_jobs 8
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
import sklearn
from sklearn.ensemble import RandomForestClassifier

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, load_dataset, read_table
from src.data.preds_cache import ANALYSIS_LABELS, SEEDS, label_indices
from src.utils import RunLogger
from src.utils.metrics import compute_ap

DATA = REPO_ROOT / "data" / "final"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "tree_baselines" / "randomforest"
PRED_DIR = OUT_DIR / "preds"

MODEL_NAME = "randomforest"
TRANSFORMS = ["br", "lp"]
ARMS = ["fold1", "fold2", "fulldata"]        # 'ensemble' is derived, not fitted
SCOPE = {"fold1": "fold 1 only", "fold2": "fold 2 only",
         "ensemble": "fold-matched", "fulldata": "full data"}

# mAP-4 drops Antimicrobial, the deterministic OR of the other four.
CHILD_IDX = label_indices(ANALYSIS_LABELS)

# Expected shape and row order of the held-out fold. Counts and positives are
# data/final/CHECKSUMS.json; the digest is a SHA-256 over the Hash column in
# file order, which is what pins the row order of every saved matrix.
N_FEATURES = 330
N_ROWS = {"fold1": 32948, "fold2": 32922, "fulldata": 65870, "test": 16489}
TEST_POSITIVES = [3187, 1316, 946, 77, 4235]
TEST_HASH_SHA256 = "d35e4a50ad5cc7a6ad405f36fa14cc05a3ff36fc8683c73eb92e8a45bf8a213d"

# scikit-learn 1.7.2 RandomForestClassifier defaults, unchanged. This is the
# "default" arm of the table; it is deliberately not exposed as a knob.
DEFAULT_CONFIG = {"n_estimators": 100, "max_depth": None, "max_features": "sqrt",
                  "min_samples_leaf": 1, "min_samples_split": 2,
                  "class_weight": None, "bootstrap": True}


# ── search space ──────────────────────────────────────────────────────────────
def sample_configs(n, rng):
    """
    Draw n distinct configurations, rejecting duplicates.

    The draw order fixes which configurations a given seed produces, so it is
    kept exactly as it was when the published numbers were computed: max_depth,
    max_features, min_samples_leaf, min_samples_split, class_weight, bootstrap.
    n_estimators is absent by design (see the module docstring).
    """
    max_features_choices = ["sqrt", "log2", 0.1, 0.3, 0.5]
    max_depth_choices = [None, 10, 20, 40]
    class_weight_choices = [None, "balanced", "balanced_subsample"]
    out, seen = [], set()
    while len(out) < n:
        cfg = dict(
            max_depth=max_depth_choices[rng.randint(len(max_depth_choices))],
            max_features=max_features_choices[rng.randint(len(max_features_choices))],
            min_samples_leaf=int(rng.randint(1, 21)),
            min_samples_split=int(rng.randint(2, 21)),
            class_weight=class_weight_choices[rng.randint(len(class_weight_choices))],
            bootstrap=bool(rng.randint(2)),
        )
        key = json.dumps(cfg, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append(cfg)
    return out


# ── model helpers ─────────────────────────────────────────────────────────────
def _rf(cfg, n_estimators, random_state, n_jobs):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=cfg["max_depth"],
        max_features=cfg["max_features"],
        min_samples_leaf=cfg["min_samples_leaf"],
        min_samples_split=cfg["min_samples_split"],
        class_weight=cfg["class_weight"],
        bootstrap=cfg["bootstrap"],
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=0,
    )


def _pos_col(model, P):
    """Probability of class 1, robust to a degenerate single-class fit."""
    cls = list(model.classes_)
    if 1 in cls:
        return P[:, cls.index(1)]
    return np.zeros(P.shape[0], dtype=np.float64)


def fit_predict_br(Xtr, Ytr, X_eval, cfg, n_estimators, seed, n_jobs):
    """Binary relevance: one forest per label. -> (matrices, fit_s, predict_s)."""
    outs = [np.zeros((X.shape[0], len(LABEL_COLS)), dtype=np.float64) for X in X_eval]
    fit_s = pred_s = 0.0
    for j in range(len(LABEL_COLS)):
        m = _rf(cfg, n_estimators, seed * 1000 + j, n_jobs)
        t0 = time.perf_counter()
        m.fit(Xtr, Ytr[:, j])
        fit_s += time.perf_counter() - t0
        for k, X in enumerate(X_eval):
            t1 = time.perf_counter()
            P = m.predict_proba(X)
            pred_s += time.perf_counter() - t1
            outs[k][:, j] = _pos_col(m, P)
        del m
    return outs, fit_s, pred_s


def fit_predict_lp(Xtr, Ytr, X_eval, cfg, n_estimators, seed, n_jobs):
    """
    Label powerset: one multiclass forest over the label profiles observed in
    TRAINING, with per-label marginals recovered as P(y_j=1|x) = sum over
    profiles whose bit j is set. That is the same marginalisation as
    src/models/label_powerset.py; it is written out here rather than reused
    because that class wraps TabPFN, not a scikit-learn estimator. Profiles
    absent from training receive zero probability, which the coverage block in
    main() quantifies.
    """
    bits = np.array(["".join(r.astype(str)) for r in Ytr.astype(np.int32)])
    uniq = sorted(set(bits))
    cls_to_id = {c: i for i, c in enumerate(uniq)}
    id_to_bits = {i: c for i, c in enumerate(uniq)}
    y_mc = np.array([cls_to_id[b] for b in bits], dtype=np.int32)

    m = _rf(cfg, n_estimators, seed * 1000 + 99, n_jobs)
    t0 = time.perf_counter()
    m.fit(Xtr, y_mc)
    fit_s = time.perf_counter() - t0

    outs, pred_s = [], 0.0
    for X in X_eval:
        t1 = time.perf_counter()
        mc = m.predict_proba(X)
        pred_s += time.perf_counter() - t1
        P = np.zeros((X.shape[0], len(LABEL_COLS)), dtype=np.float64)
        for k, cid in enumerate(m.classes_):
            b = id_to_bits.get(int(cid), "")
            for j in range(len(LABEL_COLS)):
                if j < len(b) and b[j] == "1":
                    P[:, j] += mc[:, k]
        outs.append(P)
    del m
    return outs, fit_s, pred_s, len(uniq)


def fit_predict(transform, Xtr, Ytr, X_eval, cfg, n_estimators, seed, n_jobs):
    if transform == "br":
        o, f, p = fit_predict_br(Xtr, Ytr, X_eval, cfg, n_estimators, seed, n_jobs)
        return o, f, p, len(LABEL_COLS)
    return fit_predict_lp(Xtr, Ytr, X_eval, cfg, n_estimators, seed, n_jobs)


# ── metrics ───────────────────────────────────────────────────────────────────
def ap_x100(Y, P):
    """Per-label AP in percentage points, the convention every table in the paper uses."""
    aps, _ = compute_ap(Y, P)
    return [100.0 * a for a in aps]


def macro(aps):
    """(mAP-5, mAP-4) from a per-label AP list."""
    return float(np.mean(aps)), float(np.mean([aps[j] for j in CHILD_IDX]))


# ── prediction cache ──────────────────────────────────────────────────────────
def _sha(P):
    return hashlib.sha256(np.ascontiguousarray(P, dtype=np.float32).tobytes()).hexdigest()


def _cfg_key(cfg, n_estimators):
    return json.dumps({**cfg, "n_estimators": int(n_estimators)}, sort_keys=True, default=str)


def save_probs(path, P, meta):
    np.save(path, {**meta, "label_cols": list(LABEL_COLS),
                   "test_probs": P, "sha256": _sha(P)}, allow_pickle=True)


def load_probs(path, cfg=None, n_estimators=None):
    """
    Reuse a cached test matrix, but only once it checks out.

    Verifies the label order and the stored SHA-256, and, when a configuration is
    given, that the matrix was produced under that configuration and tree count.
    A cache written by a run with different settings is refitted rather than
    silently mixed into the table.
    """
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True).item()
    assert list(d["label_cols"]) == list(LABEL_COLS), f"label order mismatch in {path}"
    P = np.asarray(d["test_probs"], dtype=np.float32)
    assert _sha(P) == d["sha256"], f"SHA-256 mismatch in {path}"
    if cfg is not None and d.get("config_key") != _cfg_key(cfg, n_estimators):
        print(f"  {path.name} was cached under other settings, refitting", flush=True)
        return None
    return P


# ── alignment check ───────────────────────────────────────────────────────────
def verify_alignment(Yt):
    """
    Confirm the matrix being scored is the test fold the manuscript scored.

    Three independent handles: the row count, the per-label positive counts, and
    a SHA-256 over the Hash column in file order. A re-exported or reordered test
    table changes the digest and stops the run here, rather than producing a
    plausible but incomparable number.
    """
    tbl = read_table(DATA / "final_test.csv", columns=["Hash"] + list(LABEL_COLS))
    hashes = tbl["Hash"].tolist()
    labels = tbl[LABEL_COLS].values.astype(np.int32)
    digest = hashlib.sha256("\n".join(map(str, hashes)).encode()).hexdigest()
    pos = Yt.sum(0).tolist()
    assert len(hashes) == N_ROWS["test"], f"test rows {len(hashes)} != {N_ROWS['test']}"
    assert np.array_equal(labels, Yt), "loaded labels disagree with the test table"
    assert pos == TEST_POSITIVES, f"test positives {pos} != {TEST_POSITIVES}"
    assert digest == TEST_HASH_SHA256, (
        f"test row-order fingerprint {digest[:12]} != {TEST_HASH_SHA256[:12]}; "
        "the test table is not the one these results were computed on")
    print(f"row order verified: {len(hashes):,} rows, positives {pos}, "
          f"Hash sha256 {digest[:12]}", flush=True)
    return digest


def profile_coverage(Ytr, Yt):
    """LP's caveat in numbers: test label profiles the training fold never showed."""
    def prof(Y):
        return set("".join(r.astype(str)) for r in Y.astype(np.int32))
    tr, te = prof(Ytr), prof(Yt)
    absent = te - tr
    return {"n_profiles_train": len(tr), "n_test_profiles": len(te),
            "n_test_profiles_absent_from_train": len(absent),
            "test_rows_in_absent_profiles": int(sum(
                1 for r in Yt.astype(np.int32)
                if "".join(r.astype(str)) in absent))}


def tree_count_curve(cfg, Xtr, Ytr, Xva, Yva, points, tune_seed, n_jobs):
    """
    What the tree-count cap costs, on the VALIDATION fold only.

    One forest per label grown incrementally with warm_start, so each tree count
    is a prefix of the next and the points are directly comparable. The held-out
    fold is never touched here: this measures a cut in the search space, not
    performance.
    """
    models = [_rf(cfg, points[0], tune_seed * 1000 + j, n_jobs)
              for j in range(len(LABEL_COLS))]
    for m in models:
        m.set_params(warm_start=True)
    P = np.zeros((Xva.shape[0], len(LABEL_COLS)))
    rows = []
    for n in points:
        for j, m in enumerate(models):
            m.set_params(n_estimators=n)
            m.fit(Xtr, Ytr[:, j])
            P[:, j] = _pos_col(m, m.predict_proba(Xva))
        m5, m4 = macro(ap_x100(Yva, P))
        rows.append({"n_estimators": int(n), "val_mAP5": m5, "val_mAP4": m4})
        print(f"  trees={n}: validation mAP-5 {m5:.4f}", flush=True)
    del models
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--tune_seed", type=int, default=42,
                    help="Configurations are searched once at this seed and reused "
                         "for the others, so the tuned arm's seed spread is fit "
                         "noise rather than selection noise.")
    ap.add_argument("--n_configs", type=int, default=30,
                    help="Random configurations per (transform, arm) cell. The run "
                         "behind the manuscript evaluated 30 of 30 in all four cells.")
    ap.add_argument("--n_trees_search", type=int, default=30,
                    help="Tree count for the cheap ranking pass.")
    ap.add_argument("--n_trees_refine", type=int, default=120,
                    help="Tree count for re-ranking the top configurations.")
    ap.add_argument("--top_k_refine", type=int, default=3,
                    help="How many search winners are re-ranked. 0 keeps the search "
                         "ranking as final.")
    ap.add_argument("--n_trees_tuned", type=int, default=200,
                    help="Tree count of the final tuned fits.")
    ap.add_argument("--tree_curve_points", type=int, nargs="+", default=None,
                    help="Tree counts for the sensitivity pass. Default: the search, "
                         "library-default and final tuned counts.")
    ap.add_argument("--n_jobs", type=int, default=12,
                    help="Forest parallelism. Default 12, the value the published "
                         "run pinned, so a bare run matches it and does not take "
                         "every core of a shared machine; pass -1 for all cores. "
                         "The fitted trees do not depend on it; thread-order "
                         "accumulation inside predict_proba can still move a "
                         "metric's last decimals.")
    ap.add_argument("--stages", nargs="+", default=["default", "tuned", "tree_curve"],
                    choices=["default", "tuned", "tree_curve"],
                    help="A partial run writes partial tables; run every stage to "
                         "rebuild them in full.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"scikit-learn {sklearn.__version__}  numpy {np.__version__}  "
          f"pandas {pd.__version__}  device cpu  n_jobs {args.n_jobs}", flush=True)

    # ---- data ---------------------------------------------------------------
    X1, Y1, feat = load_dataset(str(DATA / "final_fold1.csv"))
    X2, Y2, _ = load_dataset(str(DATA / "final_fold2.csv"), feature_cols=feat)
    Xt, Yt, _ = load_dataset(str(DATA / "final_test.csv"), feature_cols=feat)
    assert len(feat) == N_FEATURES, f"expected {N_FEATURES} descriptors, got {len(feat)}"
    assert X1.shape[0] == N_ROWS["fold1"] and X2.shape[0] == N_ROWS["fold2"]
    verify_alignment(Yt)

    Xfull = np.vstack([X1, X2])
    Yfull = np.vstack([Y1, Y2])
    assert Xfull.shape[0] == N_ROWS["fulldata"]
    train_of = {"fold1": (X1, Y1), "fold2": (X2, Y2), "fulldata": (Xfull, Yfull)}
    # fold1 validates on fold2 and the reverse; the held-out fold appears nowhere.
    search_arms = {"fold1": (X1, Y1, X2, Y2), "fold2": (X2, Y2, X1, Y1)}
    print(f"fold1 {X1.shape}  fold2 {X2.shape}  full {Xfull.shape}  test {Xt.shape}",
          flush=True)

    coverage = {k: profile_coverage(v[1], Yt) for k, v in train_of.items()}
    for k, v in coverage.items():
        print(f"LP profile coverage [{k}]: {v}", flush=True)

    results, timings, stage_s = [], [], {}

    def run_and_save(transform, arm, tuning, seed, cfg, n_estimators):
        """Fit on this arm's training rows, predict the held-out fold, cache it."""
        path = PRED_DIR / f"{MODEL_NAME}_{transform}_{arm}_{tuning}_seed{seed}.npy"
        cached = load_probs(path, cfg, n_estimators)
        if cached is not None:
            print(f"  reusing {path.name}", flush=True)
            return cached
        Xtr, Ytr = train_of[arm]
        outs, fit_s, pred_s, ncls = fit_predict(
            transform, Xtr, Ytr, [Xt], cfg, n_estimators, seed, args.n_jobs)
        P = outs[0].astype(np.float32)
        save_probs(path, P, {"model": MODEL_NAME, "transform": transform, "arm": arm,
                             "tuning": tuning, "seed": int(seed),
                             "config_key": _cfg_key(cfg, n_estimators)})
        timings.append({"transform": transform, "arm": arm, "tuning": tuning,
                        "seed": seed, "n_train_rows": int(Xtr.shape[0]),
                        "n_estimators": int(n_estimators),
                        "n_models": 1 if transform == "lp" else len(LABEL_COLS),
                        "n_classes": int(ncls), "fit_s": round(fit_s, 2),
                        "predict_test_s": round(pred_s, 2), "n_jobs": args.n_jobs})
        print(f"  {transform}/{arm}/{tuning}/seed{seed}: trees={n_estimators} "
              f"fit={fit_s:.1f}s predict={pred_s:.1f}s", flush=True)
        return P

    def score_arms(transform, tuning, seed, arm_P):
        """Average the two fold arms, then record every arm's test metrics."""
        ens = ((arm_P["fold1"] + arm_P["fold2"]) / 2.0).astype(np.float32)
        save_probs(PRED_DIR / f"{MODEL_NAME}_{transform}_ensemble_{tuning}_seed{seed}.npy",
                   ens, {"model": MODEL_NAME, "transform": transform, "arm": "ensemble",
                         "tuning": tuning, "seed": int(seed),
                         "config_key": "mean of the fold1 and fold2 matrices"})
        arm_P["ensemble"] = ens
        for arm, P in arm_P.items():
            aps = ap_x100(Yt, P)
            m5, m4 = macro(aps)
            results.append({"model": MODEL_NAME, "transform": transform, "arm": arm,
                            "scope": SCOPE[arm], "tuning": tuning, "seed": seed,
                            **{f"AP_{c}": aps[i] for i, c in enumerate(LABEL_COLS)},
                            "mAP5": m5, "mAP4": m4})

    # ---- stage 1: library defaults ------------------------------------------
    if "default" in args.stages:
        print("\n=== library defaults (untuned) ===", flush=True)
        s0 = time.perf_counter()
        dcfg = {k: v for k, v in DEFAULT_CONFIG.items() if k != "n_estimators"}
        for transform in TRANSFORMS:
            for seed in args.seeds:
                arm_P = {arm: run_and_save(transform, arm, "default", seed, dcfg,
                                           DEFAULT_CONFIG["n_estimators"])
                         for arm in ARMS}
                score_arms(transform, "default", seed, arm_P)
        stage_s["default_s"] = round(time.perf_counter() - s0, 1)

    # ---- stages 2-4: randomised search, refinement, tuned fits --------------
    selected, search_rows, refine_rows = {}, [], []
    n_evaluated = 0

    def score_on_validation(transform, arm, ci, cfg, n_trees, stage, rows):
        """Fit on this arm's fold, score the other fold, append a trace row."""
        Xtr, Ytr, Xva, Yva = search_arms[arm]
        outs, fit_s, pred_s, _ = fit_predict(transform, Xtr, Ytr, [Xva], cfg,
                                             n_trees, args.tune_seed, args.n_jobs)
        m5, m4 = macro(ap_x100(Yva, outs[0]))
        rows.append({"config_id": ci, "arm": arm, "transform": transform,
                     "stage": stage, "n_trees": n_trees, "val_mAP5": m5,
                     "val_mAP4": m4, "fit_s": round(fit_s, 2),
                     "pred_s": round(pred_s, 2), **cfg})
        return m5

    if "tuned" in args.stages:
        print(f"\n=== randomised search: {args.n_configs} configurations x "
              f"{len(TRANSFORMS)} transforms x {len(search_arms)} arms, "
              f"{args.n_trees_search} trees ===", flush=True)
        s0 = time.perf_counter()
        configs = sample_configs(args.n_configs, np.random.RandomState(args.tune_seed))
        for ci, cfg in enumerate(configs):
            for arm in search_arms:
                for transform in TRANSFORMS:
                    score_on_validation(transform, arm, ci, cfg,
                                        args.n_trees_search, "search", search_rows)
            n_evaluated += 1
            print(f"  config {ci + 1}/{len(configs)} "
                  f"({(time.perf_counter() - s0) / 60:.1f} min) {cfg}", flush=True)
        stage_s["search_s"] = round(time.perf_counter() - s0, 1)
        sdf = pd.DataFrame(search_rows)
        sdf.to_csv(OUT_DIR / "search_trace.csv", index=False)

        print(f"\n=== refinement: top {args.top_k_refine} per cell at "
              f"{args.n_trees_refine} trees ===", flush=True)
        s0 = time.perf_counter()
        for transform in TRANSFORMS:
            for arm in search_arms:
                # sdf["transform"] -- sdf.transform is the DataFrame method.
                sub = sdf[(sdf["transform"] == transform) & (sdf["arm"] == arm)
                          ].sort_values("val_mAP5", ascending=False)
                assert len(sub) > 0, f"no search rows for {transform}/{arm}"
                top = sub.head(args.top_k_refine)["config_id"].tolist()
                best = (None, -1.0, None)
                for ci in top:
                    m5 = score_on_validation(transform, arm, ci, configs[ci],
                                             args.n_trees_refine, "refine", refine_rows)
                    if m5 > best[1]:
                        best = (ci, m5, configs[ci])
                if best[0] is None:               # --top_k_refine 0: keep the ranking
                    ci = int(sub.iloc[0]["config_id"])
                    best, stage_used = (ci, float(sub.iloc[0]["val_mAP5"]), configs[ci]), "search"
                else:
                    stage_used = "refine"
                selected[(transform, arm)] = {
                    "config_id": int(best[0]), "val_mAP5": best[1], "config": best[2],
                    "selected_at_stage": stage_used,
                    "search_rank_of_selected": top.index(best[0]) + 1 if best[0] in top else -1}
                print(f"  selected {transform}/{arm}: config {best[0]} "
                      f"val mAP-5 {best[1]:.4f} ({stage_used}) {best[2]}", flush=True)
        stage_s["refine_s"] = round(time.perf_counter() - s0, 1)
        pd.DataFrame(refine_rows).to_csv(OUT_DIR / "refine_trace.csv", index=False)

        # The full-data cell has no validation fold of its own, so it reuses
        # whichever fold arm scored higher. Still never the held-out fold.
        for transform in TRANSFORMS:
            a, b = selected[(transform, "fold1")], selected[(transform, "fold2")]
            win = a if a["val_mAP5"] >= b["val_mAP5"] else b
            selected[(transform, "fulldata")] = dict(
                win, source_arm="fold1" if win is a else "fold2")
            print(f"  fulldata [{transform}] reuses the "
                  f"{selected[(transform, 'fulldata')]['source_arm']} configuration",
                  flush=True)

        print(f"\n=== tuned fits at {args.n_trees_tuned} trees ===", flush=True)
        s0 = time.perf_counter()
        for transform in TRANSFORMS:
            for seed in args.seeds:
                arm_P = {arm: run_and_save(transform, arm, "tuned", seed,
                                           selected[(transform, arm)]["config"],
                                           args.n_trees_tuned)
                         for arm in ARMS}
                score_arms(transform, "tuned", seed, arm_P)
        stage_s["tuned_s"] = round(time.perf_counter() - s0, 1)

    # ---- stage 5: tree-count sensitivity ------------------------------------
    tree_curve = []
    if "tree_curve" in args.stages:
        if ("br", "fold1") not in selected:
            print("\ntree_curve needs the configuration chosen by --stages tuned; "
                  "skipping", flush=True)
        else:
            points = sorted(set(args.tree_curve_points or
                                [args.n_trees_search, 100, args.n_trees_tuned]))
            print(f"\n=== tree-count sensitivity (validation fold, BR, fold1): "
                  f"{points} ===", flush=True)
            s0 = time.perf_counter()
            Xtr, Ytr, Xva, Yva = search_arms["fold1"]
            tree_curve = tree_count_curve(selected[("br", "fold1")]["config"],
                                          Xtr, Ytr, Xva, Yva, points,
                                          args.tune_seed, args.n_jobs)
            stage_s["tree_curve_s"] = round(time.perf_counter() - s0, 1)

    # ---- tables -------------------------------------------------------------
    if not results:
        print("\nNo test-fold results in this run; nothing to aggregate.", flush=True)
        return
    rdf = pd.DataFrame(results)
    rdf.to_csv(OUT_DIR / "per_seed.csv", index=False)
    if timings:
        pd.DataFrame(timings).to_csv(OUT_DIR / "timings.csv", index=False)

    metric_cols = [f"AP_{c}" for c in LABEL_COLS] + ["mAP5", "mAP4"]
    keys = ["model", "transform", "arm", "scope", "tuning"]
    # std is pandas' sample standard deviation (ddof=1), as the table reports.
    agg = rdf.groupby(keys)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["n_seeds"] = len(args.seeds)
    agg.to_csv(OUT_DIR / "summary_by_arm.csv", index=False)

    # The four cells the supplementary table quotes, straight from this run.
    man = agg[(agg["tuning"] == "default") & agg["arm"].isin(["fulldata", "ensemble"])]
    manuscript_rows = {
        f"{r['transform'].upper()}|{r['scope']}":
            f"{r['mAP5_mean']:.2f} +- {r['mAP5_std']:.2f}"
        for _, r in man.iterrows()}

    payload = {
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/tree_baselines_rf.py",
        "backs": "supplementary table of conventional tree-ensemble baselines, "
                 "random forest rows",
        "model": MODEL_NAME,
        "library": f"scikit-learn {sklearn.__version__}",
        "device": "cpu",
        "n_jobs": args.n_jobs,
        "seeds": list(args.seeds),
        "tune_seed": args.tune_seed,
        "protocol": (
            "Train on fold 1 and validate on fold 2, then swap; average the two "
            "test probability matrices for the fold-matched scope; refit on "
            "fold1+fold2 with the selected hyperparameters for the full-data "
            "scope. The held-out fold is never used for tuning, thresholding or "
            "model selection."),
        "metric": "per-label average precision, macro-averaged, x100 "
                  "(src.utils.metrics.compute_ap); mAP4 excludes the "
                  "Antimicrobial OR-parent",
        "reproducibility": (
            "The fitted trees are determined by random_state and are independent "
            "of n_jobs. predict_proba accumulates per-tree probabilities across "
            "threads, so repeated runs can differ at about 1e-16 in the "
            "probabilities and in the fourth decimal of a metric."),
        "label_order": list(LABEL_COLS),
        "n_features": len(feat),
        "n_rows": {k: int(v) for k, v in N_ROWS.items()},
        "test_positives": TEST_POSITIVES,
        "row_order_verified": True,
        "test_hash_column_sha256": TEST_HASH_SHA256,
        "default_config": DEFAULT_CONFIG,
        "search_space": {
            "n_estimators": "NOT SAMPLED -- fixed per stage, see n_estimators_not_sampled",
            "max_depth": [None, 10, 20, 40],
            "max_features": ["sqrt", "log2", 0.1, 0.3, 0.5],
            "min_samples_leaf": "uniform integer 1..20",
            "min_samples_split": "uniform integer 2..20",
            "class_weight": [None, "balanced", "balanced_subsample"],
            "bootstrap": [True, False],
            "sampler": f"numpy RandomState({args.tune_seed}), duplicates rejected"},
        "search_budget": {
            "tuned_stage_run": "tuned" in args.stages,
            "n_configs_requested": args.n_configs if "tuned" in args.stages else 0,
            "n_configs_evaluated": n_evaluated,
            "n_trees_search": args.n_trees_search,
            "n_trees_refine": args.n_trees_refine,
            "refine_top_k": args.top_k_refine,
            "n_trees_final_tuned": args.n_trees_tuned,
            "n_trees_default": DEFAULT_CONFIG["n_estimators"],
            "selection_metric": "macro average precision over the 5 labels on the "
                                "validation fold",
            "tuned_once_at_seed": args.tune_seed},
        "selected_configs": {
            f"{t}|{a}": {
                "config_id": selected[(t, a)]["config_id"],
                "val_mAP5": round(selected[(t, a)]["val_mAP5"], 4),
                "selected_at_stage": selected[(t, a)]["selected_at_stage"],
                "search_rank_of_selected": selected[(t, a)]["search_rank_of_selected"],
                "source_arm": selected[(t, a)].get("source_arm", a),
                "n_estimators": args.n_trees_tuned,
                **selected[(t, a)]["config"]}
            for t in TRANSFORMS for a in ARMS if (t, a) in selected},
        "lp_profile_coverage": coverage,
        "tree_count_curve_validation_fold": tree_curve,
        "n_estimators_not_sampled": (
            "n_estimators was left out of the sampled space and fixed per stage "
            f"(search {args.n_trees_search}, refine {args.n_trees_refine}, final "
            f"tuned {args.n_trees_tuned}, library default "
            f"{DEFAULT_CONFIG['n_estimators']}). It is the most expensive axis in "
            "the space. tree_count_curve_validation_fold measures what the cap "
            "costs, on the validation fold only."),
        "stages_run": list(args.stages),
        "stage_wall_clock_s": stage_s,
        "total_wall_clock_s": round(time.perf_counter() - t_start, 1),
        "manuscript_rows_mAP5": manuscript_rows,
    }
    (OUT_DIR / "tree_baselines_rf.json").write_text(json.dumps(payload, indent=2,
                                                               default=str))

    # ---- report -------------------------------------------------------------
    show = agg[["transform", "scope", "tuning", "mAP5_mean", "mAP5_std",
                "mAP4_mean", "mAP4_std"]].sort_values(["transform", "tuning", "scope"])
    print("\n" + show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if manuscript_rows:
        print("\nSupplementary table cells (default arm, mAP-5):")
        for k, v in sorted(manuscript_rows.items()):
            print(f"  {k:24s} {v}")
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(script_name="tree_baselines_rf.py",
                   log_dir=REPO_ROOT / "logs", sample_interval_s=30.0,
                   extra_meta={"argv": sys.argv}):
        main()
