#!/usr/bin/env python
"""
CatBoost tree-ensemble baseline, under the manuscript's own split and protocol.

Backs the CatBoost rows of the supplementary table "Conventional tree-ensemble
baselines". The published run reported, as mAP-5 x 100 on the 16,489-row test
fold, mean +/- sd over seeds {42, 1665, 8914}, at library defaults:

    full-data      BR 72.77 +/- 0.29     LP 73.39 +/- 0.23
    fold-matched   BR 71.35 +/- 0.05     LP 71.74 +/- 0.24

"fold-matched" is the ``ensemble`` arm below, "full-data" is the ``fulldata``
arm, and both are the *default* variant: CatBoostClassifier with nothing set but
the seed, the thread count, verbosity and task_type. No hyperparameter search
enters those four cells, so ``--variants default`` reproduces them without
running one. The tuned variant is reported alongside because TabPFN itself
received no tuning, so both comparisons are on the table.

Protocol (the paper's fold-matched protocol, matching how ESCAPE was trained)
    fold1     fit on fold 1 (32,948 rows), validate on fold 2 -> select
              hyperparameters and early-stop -> predict the test set
    fold2     fit on fold 2 (32,922 rows), validate on fold 1 -> likewise
    ensemble  elementwise mean of the two arms' test probability matrices
              (same seed, same variant); this is the fold-matched arm
    fulldata  refit on fold1 + fold2 (65,870 rows) with the hyperparameters
              already chosen on the validation folds; predict the test set

The test fold is used for nothing but ``predict_proba``. No threshold, no
hyperparameter, no early-stopping decision and no model selection ever sees it.

Transforms
    br   binary relevance: one CatBoostClassifier per label, 5 per arm.
    lp   label powerset: one multiclass CatBoostClassifier over the label
         profiles OBSERVED IN TRAINING, with per-label marginals recovered by
         summing the profile posterior over profiles whose bit j is set,
         exactly as src/models/label_powerset.py does for TabPFN. Profiles
         absent from training receive zero probability -- the same caveat the
         manuscript states for its own LP arm. Fold 1 holds 16 of the 32
         possible profiles, fold 2 holds 15 (it lacks 01111, a single peptide),
         fold1 + fold2 holds 16.

Tuning, and what the published run actually spent
    Up to ``--n_configs`` configurations are drawn per (transform, arm) and
    scored on the validation fold by average precision, under a wall-clock
    ceiling of ``--search_deadline_min`` per cell that never stops a search
    below ``--min_configs``. The supplementary text's nominal budget is 30.
    THE PUBLISHED RUN DID NOT USE IT: it was bounded at 10 per cell under the
    same 25-minute ceiling, and scored br/fold1 7, br/fold2 7, lp/fold1 10,
    lp/fold2 10. ``--n_configs`` therefore DEFAULTS TO 10, so a bare run
    reproduces the published numbers; pass ``--n_configs 30`` for the nominal
    budget, which will not reproduce them. How far a cell
    gets is wall-clock dependent and so machine dependent; this script records
    and prints the count per cell, and that count is what should be reported,
    not the budget. Draws are sequential from one seeded generator, so the
    first ten configurations are the same whatever ``--n_configs`` is, so the
    default bound reproduces the published search exactly.

    Tuning happens at seed 42 only; the selected configuration is reused
    unchanged for the other seeds, with no per-seed re-tuning. The search runs
    on the FULL training fold. An 8,000-row stratified subsample was measured
    and abandoned: CatBoost's cost here is dominated by split evaluation (330
    features x up to 254 borders x 2^depth leaves) and is nearly independent of
    the row count, so subsampling cut one probe fit only from ~77 s to ~51-65 s
    (depth 8, 600 iterations) while dropping validation AP on the probe label
    from 0.6348 to 0.5244. ``auto_class_weights`` is searched over
    {None, 'Balanced'} so the validation fold, not the author, decides whether
    class re-weighting helps; the default variant does none.

    BR selection takes the per-label argmax. The five binary-relevance models
    are independent, so maximising macro AP over the product space of one
    configuration per label decomposes exactly into a per-label argmax: macro-AP
    selection over a strictly larger space than one shared configuration, hence
    the stronger baseline. The shared-configuration winner is recorded too,
    under tuning.br_shared_best. For the full-data arm no validation set is
    left and the test fold may not supply one, so the configuration taken
    forward is whichever arm's winner had the higher validation AP, with the
    iteration count the mean of the two arms' early-stopped best iterations at
    that seed.

Caveats that work against this baseline, stated rather than buried
  * ``iterations`` is sampled from [200, 2000] but capped at
    ``--tune_iteration_cap`` (default 600) in the search AND in the tuned final
    fits, so the configuration scored is the configuration used. How many
    selected configurations were still improving at that cap is recorded per
    cell; where it is non-zero the tuned number is a mild UNDER-estimate of an
    unbounded search. In the published run: 4 of 5 per-label configurations for
    br/fold1, 2 of 5 for br/fold2, neither LP cell. The cap does not touch the
    default variant, which sets no ``iterations`` at all and so runs CatBoost's
    library default of 1000.
  * CatBoost has no PRAUC metric for multiclass objectives, so the LP search
    early-stops on MultiClass log-loss, which is NOT the selection metric.
    Binary models do early-stop on PRAUC, the quantity they are selected by.
    With 16 profiles of which one ('00000') holds ~74% of the training rows,
    log-loss plateaus early; in the published run several sampled
    configurations stopped after a few dozen iterations and scored 0.37-0.49
    macro validation AP, against 0.63-0.67 for those whose log-loss kept
    improving. The configuration finally selected was not one of the truncated
    ones, so the selected model is not itself handicapped; what is reduced is
    the effective size of the LP search space. The untuned LP arm is the
    control for this.
  * ``--device CPU`` (the default) is what produced the published numbers; GPU
    CatBoost uses different split and histogram algorithms and will not
    reproduce them. ``--n_threads`` is a speed knob, not a results knob: the
    default br/fold1/seed42 cell was refitted at thread_count 12 and at 4 and
    reproduced the stored matrix bit for bit either way. The published run used
    thread_count 12 and 16,131 s in total, of which 5,085 s was the search.

Reads  data/final/final_fold1, final_fold2, final_test (Parquet or CSV).
Writes results/tree_baselines/catboost/ and the probability matrices under
       results/tree_baselines/preds/, which scripts/tree_baselines_collate.py
       reads to build the supplementary table. Nothing else is touched.

Usage:
    python scripts/tree_baselines_catboost.py --variants default  # published cells, no search
    python scripts/tree_baselines_catboost.py                     # all of it, published bound
    python scripts/tree_baselines_catboost.py --stage tune        # search and fit as two jobs
    python scripts/tree_baselines_catboost.py --stage fit
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import sys
import time

import catboost
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, load_dataset, read_table
from src.data.preds_cache import ANALYSIS_LABELS
from src.utils import RunLogger
from src.utils.metrics import compute_ap

DATA_DIR = REPO_ROOT / "data" / "final"
OUT_DIR = REPO_ROOT / "results" / "tree_baselines" / "catboost"
PRED_DIR = REPO_ROOT / "results" / "tree_baselines" / "preds"

MODEL = "catboost"
SEEDS = [42, 1665, 8914]
TUNE_SEED = 42                 # tuned once at seed 42, reused for the others
ARMS_TRAIN = ["fold1", "fold2"]
ARMS_ALL = ["fold1", "fold2", "ensemble", "fulldata"]

N_TEST = 16489
N_FEATURES = 330
N_FOLD1 = 32948
N_FOLD2 = 32922
# SHA-256 of the test file's Hash column in file order. Identical in the run
# that produced the published numbers; asserted so a re-ordered or re-built
# feature matrix cannot silently produce incomparable rows.
TEST_ORDER_SHA256 = "d35e4a50ad5cc7a6ad405f36fa14cc05a3ff36fc8683c73eb92e8a45bf8a213d"
# Antimicrobial is a deterministic OR of the other four; mAP-4 drops it.
ANALYSIS_IDX = [LABEL_COLS.index(c) for c in ANALYSIS_LABELS]

SEARCH_SPACE = {
    "iterations": "uniform integer [200, 2000], then capped at --tune_iteration_cap",
    "depth": "uniform integer [4, 10]",
    "learning_rate": "log-uniform [0.01, 0.3]",
    "l2_leaf_reg": "log-uniform [1, 30]",
    "random_strength": "uniform [0, 10]",
    "bagging_temperature": "uniform [0, 1]",
    "border_count": "uniform integer [128, 254]",
    "auto_class_weights": "categorical {None, 'Balanced'}, p=0.5 each",
}


def log(msg):
    """Timestamped progress line. RunLogger captures stdout into the transcript."""
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────── data ─────────
def load_data():
    """
    Load the three matrices and verify that the test row order is the published one.

    The loader's own output is checked against a second, independent read of the
    test table: the five label columns and three descriptor columns (first,
    middle, last) must agree element by element. That makes every saved .npy
    row-aligned with data/final/final_test, independently of the loader.
    """
    t0 = time.time()
    X1, Y1, fcols = load_dataset(str(DATA_DIR / "final_fold1.csv"))
    X2, Y2, f2 = load_dataset(str(DATA_DIR / "final_fold2.csv"), feature_cols=fcols)
    Xt, Yt, f3 = load_dataset(str(DATA_DIR / "final_test.csv"), feature_cols=fcols)
    assert f2 == fcols and f3 == fcols, "feature column order differs between the three files"
    assert len(fcols) == N_FEATURES, f"expected {N_FEATURES} descriptors, got {len(fcols)}"
    assert X1.shape[0] == N_FOLD1 and X2.shape[0] == N_FOLD2 and Xt.shape[0] == N_TEST, (
        f"unexpected row counts: {X1.shape[0]}, {X2.shape[0]}, {Xt.shape[0]}"
    )

    probe_cols = [fcols[0], fcols[len(fcols) // 2], fcols[-1]]
    raw = read_table(DATA_DIR / "final_test.csv", columns=["Hash"] + LABEL_COLS + probe_cols)
    assert len(raw) == N_TEST
    assert np.array_equal(raw[LABEL_COLS].values.astype(np.int32), Yt), (
        "loader row order does not match the test file's row order (labels)"
    )
    for c in probe_cols:
        j = fcols.index(c)
        assert np.array_equal(raw[c].values.astype(np.float32), Xt[:, j]), (
            f"loader row order does not match the test file's row order (feature {c})"
        )
    order_sha = hashlib.sha256("\n".join(raw["Hash"].astype(str)).encode()).hexdigest()
    assert order_sha == TEST_ORDER_SHA256, (
        f"test row order SHA-256 is {order_sha}, expected {TEST_ORDER_SHA256}. These "
        "predictions would not be row-comparable with the published ones."
    )

    log(f"data loaded in {time.time() - t0:.1f}s | fold1 {X1.shape} fold2 {X2.shape} "
        f"test {Xt.shape}")
    log("test positives: {" + ", ".join(f"{c}: {int(Yt[:, j].sum())}"
                                        for j, c in enumerate(LABEL_COLS)) + "}")
    log(f"test row-order SHA-256 (Hash column, file order): {order_sha}  VERIFIED")
    log(f"row-order check: label matrix and descriptors {probe_cols} re-read "
        f"independently -> bit-identical")
    return X1, Y1, X2, Y2, Xt, Yt, fcols, order_sha


def profiles(Y):
    """Each row's 5-bit label profile as a string, e.g. '10101'."""
    return np.array(["".join(r.astype(str)) for r in Y.astype(np.int32)])


# ──────────────────────────────────────────────────────────── metrics ─────────
def _ap_column(y_col, scores):
    """AP for one label. Same sklearn estimator that src.utils.metrics.compute_ap wraps."""
    return float(average_precision_score(y_col, scores))


def ap_per_label(Y, P):
    """
    Per-label AP, mAP-5 and mAP-4, on the 0-1 scale.

    compute_ap wraps sklearn's average_precision_score, which is the estimator
    the published numbers were computed with. (fast_ap in the same module is a
    faster reimplementation that breaks ties by sort order, so it is
    deliberately not used for a headline baseline number.) Its guards for
    non-finite probabilities and single-class columns never fire here, and both
    preconditions are asserted.
    """
    assert np.isfinite(P).all(), "non-finite probability in the prediction matrix"
    assert all(len(np.unique(Y[:, j])) == 2 for j in range(Y.shape[1])), \
        "a label column is single-class; AP is not defined as the manuscript computes it"
    aps, m5 = compute_ap(Y, P)
    m4 = float(np.mean([aps[j] for j in ANALYSIS_IDX]))
    return aps, float(m5), m4


# ───────────────────────────────────────────────────────── search space ───────
def sample_configs(n, seed):
    """n configurations drawn sequentially from one seeded generator.

    Sequential draws mean sample_configs(n, s) is a prefix of sample_configs(m, s)
    for n < m, so raising the budget never changes which configurations come first.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(dict(
            iterations=int(rng.integers(200, 2001)),
            depth=int(rng.integers(4, 11)),
            learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
            l2_leaf_reg=float(np.exp(rng.uniform(np.log(1.0), np.log(30.0)))),
            random_strength=float(rng.uniform(0.0, 10.0)),
            bagging_temperature=float(rng.uniform(0.0, 1.0)),
            border_count=int(rng.integers(128, 255)),
            auto_class_weights=(None if rng.random() < 0.5 else "Balanced"),
        ))
    return out


def _base_kwargs(seed, cfg):
    return dict(task_type=cfg.task_type, thread_count=cfg.n_threads, verbose=0,
                allow_writing_files=False, random_seed=seed)


def fit_binary(X, y, params, seed, cfg, eval_set=None, iter_override=None):
    kw = _base_kwargs(seed, cfg)
    kw.update(params)
    if iter_override is not None:
        kw["iterations"] = int(iter_override)
    if eval_set is not None:
        kw["eval_metric"] = "PRAUC"      # stop on the quantity we select on
        kw["od_type"] = "Iter"
        kw["od_wait"] = cfg.od_wait
    m = CatBoostClassifier(**kw)
    t0 = time.time()
    m.fit(X, y, eval_set=eval_set, use_best_model=eval_set is not None)
    return m, time.time() - t0


def fit_multiclass(X, y, params, seed, cfg, eval_set=None, iter_override=None):
    kw = _base_kwargs(seed, cfg)
    kw.update(params)
    kw["loss_function"] = "MultiClass"
    if iter_override is not None:
        kw["iterations"] = int(iter_override)
    if eval_set is not None:
        kw["od_type"] = "Iter"           # MultiClass log-loss; PRAUC is binary-only
        kw["od_wait"] = cfg.od_wait
    m = CatBoostClassifier(**kw)
    t0 = time.time()
    m.fit(X, y, eval_set=eval_set, use_best_model=eval_set is not None)
    return m, time.time() - t0


def lp_encode(Y):
    bits = profiles(Y)
    classes = sorted(set(bits))
    c2i = {c: i for i, c in enumerate(classes)}
    return np.array([c2i[b] for b in bits], dtype=np.int32), classes, c2i


def lp_marginals(model, X, classes, n_labels=5, chunk=20000):
    """P(y_j = 1 | x) summed over observed profiles with bit j set."""
    outs = []
    fitted = np.asarray(getattr(model, "classes_", np.arange(len(classes)))).astype(int).ravel()
    for s in range(0, len(X), chunk):
        mc = model.predict_proba(X[s:s + chunk])
        P = np.zeros((mc.shape[0], n_labels), dtype=np.float64)
        for k, cid in enumerate(fitted):
            bits = classes[int(cid)]
            for j in range(n_labels):
                if bits[j] == "1":
                    P[:, j] += mc[:, k]
        outs.append(P)
    return np.concatenate(outs, axis=0).astype(np.float32)


# ───────────────────────────────────────────────────────────── tuning ─────────
def _capped(configs, cap):
    """Apply the iteration cap to the configurations BEFORE they are scored, so
    the configuration that is scored is the configuration that is later used."""
    return [dict(c, iterations=min(c["iterations"], cap)) for c in configs]


def tune_br(Xtr, Ytr, Xva, Yva, arm, configs, cfg):
    """Per-label best configuration plus the macro-AP-best shared one, and the search log."""
    configs = _capped(configs, cfg.tune_iteration_cap)
    log(f"  [tune br/{arm}] {len(configs)} configs x 5 labels on {len(Xtr)} training rows, "
        f"validation = the full other fold ({len(Xva)} rows)")
    rows = []
    scores = np.zeros((len(configs), 5))
    best_iters = np.zeros((len(configs), 5), dtype=int)
    t_start = time.time()
    n_done = 0
    for ci, params in enumerate(configs):
        for j, lab in enumerate(LABEL_COLS):
            m, ft = fit_binary(Xtr, Ytr[:, j], dict(params), TUNE_SEED, cfg,
                               eval_set=(Xva, Yva[:, j]))
            ap = _ap_column(Yva[:, j], m.predict_proba(Xva)[:, 1])
            scores[ci, j] = ap
            best_iters[ci, j] = int(m.get_best_iteration())
            rows.append(dict(transform="br", arm=arm, config_id=ci, label=lab,
                             val_ap=ap, fit_s=ft, best_iteration=int(m.get_best_iteration()),
                             **{k: ("None" if v is None else v) for k, v in params.items()}))
        n_done = ci + 1
        log(f"  [tune br/{arm}] cfg {n_done}/{len(configs)} macro-valAP={scores[ci].mean():.4f} "
            f"({time.time() - t_start:.0f}s elapsed)")
        if n_done >= cfg.min_configs and (time.time() - t_start) > cfg.search_deadline_min * 60:
            log(f"  [tune br/{arm}] SEARCH DEADLINE ({cfg.search_deadline_min:.0f} min) reached "
                f"after {n_done} of {len(configs)} configurations -- stopping here "
                f"(budget cut, recorded in result.json)")
            break
    scores, best_iters, configs = scores[:n_done], best_iters[:n_done], configs[:n_done]

    per_label_best = {}
    n_at_cap = 0
    for j, lab in enumerate(LABEL_COLS):
        bi = int(np.argmax(scores[:, j]))
        at_cap = bool(best_iters[bi, j] + 1 >= configs[bi]["iterations"] - 1
                      and configs[bi]["iterations"] >= cfg.tune_iteration_cap)
        n_at_cap += int(at_cap)
        per_label_best[lab] = dict(config_id=bi, val_ap=float(scores[bi, j]),
                                   config=configs[bi],
                                   search_best_iteration=int(best_iters[bi, j]),
                                   still_improving_at_iteration_cap=at_cap)
    shared_bi = int(np.argmax(scores.mean(axis=1)))
    out = dict(
        per_label_best=per_label_best,
        per_label_macro_val_ap=float(np.mean([v["val_ap"] for v in per_label_best.values()])),
        shared_best=dict(config_id=shared_bi,
                         macro_val_ap=float(scores.mean(axis=1)[shared_bi]),
                         config=configs[shared_bi],
                         per_label_val_ap=dict(zip(LABEL_COLS, scores[shared_bi].tolist()))),
        tuning_wall_s=time.time() - t_start,
        n_configs_evaluated=len(configs), n_configs_budgeted=cfg.n_configs,
        n_fits=len(configs) * 5,
        search_train_rows=int(len(Xtr)), val_rows=int(len(Xva)),
        n_selected_configs_still_improving_at_cap=n_at_cap,
    )
    return out, rows


def tune_lp(Xtr, Ytr, Xva, Yva, arm, configs, cfg):
    """Best LP configuration by macro validation AP, and the search log."""
    configs = _capped(configs, cfg.tune_iteration_cap)
    y_mc, classes, c2i = lp_encode(Ytr)
    bva = profiles(Yva)
    keep = np.array([b in c2i for b in bva])
    yva_mc = np.array([c2i[b] for b in bva[keep]], dtype=np.int32)
    log(f"  [tune lp/{arm}] {len(Xtr)} training rows, {len(classes)} profiles observed; "
        f"early-stopping eval rows {int(keep.sum())}/{len(Xva)} (profiles unseen in training "
        f"dropped from the eval_set only, never from scoring); {len(configs)} configs")
    rows = []
    macro = np.zeros(len(configs))
    bis = np.zeros(len(configs), dtype=int)
    t_start = time.time()
    n_done = 0
    for ci, params in enumerate(configs):
        m, ft = fit_multiclass(Xtr, y_mc, dict(params), TUNE_SEED, cfg,
                               eval_set=(Xva[keep], yva_mc))
        aps, m5, _ = ap_per_label(Yva, lp_marginals(m, Xva, classes))
        macro[ci] = m5
        bis[ci] = int(m.get_best_iteration())
        rows.append(dict(transform="lp", arm=arm, config_id=ci, label="MACRO",
                         val_ap=m5, fit_s=ft, best_iteration=int(m.get_best_iteration()),
                         **{k: ("None" if v is None else v) for k, v in params.items()},
                         **{f"val_ap_{l}": a for l, a in zip(LABEL_COLS, aps)}))
        n_done = ci + 1
        log(f"  [tune lp/{arm}] cfg {n_done}/{len(configs)} macro-valAP={m5:.4f} "
            f"({time.time() - t_start:.0f}s elapsed)")
        if n_done >= cfg.min_configs and (time.time() - t_start) > cfg.search_deadline_min * 60:
            log(f"  [tune lp/{arm}] SEARCH DEADLINE ({cfg.search_deadline_min:.0f} min) reached "
                f"after {n_done} of {len(configs)} configurations -- stopping here "
                f"(budget cut, recorded in result.json)")
            break
    macro, bis, configs = macro[:n_done], bis[:n_done], configs[:n_done]

    bi = int(np.argmax(macro))
    out = dict(best=dict(config_id=bi, macro_val_ap=float(macro[bi]), config=configs[bi],
                         search_best_iteration=int(bis[bi]),
                         still_improving_at_iteration_cap=bool(
                             bis[bi] + 1 >= configs[bi]["iterations"] - 1
                             and configs[bi]["iterations"] >= cfg.tune_iteration_cap)),
               tuning_wall_s=time.time() - t_start,
               n_configs_evaluated=len(configs), n_configs_budgeted=cfg.n_configs,
               n_fits=len(configs),
               search_train_rows=int(len(Xtr)), val_rows=int(len(Xva)),
               n_profiles_in_training=len(classes))
    return out, rows


# Separate draw streams per transform, so the BR and LP searches are independent.
SEARCH_DRAW_SEED = {"br": 42, "lp": 1042}


def run_search(arms, cfg):
    """Each requested transform x both arms. Writes tuning.json and search_log.csv."""
    tuning = {"search_space": SEARCH_SPACE, "n_configs_budgeted": cfg.n_configs,
              "search_deadline_min_per_transform_arm": cfg.search_deadline_min,
              "min_configs": cfg.min_configs, "tune_seed": TUNE_SEED,
              "tune_iteration_cap": cfg.tune_iteration_cap, "od_wait": cfg.od_wait,
              "search_rows": "full training fold (no subsample)",
              "transforms_searched": list(cfg.transforms)}
    all_rows = []
    t0 = time.time()
    for transform in cfg.transforms:
        configs = sample_configs(cfg.n_configs, seed=SEARCH_DRAW_SEED[transform])
        tuning[f"{transform}_configs"] = [
            {k: ("None" if v is None else v) for k, v in c.items()} for c in configs]
        tuning[transform] = {}
        for arm, (Xtr, Ytr, Xva, Yva) in arms.items():
            if transform == "br":
                res, rows = tune_br(Xtr, Ytr, Xva, Yva, arm, configs, cfg)
                log(f"  [tune br/{arm}] done in {res['tuning_wall_s']:.0f}s; per-label macro "
                    f"valAP={res['per_label_macro_val_ap']:.4f}, shared-config macro "
                    f"valAP={res['shared_best']['macro_val_ap']:.4f}")
            else:
                res, rows = tune_lp(Xtr, Ytr, Xva, Yva, arm, configs, cfg)
                log(f"  [tune lp/{arm}] done in {res['tuning_wall_s']:.0f}s; best macro "
                    f"valAP={res['best']['macro_val_ap']:.4f}")
            tuning[transform][arm] = res
            all_rows += rows
    tuning["total_tuning_wall_s"] = time.time() - t0
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "search_log.csv", index=False)
    (OUT_DIR / "tuning.json").write_text(json.dumps(tuning, indent=2, default=str))
    log(f"TOTAL TUNING WALL-CLOCK: {tuning['total_tuning_wall_s']:.0f}s "
        f"({tuning['total_tuning_wall_s'] / 3600:.2f} h)")
    return tuning


def report_budget(tuning, transforms):
    """Print what the search actually spent, per cell. Never report the nominal budget."""
    log("configurations actually scored per cell "
        f"(budget {tuning['n_configs_budgeted']}, ceiling "
        f"{tuning['search_deadline_min_per_transform_arm']:.0f} min/cell):")
    for t in transforms:
        for arm in ARMS_TRAIN:
            cell = tuning[t][arm]
            log(f"    {t}/{arm:5s}: {cell['n_configs_evaluated']} of "
                f"{cell['n_configs_budgeted']} budgeted, {cell['n_fits']} fits, "
                f"{cell['tuning_wall_s']:.0f}s")


# ──────────────────────────────────────────────────────── final fits ──────────
def pred_path(transform, arm, variant, seed):
    return PRED_DIR / f"{MODEL}_{transform}_{arm}_{variant}_seed{seed}.npy"


def run_br_arm(Xtr, Ytr, Xte, params_by_label, seed, cfg, iters_by_label=None,
               eval_set_Y=None, Xva=None):
    """One binary-relevance arm: 5 binary fits -> (n_test, 5) float32 + timings."""
    P = np.zeros((len(Xte), 5), dtype=np.float32)
    fit_s = inf_s = 0.0
    best_iters = {}
    for j, lab in enumerate(LABEL_COLS):
        params = dict(params_by_label[lab]) if params_by_label[lab] else {}
        es = (Xva, eval_set_Y[:, j]) if (Xva is not None and eval_set_Y is not None) else None
        io = iters_by_label[lab] if iters_by_label else None
        m, ft = fit_binary(Xtr, Ytr[:, j], params, seed, cfg, eval_set=es, iter_override=io)
        fit_s += ft
        t0 = time.time()
        P[:, j] = m.predict_proba(Xte)[:, 1].astype(np.float32)
        inf_s += time.time() - t0
        best_iters[lab] = int(m.get_best_iteration()) if es is not None else int(m.tree_count_)
    return P, fit_s, inf_s, best_iters


def run_lp_arm(Xtr, Ytr, Xte, params, seed, cfg, iter_override=None, Xva=None, Yva=None):
    """One label-powerset arm: a single multiclass fit, then marginalisation."""
    y_mc, classes, c2i = lp_encode(Ytr)
    es = None
    if Xva is not None:
        bva = profiles(Yva)
        keep = np.array([b in c2i for b in bva])
        es = (Xva[keep], np.array([c2i[b] for b in bva[keep]], dtype=np.int32))
    m, ft = fit_multiclass(Xtr, y_mc, params or {}, seed, cfg, eval_set=es,
                           iter_override=iter_override)
    t0 = time.time()
    P = lp_marginals(m, Xte, classes)
    inf_s = time.time() - t0
    bi = int(m.get_best_iteration()) if es is not None else int(m.tree_count_)
    return P, ft, inf_s, bi, len(classes)


def _norm(params):
    """JSON round-trips None as the string 'None'; undo that before passing to CatBoost."""
    return {k: (None if v in ("None", None) else v) for k, v in params.items()}


def fulldata_configs(tuning):
    """For each label (BR) and for LP, the winner of the two arms, by validation AP."""
    br_cfg, br_src, lp_cfg, lp_src = {}, {}, None, None
    if "br" in tuning:
        for lab in LABEL_COLS:
            a = tuning["br"]["fold1"]["per_label_best"][lab]
            b = tuning["br"]["fold2"]["per_label_best"][lab]
            pick, src = (a, "fold1") if a["val_ap"] >= b["val_ap"] else (b, "fold2")
            br_cfg[lab] = pick["config"]
            br_src[lab] = src
    if "lp" in tuning:
        la, lb = tuning["lp"]["fold1"]["best"], tuning["lp"]["fold2"]["best"]
        lp_cfg, lp_src = ((la["config"], "fold1") if la["macro_val_ap"] >= lb["macro_val_ap"]
                          else (lb["config"], "fold2"))
    return br_cfg, br_src, lp_cfg, lp_src


def fit_all(arms, Xfull, Yfull, Xt, tuning, cfg):
    """Every (variant, transform, seed) cell: both fold arms, the ensemble, the full-data arm."""
    timings = []
    br_full_cfg = br_full_src = lp_full_cfg = lp_full_src = None
    if tuning is not None:
        br_full_cfg, br_full_src, lp_full_cfg, lp_full_src = fulldata_configs(tuning)

    for variant in cfg.variants:
        for transform in cfg.transforms:
            for seed in cfg.seeds:
                arm_preds, arm_best_iters = {}, {}
                for arm in ARMS_TRAIN:
                    Xtr, Ytr, Xva, Yva = arms[arm]
                    if transform == "br":
                        if variant == "tuned":
                            params = {l: _norm(tuning["br"][arm]["per_label_best"][l]["config"])
                                      for l in LABEL_COLS}
                            P, fs, is_, bi = run_br_arm(Xtr, Ytr, Xt, params, seed, cfg,
                                                        eval_set_Y=Yva, Xva=Xva)
                        else:
                            P, fs, is_, bi = run_br_arm(Xtr, Ytr, Xt,
                                                        {l: {} for l in LABEL_COLS}, seed, cfg)
                    else:
                        if variant == "tuned":
                            params = _norm(tuning["lp"][arm]["best"]["config"])
                            P, fs, is_, b, ncls = run_lp_arm(Xtr, Ytr, Xt, params, seed, cfg,
                                                             Xva=Xva, Yva=Yva)
                        else:
                            P, fs, is_, b, ncls = run_lp_arm(Xtr, Ytr, Xt, {}, seed, cfg)
                        bi = {"LP": b, "n_profiles": ncls}
                    P = P.astype(np.float32)
                    np.save(pred_path(transform, arm, variant, seed), P)
                    arm_preds[arm] = P
                    arm_best_iters[arm] = bi
                    timings.append(dict(transform=transform, arm=arm, variant=variant, seed=seed,
                                        train_rows=int(len(Xtr)), fit_s=fs, infer_s=is_,
                                        best_iteration=bi, thread_count=cfg.n_threads))
                    log(f"  {transform}/{arm}/{variant}/seed{seed}: fit {fs:.1f}s "
                        f"infer {is_:.1f}s")

                # fold-matched arm: elementwise mean of the two fold arms, nothing refitted
                Pe = ((arm_preds["fold1"].astype(np.float64)
                       + arm_preds["fold2"].astype(np.float64)) / 2.0).astype(np.float32)
                np.save(pred_path(transform, "ensemble", variant, seed), Pe)
                timings.append(dict(transform=transform, arm="ensemble", variant=variant,
                                    seed=seed, train_rows=int(len(Xfull)), fit_s=0.0,
                                    infer_s=0.0, best_iteration=None,
                                    thread_count=cfg.n_threads,
                                    note="derived: elementwise mean of the fold1 and fold2 arms"))

                # full-data arm
                extra = {}
                if transform == "br":
                    if variant == "tuned":
                        iters = {l: int(round(float(np.mean(
                            [arm_best_iters[a][l] + 1 for a in ARMS_TRAIN]))))
                            for l in LABEL_COLS}
                        params = {l: _norm(br_full_cfg[l]) for l in LABEL_COLS}
                        P, fs, is_, bi = run_br_arm(Xfull, Yfull, Xt, params, seed, cfg,
                                                    iters_by_label=iters)
                        extra = dict(iterations_used=iters, config_source=br_full_src)
                    else:
                        P, fs, is_, bi = run_br_arm(Xfull, Yfull, Xt,
                                                    {l: {} for l in LABEL_COLS}, seed, cfg)
                else:
                    if variant == "tuned":
                        it = int(round(float(np.mean(
                            [arm_best_iters[a]["LP"] + 1 for a in ARMS_TRAIN]))))
                        P, fs, is_, b, ncls = run_lp_arm(Xfull, Yfull, Xt, _norm(lp_full_cfg),
                                                         seed, cfg, iter_override=it)
                        extra = dict(iterations_used=it, config_source=lp_full_src)
                    else:
                        P, fs, is_, b, ncls = run_lp_arm(Xfull, Yfull, Xt, {}, seed, cfg)
                    bi = {"LP": b, "n_profiles": ncls}
                np.save(pred_path(transform, "fulldata", variant, seed), P.astype(np.float32))
                timings.append(dict(transform=transform, arm="fulldata", variant=variant,
                                    seed=seed, train_rows=int(len(Xfull)), fit_s=fs,
                                    infer_s=is_, best_iteration=bi,
                                    thread_count=cfg.n_threads, **extra))
                log(f"  {transform}/fulldata/{variant}/seed{seed}: fit {fs:.1f}s "
                    f"infer {is_:.1f}s")
    return timings, dict(br=br_full_src, lp=lp_full_src)


# ──────────────────────────────────────────────────────────── evaluate ────────
def evaluate(Yt, cfg):
    """
    Per-seed metrics, their mean and sd, and the metric of the seed-averaged matrix.

    The manuscript's convention is the mean of the per-seed metrics (the 'mean'
    and 'sd' rows); the seed-averaged-probability rows are reported alongside so
    the choice of convention is visible rather than implicit.
    """
    rows = []
    for variant in cfg.variants:
        for transform in cfg.transforms:
            for arm in ARMS_ALL:
                per_seed = []
                for seed in cfg.seeds:
                    P = np.load(pred_path(transform, arm, variant, seed))
                    assert P.shape == (N_TEST, 5) and P.dtype == np.float32
                    aps, m5, m4 = ap_per_label(Yt, P)
                    per_seed.append((aps, m5, m4))
                    rows.append(dict(model=MODEL, transform=transform, arm=arm, variant=variant,
                                     seed=seed, agg="per_seed",
                                     **{f"AP_{l}": 100 * a for l, a in zip(LABEL_COLS, aps)},
                                     mAP5=100 * m5, mAP4=100 * m4))
                A = np.array([p[0] for p in per_seed]) * 100
                M5 = np.array([p[1] for p in per_seed]) * 100
                M4 = np.array([p[2] for p in per_seed]) * 100
                # ddof=1 as in the published run; undefined, not zero, for one seed.
                sd = (lambda v: float(v.std(ddof=1)) if len(v) > 1 else float("nan"))
                rows.append(dict(model=MODEL, transform=transform, arm=arm, variant=variant,
                                 seed="mean", agg="mean_of_per_seed_metrics",
                                 **{f"AP_{l}": A[:, j].mean()
                                    for j, l in enumerate(LABEL_COLS)},
                                 mAP5=M5.mean(), mAP4=M4.mean()))
                rows.append(dict(model=MODEL, transform=transform, arm=arm, variant=variant,
                                 seed="sd", agg="sd_of_per_seed_metrics",
                                 **{f"AP_{l}": sd(A[:, j]) for j, l in enumerate(LABEL_COLS)},
                                 mAP5=sd(M5), mAP4=sd(M4)))
                Pm = np.mean([np.load(pred_path(transform, arm, variant, s)).astype(np.float64)
                              for s in cfg.seeds], axis=0)
                aps, m5, m4 = ap_per_label(Yt, Pm)
                rows.append(dict(model=MODEL, transform=transform, arm=arm, variant=variant,
                                 seed="seed_avg_probs", agg="metric_of_seed_averaged_probs",
                                 **{f"AP_{l}": 100 * a for l, a in zip(LABEL_COLS, aps)},
                                 mAP5=100 * m5, mAP4=100 * m4))
                log(f"  {variant:7s} {transform:2s} {arm:8s}: mAP5 = {M5.mean():.3f} "
                    f"+/- {sd(M5):.3f}  (mAP4 {M4.mean():.3f})")
    return pd.DataFrame(rows)


def verify(Yt, cfg):
    """
    Independent checks on every matrix this run wrote.

    1. shape (n_test, 5), float32, finite, within [0, 1];
    2. the ensemble arm equals the elementwise mean of its two fold arms;
    3. SHA-256 of every file, for the collation step and for the record;
    4. POSITIONAL CONTROL: mAP-5 on the stored row order against mAP-5 on a
       seeded random permutation of the same matrix. If the row order were
       wrong, both would sit near the label prevalence. A large gap is evidence
       the stored order is the right one, independently of the loader.
    """
    rng = np.random.default_rng(12345)
    perm = rng.permutation(N_TEST)
    rows, files = [], []
    for variant in cfg.variants:
        for transform in cfg.transforms:
            for arm in ARMS_ALL:
                for seed in cfg.seeds:
                    p = pred_path(transform, arm, variant, seed)
                    A = np.load(p)
                    rows.append(dict(
                        file=p.name, transform=transform, arm=arm, variant=variant, seed=seed,
                        shape_ok=A.shape == (N_TEST, 5), dtype_ok=str(A.dtype) == "float32",
                        range_ok=bool(np.isfinite(A).all() and A.min() >= 0.0 and A.max() <= 1.0),
                        mAP5_stored_order=100 * ap_per_label(Yt, A)[1],
                        mAP5_rows_permuted=100 * ap_per_label(Yt, A[perm])[1]))
                    files.append(dict(path=str(p.relative_to(REPO_ROOT)), shape=list(A.shape),
                                      dtype=str(A.dtype),
                                      sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                      transform=transform, arm=arm, variant=variant, seed=seed))
    df = pd.DataFrame(rows)

    ens_ok = []
    for variant in cfg.variants:
        for transform in cfg.transforms:
            for seed in cfg.seeds:
                e = np.load(pred_path(transform, "ensemble", variant, seed))
                a = np.load(pred_path(transform, "fold1", variant, seed)).astype(np.float64)
                b = np.load(pred_path(transform, "fold2", variant, seed)).astype(np.float64)
                ens_ok.append(bool(np.allclose(e, ((a + b) / 2).astype(np.float32), atol=1e-7)))

    summary = dict(
        n_files=len(df), all_shape_ok=bool(df["shape_ok"].all()),
        all_dtype_ok=bool(df["dtype_ok"].all()), all_range_ok=bool(df["range_ok"].all()),
        ensemble_equals_mean_of_arms=bool(all(ens_ok)), n_ensemble_checked=len(ens_ok),
        mean_label_prevalence_pct=100 * float(np.mean(Yt.mean(axis=0))),
        min_mAP5_stored_order=float(df["mAP5_stored_order"].min()),
        max_mAP5_rows_permuted=float(df["mAP5_rows_permuted"].max()),
        positional_control_passes=bool(df["mAP5_stored_order"].min()
                                       > df["mAP5_rows_permuted"].max() + 10),
    )
    df.to_csv(OUT_DIR / "verification.csv", index=False)
    for k, v in summary.items():
        log(f"  {k:34s}: {v}")
    if not all(summary[k] for k in ("all_shape_ok", "all_dtype_ok", "all_range_ok",
                                    "ensemble_equals_mean_of_arms",
                                    "positional_control_passes")):
        log("  *** VERIFICATION FAILED -- do not report these numbers. See verification.csv ***")
    return summary, files


# ──────────────────────────────────────────────────────────────── main ────────
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="all", choices=["all", "tune", "fit"],
                        help="'tune' writes tuning.json and stops; 'fit' requires it")
    parser.add_argument("--variants", nargs="+", default=["default", "tuned"],
                        choices=["default", "tuned"],
                        help="'default' alone reproduces the four published cells, no search")
    parser.add_argument("--transforms", nargs="+", default=["br", "lp"], choices=["br", "lp"])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="CPU", choices=["CPU", "GPU"],
                        help="CatBoost task_type. The published numbers are CPU; GPU CatBoost "
                             "uses different split algorithms and will not reproduce them")
    parser.add_argument("--n_threads", type=int, default=12,
                        help="CatBoost thread_count. Speed only: the default br/fold1/seed42 "
                             "cell reproduced bit for bit at 12 and at 4 threads")
    parser.add_argument("--n_configs", type=int, default=10,
                        help="Upper bound on configurations per (transform, arm). Default 10, "
                             "the bound the published run used, so a bare run reproduces it; "
                             "the wall-clock ceiling then cut it to 7/7/10/10. The supplementary "
                             "text's nominal budget is 30: pass --n_configs 30 for that")
    parser.add_argument("--search_deadline_min", type=float, default=25.0,
                        help="Wall-clock ceiling per (transform, arm) search, in minutes")
    parser.add_argument("--min_configs", type=int, default=3,
                        help="The deadline never stops a search below this many configurations")
    parser.add_argument("--tune_iteration_cap", type=int, default=600,
                        help="Cap on 'iterations' in the search and in the tuned final fits. "
                             "Does not touch the default variant, which sets no iterations")
    parser.add_argument("--od_wait", type=int, default=50,
                        help="CatBoost od_wait for early stopping on the validation fold")
    cfg = parser.parse_args()
    cfg.task_type = cfg.device
    if "tuned" in cfg.variants and cfg.n_configs < max(1, cfg.min_configs):
        parser.error(f"--n_configs {cfg.n_configs} is below --min_configs {cfg.min_configs}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.time()

    env = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
               scikit_learn=sklearn.__version__, catboost=catboost.__version__,
               task_type=cfg.task_type, thread_count=cfg.n_threads)
    log("=" * 92)
    log("Conventional tree-ensemble baseline: CatBoost, fold-matched protocol")
    log("=" * 92)
    for k, v in env.items():
        log(f"  {k:18s}: {v}")
    if cfg.device != "CPU":
        log("  WARNING: the published CatBoost numbers were produced on CPU. GPU CatBoost "
            "will not reproduce them.")
    if "tuned" in cfg.variants and cfg.n_configs != 10:
        log(f"  NOTE: --n_configs is {cfg.n_configs}; the published run was bounded at 10 and "
            "scored 7/7/10/10. A different bound can select a different configuration, so the "
            "tuned arm need not match the published tuned numbers. The default arm is "
            "unaffected.")

    X1, Y1, X2, Y2, Xt, Yt, _, order_sha = load_data()
    Xfull, Yfull = np.vstack([X1, X2]), np.vstack([Y1, Y2])
    log(f"full-data arm training matrix: {Xfull.shape}")
    arms = {"fold1": (X1, Y1, X2, Y2), "fold2": (X2, Y2, X1, Y1)}

    # ── stage 1: hyperparameter search (only the tuned variant needs it) ──────
    tuning = None
    tune_file = OUT_DIR / "tuning.json"
    if "tuned" in cfg.variants:
        if cfg.stage in ("all", "tune"):
            tuning = run_search(arms, cfg)
        else:
            if not tune_file.exists():
                raise FileNotFoundError(
                    f"No search results at {tune_file}. Run "
                    "`python scripts/tree_baselines_catboost.py --stage tune` first, or pass "
                    "`--variants default` to skip the search entirely.")
            tuning = json.loads(tune_file.read_text())
            missing = [t for t in cfg.transforms if t not in tuning]
            if missing:
                raise KeyError(
                    f"{tune_file} holds no search for {missing}. Re-run `--stage tune "
                    f"--transforms {' '.join(cfg.transforms)}`.")
            log(f"loaded the completed search from {tune_file.name}")
        report_budget(tuning, cfg.transforms)
    if cfg.stage == "tune":
        log("stage=tune: stopping after the search")
        return

    # ── stage 2: final fits ───────────────────────────────────────────────────
    log("-" * 92)
    timings, full_src = fit_all(arms, Xfull, Yfull, Xt, tuning, cfg)
    tdf = pd.DataFrame(timings)
    tdf.to_csv(OUT_DIR / "timings.csv", index=False)

    # ── stage 3: evaluation ───────────────────────────────────────────────────
    log("-" * 92)
    df = evaluate(Yt, cfg)
    df.to_csv(OUT_DIR / "result.csv", index=False)

    # ── stage 4: verification ─────────────────────────────────────────────────
    log("-" * 92)
    ver, files = verify(Yt, cfg)

    # ── stage 5: the JSON record ──────────────────────────────────────────────
    res = {
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/tree_baselines_catboost.py",
        "model": MODEL,
        "manuscript_element": 'Supplementary "Conventional tree-ensemble baselines", '
                              "the CatBoost rows",
        "protocol": (
            "fold1: fit on fold 1, validate on fold 2, predict the test set. fold2: the "
            "mirror. ensemble: elementwise mean of the two fold arms, which is the "
            "fold-matched arm. fulldata: refit on fold1 + fold2 with the configurations "
            "already selected on the validation folds. The test fold is used for "
            "predict_proba only: no threshold, hyperparameter, early-stopping or "
            "model-selection decision sees it. LP gives zero probability to label profiles "
            "absent from the training fold, as the manuscript's own LP arm does. The "
            "manuscript's seed convention is the mean and sd of the per-seed metrics; the "
            "metric of the seed-averaged matrix is reported alongside it."),
        "scale": "0-100 (AP x 100)",
        "env": env, "args": sys.argv[1:],
        "seeds": cfg.seeds, "variants": cfg.variants, "transforms": cfg.transforms,
        "labels": LABEL_COLS, "mAP4_labels": ANALYSIS_LABELS,
        "n_test_rows": N_TEST, "n_features": N_FEATURES,
        "n_train_rows": {"fold1": N_FOLD1, "fold2": N_FOLD2,
                         "fulldata": int(len(Xfull))},
        "test_row_order_sha256": order_sha,
        "total_wall_s": time.time() - t_wall0,
        "total_final_fit_s": float(tdf["fit_s"].sum()),
        "total_final_infer_s": float(tdf["infer_s"].sum()),
        "verification": ver,
        "predictions": files,
    }
    if tuning is not None:
        res["tuning"] = {
            "n_configs_budgeted": tuning["n_configs_budgeted"],
            "n_configs_evaluated": {f"{t}_{a}": tuning[t][a]["n_configs_evaluated"]
                                    for t in cfg.transforms for a in ARMS_TRAIN},
            "search_deadline_min_per_transform_arm":
                tuning["search_deadline_min_per_transform_arm"],
            "search_space": tuning["search_space"],
            "search_rows": tuning["search_rows"],
            "tune_seed": tuning["tune_seed"],
            "tune_iteration_cap": tuning["tune_iteration_cap"],
            "od_wait": tuning["od_wait"],
            "total_tuning_wall_s": tuning.get("total_tuning_wall_s"),
        }
        if "br" in cfg.transforms:
            res["tuning"].update({
                "br_per_label_best": {a: tuning["br"][a]["per_label_best"] for a in ARMS_TRAIN},
                "br_shared_best": {a: tuning["br"][a]["shared_best"] for a in ARMS_TRAIN},
                "br_n_selected_still_improving_at_cap": {
                    a: tuning["br"][a]["n_selected_configs_still_improving_at_cap"]
                    for a in ARMS_TRAIN},
                "fulldata_config_source_br": full_src["br"],
            })
        if "lp" in cfg.transforms:
            res["tuning"].update({
                "lp_best": {a: tuning["lp"][a]["best"] for a in ARMS_TRAIN},
                "fulldata_config_source_lp": full_src["lp"],
            })
    for _, r in df[df["seed"] == "mean"].iterrows():
        k = f"{r['variant']}_{r['transform']}_{r['arm']}"
        res[f"mAP5_{k}_mean"] = float(r["mAP5"])
        res[f"mAP4_{k}_mean"] = float(r["mAP4"])
        for l in LABEL_COLS:
            res[f"AP_{l}_{k}_mean"] = float(r[f"AP_{l}"])
    for _, r in df[df["seed"] == "sd"].iterrows():
        v = float(r["mAP5"])              # undefined, hence null, for a single seed
        res[f"mAP5_{r['variant']}_{r['transform']}_{r['arm']}_sd"] = None if v != v else v
    for _, r in df[df["seed"] == "seed_avg_probs"].iterrows():
        res[f"mAP5_{r['variant']}_{r['transform']}_{r['arm']}_seedavgprobs"] = float(r["mAP5"])
    for (t, v, a), r in tdf.groupby(["transform", "variant", "arm"])[
            ["fit_s", "infer_s"]].mean().iterrows():
        res[f"mean_fit_s_{v}_{t}_{a}"] = float(r["fit_s"])
        res[f"mean_infer_s_{v}_{t}_{a}"] = float(r["infer_s"])
    (OUT_DIR / "result.json").write_text(json.dumps(res, indent=2, default=str))

    log("-" * 92)
    if tuning is not None:
        report_budget(tuning, cfg.transforms)
    log(f"TOTAL WALL-CLOCK {time.time() - t_wall0:.0f}s "
        f"({(time.time() - t_wall0) / 3600:.2f} h)")
    print(f"\nSaved -> {OUT_DIR}\n        {PRED_DIR}")


if __name__ == "__main__":
    with RunLogger(
        script_name="tree_baselines_catboost.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
