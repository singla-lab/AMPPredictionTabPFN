"""
XGBoost baseline on the 330 descriptors, under binary relevance and label powerset.

Backs the supplementary section "Conventional tree-ensemble baselines": the XGBoost
rows of the tree-baseline table and XGBoost's contribution to its "Best tuned tree"
row. The table itself is assembled by scripts/tree_baselines_collate.py from the
per-seed CSV written here; nothing in this script is compared against TabPFN.

The question the baseline answers is how much of the reported accuracy comes from the
330-descriptor representation rather than from TabPFN. So it is given the identical
feature matrix, the identical predefined split and the identical seeds
{42, 1665, 8914} used by every other result in the paper, and it writes per-peptide
test probability matrices in test-fold row order so the comparison is row-for-row.

Protocol. The test fold is NEVER used for tuning, for thresholding or for early
stopping.

    armA      train on fold 1, validate on fold 2, select hyperparameters, predict test
    armB      train on fold 2, validate on fold 1, select hyperparameters, predict test
    ensemble  elementwise mean of the armA and armB test matrices
              -> the FOLD-MATCHED column of the table
    fullA     refit on fold1+fold2 with the armA configuration, for the number of
              boosting rounds early stopping chose for that arm and that seed
    fullB     the same with the armB configuration
    full      elementwise mean of fullA and fullB
              -> the FULL-DATA column of the table

Two modes per transform:

    default   the library's own defaults, changed only by n_jobs and random_state; no
              validation fold and no early stopping. XGBoost's defaults do not consume
              the seed, so this arm is bit-identical across seeds and its standard
              deviation is exactly zero. That is a property of the library, not a
              degenerate protocol. --device is deliberately NOT passed here: the point
              of this arm is the untouched defaults.
    tuned     the random search described below.

Transforms:

    BR  binary relevance: one binary XGBClassifier per label, five models.
    LP  label powerset: one multiclass XGBClassifier over the label profiles OBSERVED
        IN TRAINING. Per-label marginals are recovered by summing the profile posterior
        over the profiles carrying that bit, the same marginalisation as
        src/models/label_powerset.py::LabelPowerset.predict_proba. A profile absent
        from the training fold receives probability zero, which is the caveat the
        manuscript already states for its own LP arm. The caveat is quantified rather
        than asserted: for each training scope the script reports how many test rows
        carry a profile that scope never saw.

Search budget, and a discrepancy with the submitted manuscript. --n_configs candidate
configurations are drawn once, at --tune_seed, and the SAME candidates are presented to
armA and armB so the two arms are paired. Each (transform, arm) cell is additionally
bounded by a wall-clock deadline, --search_deadline_min, checked before each candidate;
when the deadline passes, the cell stops and the candidates it did reach are an
unbiased random prefix of the draw. The run behind the manuscript hit that deadline.
Its recorded per-cell counts were BR/armA 30, BR/armB 13, LP/armA 14 and LP/armB 14
against a nominal budget of 30, and BR/armA reached 30 only because its search was
resumed in a second pass. The supplementary text describes the budget as thirty
configurations per cell, which is the nominal figure and not what three of the four
XGBoost cells actually spent. This script therefore records n_configs_evaluated per
cell in result.json and prints a BUDGET SHORTFALL line for every cell that stops
short, so the discrepancy cannot recur unnoticed. Pass --search_deadline_min 0 to
remove the deadline and always spend the full budget.

CPU only, and it has to be. This script asserts that the installed XGBoost reports
USE_CUDA=False, because the CUDA-enabled xgboost 3.2.0 wheel aborts on ANY multiclass
objective when no CUDA device is visible,

    cuda_dr_utils.cc:32: cudaErrorNoDevice

so the label-powerset arm cannot be run at all with that wheel on a CPU-only box.
Binary objectives are unaffected. Install `xgboost-cpu==3.2.0` rather than
`xgboost==3.2.0`; --allow_cuda_build relaxes the assertion for a machine that really
does have a visible GPU.

Reproducibility of the thread count. --n_jobs defaults to 12, the value used for the
manuscript run. XGBoost's hist tree method reduces histograms in a thread-dependent
order, so changing it perturbs the floating-point result and the recorded numbers will
not reproduce exactly. It is exposed as a knob, not pinned, but it is not a free knob.

Reads data/final/ only. Writes results/tree_baselines/xgboost/ (metrics, search trace,
selected configurations, timings) and results/tree_baselines/preds/ (the probability
matrices and their fingerprints), directories no other script writes to.

Cost. In the manuscript run, on 12 CPU threads: 3.0 h of hyperparameter search and
2.1 h of final fits, 5.1 h wall-clock in total. Inference over the 16,489-row test
fold is negligible, under a second per arm.

Usage:
    python scripts/tree_baselines_xgboost.py
    python scripts/tree_baselines_xgboost.py --n_configs 30 --search_deadline_min 0
    python scripts/tree_baselines_xgboost.py --smoke 2          # wiring check only
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import sys
import time

# A CPU-only default, exported before XGBoost is imported so that it is in force when
# the library probes for devices. setdefault, not assignment: a caller who has set
# CUDA_VISIBLE_DEVICES on purpose keeps it.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, load_dataset, read_table  # noqa: E402
from src.utils import RunLogger, set_global_seeds  # noqa: E402
# compute_ap wraps sklearn.metrics.average_precision_score, which is what the search
# protocol specifies. src.utils.metrics.fast_ap is deliberately NOT used here: it
# breaks ties by sort order rather than grouping them, and tree ensembles produce
# exact probability ties, so the two can disagree on this model's output.
from src.utils.metrics import compute_ap  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "final"
OUT_DIR = REPO_ROOT / "results" / "tree_baselines" / "xgboost"
PRED_DIR = REPO_ROOT / "results" / "tree_baselines" / "preds"

MODEL = "xgboost"
DEFAULT_SEEDS = [42, 1665, 8914]
ARMS = ("armA", "armB")
TRANSFORMS = ("BR", "LP")
MODES = ("tuned", "default")

# Shape of the shipped split, asserted so a silently truncated matrix cannot pass.
EXPECTED_ROWS = {"fold1": 32948, "fold2": 32922, "test": 16489}
EXPECTED_N_FEATURES = 330
# SHA-256 over the concatenated Hash column of final_test, in file order. The run
# behind the manuscript recorded this digest; a checkout whose test fold hashes the
# same is row-identical to the one those numbers were produced on.
EXPECTED_TEST_ROW_ORDER_SHA256 = (
    "bc83bca0ccd53b10423a7b2d6f57504c586134633927c8dbeacc66b438f0f460"
)

SEARCH_SPACE_DOC = {
    "n_estimators": "cap --n_estimators_cap (2000), the actual number chosen by early "
                    "stopping on the validation fold "
                    "(early_stopping_rounds=--early_stopping_rounds, 50)",
    "max_depth": "integer uniform 3-10",
    "learning_rate": "log-uniform 0.01-0.3",
    "subsample": "uniform 0.6-1.0",
    "colsample_bytree": "uniform 0.4-1.0",
    "min_child_weight": "integer uniform 1-20",
    "reg_lambda": "log-uniform 1e-3-10",
    "reg_alpha": "log-uniform 1e-3-10",
    "BR_scale_pos_weight": "uniform choice of {none=1.0, sqrt=sqrt(n_neg/n_pos), "
                           "full=n_neg/n_pos}, computed per label on the training fold",
    "LP_class_weight": "uniform choice of {None, sqrt (weights 1/sqrt(count)), "
                       "balanced (sklearn compute_sample_weight)}",
    "sampler": "np.random.RandomState(--tune_seed), --n_configs draws, the SAME "
               "candidates presented to armA and armB so the two arms are paired",
    "selection_metric": "macro average precision over the 5 labels on the validation "
                        "fold (sklearn.metrics.average_precision_score)",
    "early_stopping_metric": "aucpr for BR (binary), mlogloss for LP (multiclass; "
                             "XGBoost has no multiclass AP metric)",
}


# -- utilities ----------------------------------------------------------------------
def log(msg: str) -> None:
    """Timestamped progress line. The run takes hours; the clock is worth the width."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def aps(Y_true: np.ndarray, P: np.ndarray):
    """Per-label AP and macro AP over the 5 labels (mAP-5)."""
    assert np.isfinite(P).all(), "non-finite probability in a scored matrix"
    return compute_ap(Y_true, P)


def macro_ap(Y_true: np.ndarray, P: np.ndarray) -> float:
    return aps(Y_true, P)[1]


def encode_lp(Y: np.ndarray):
    """Label profiles as bitstrings, their sorted vocabulary, and the string->id map."""
    bits = np.array(["".join(r.astype(str)) for r in Y])
    classes = sorted(set(bits))
    return bits, classes, {c: i for i, c in enumerate(classes)}


# -- data ---------------------------------------------------------------------------
def load_all(data_dir: pathlib.Path):
    """
    Load the three splits and verify that the test matrix is in file order.

    The probability matrices this script writes are indexed by position, so row order
    is load-bearing for every downstream comparison. It is checked two ways: the label
    matrix returned by the loader is compared against a fresh read of the raw table,
    and the Hash column is fingerprinted and compared with the digest recorded by the
    manuscript run.
    """
    t0 = time.time()
    X1, Y1, fcols = load_dataset(str(data_dir / "final_fold1.csv"), label_cols=LABEL_COLS)
    X2, Y2, f2 = load_dataset(str(data_dir / "final_fold2.csv"), label_cols=LABEL_COLS,
                              feature_cols=fcols)
    Xt, Yt, f3 = load_dataset(str(data_dir / "final_test.csv"), label_cols=LABEL_COLS,
                              feature_cols=fcols)
    assert fcols == f2 == f3, "feature column order differs between folds"
    assert len(fcols) == EXPECTED_N_FEATURES, \
        f"expected {EXPECTED_N_FEATURES} descriptors, got {len(fcols)}"
    assert X1.shape[0] == EXPECTED_ROWS["fold1"], X1.shape
    assert X2.shape[0] == EXPECTED_ROWS["fold2"], X2.shape
    assert Xt.shape[0] == EXPECTED_ROWS["test"], Xt.shape

    raw = read_table(data_dir / "final_test.csv", columns=["Hash"] + list(LABEL_COLS))
    assert len(raw) == len(Xt)
    assert np.array_equal(raw[list(LABEL_COLS)].values.astype(np.int32), Yt), \
        "label matrix does not match the raw table's row order"
    row_sha = hashlib.sha256("".join(raw["Hash"].astype(str)).encode()).hexdigest()
    matches = row_sha == EXPECTED_TEST_ROW_ORDER_SHA256

    log(f"data loaded in {time.time() - t0:.1f}s | fold1 {X1.shape} fold2 {X2.shape} "
        f"test {Xt.shape} | {len(fcols)} descriptors")
    log(f"test positives per label {dict(zip(LABEL_COLS, Yt.sum(0).tolist()))} "
        f"of {len(Yt)}")
    log(f"ROW ORDER VERIFIED: predictions are emitted in final_test file order; "
        f"sha256 of the concatenated Hash column = {row_sha}")
    if not matches:
        log("  !! WARNING: that digest is NOT the one recorded for the manuscript run "
            f"({EXPECTED_TEST_ROW_ORDER_SHA256}). The test fold in this checkout is "
            "not the one those numbers were produced on; results will not be "
            "comparable row-for-row.")
    return X1, Y1, X2, Y2, Xt, Yt, fcols, row_sha, matches


def profile_coverage(train_scopes: dict, Y_test: np.ndarray) -> dict:
    """
    Quantify the label-powerset unseen-profile caveat.

    LP can only place mass on profiles it saw in training, so any test row whose true
    profile is absent from the training scope gets zero probability on that profile.
    This reports how often that happens, per scope.
    """
    test_bits = np.array(["".join(r.astype(str)) for r in Y_test])
    out = {}
    for name, Y in train_scopes.items():
        seen = set("".join(r.astype(str)) for r in Y)
        missing = sorted(set(test_bits.tolist()) - seen)
        n = int(np.isin(test_bits, missing).sum()) if missing else 0
        out[name] = {
            "n_profiles_seen_in_training": len(seen),
            "test_profiles_never_seen": missing,
            "n_test_rows_affected": n,
            "pct_test_rows_affected": 100.0 * n / len(test_bits),
        }
        log(f"  LP coverage, {name}: {len(seen)} profiles seen in training; test "
            f"profiles never seen: {missing if missing else 'none'}; test rows "
            f"affected: {n}/{len(test_bits)} ({100.0 * n / len(test_bits):.3f}%)")
    return out


# -- search space -------------------------------------------------------------------
def sample_configs(n: int, transform: str, seed: int) -> list:
    """
    Draw the candidate configurations. The same set is reused for armA and armB.

    The order of the draws is part of the protocol: it fixes which candidates a
    deadline-truncated cell reaches, and it is what makes the two arms paired.
    Reordering or inserting a draw changes the candidate set.
    """
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n):
        cfg = {
            "max_depth": int(rng.randint(3, 11)),                       # 3..10
            "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.4, 1.0)),
            "min_child_weight": int(rng.randint(1, 21)),                # 1..20
            "reg_lambda": float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0)))),
            "reg_alpha": float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0)))),
        }
        if transform == "BR":
            # explicit class-imbalance handling, tuned rather than assumed
            cfg["spw_mode"] = ["none", "sqrt", "full"][int(rng.randint(0, 3))]
        else:
            cfg["class_weight"] = [None, "sqrt", "balanced"][int(rng.randint(0, 3))]
        out.append(cfg)
    return out


def spw_for(y: np.ndarray, mode: str) -> float:
    if mode == "none":
        return 1.0
    pos = max(int(y.sum()), 1)
    neg = len(y) - pos
    r = neg / pos
    return float(np.sqrt(r)) if mode == "sqrt" else float(r)


def lp_sample_weight(y: np.ndarray, mode):
    if mode is None:
        return None
    if mode == "balanced":
        return compute_sample_weight("balanced", y)
    counts = np.bincount(y)
    w = 1.0 / np.sqrt(counts[y])
    return w * (len(y) / w.sum())


# -- binary relevance ---------------------------------------------------------------
def fit_br(X_tr, Y_tr, cfg, seed, args, X_val=None, Y_val=None, n_rounds=None,
           default=False):
    """Fit one binary model per label. Returns (models, rounds per label, fit seconds)."""
    models, best_iters = [], []
    t0 = time.time()
    for j in range(Y_tr.shape[1]):
        y = Y_tr[:, j]
        if default:
            m = XGBClassifier(n_jobs=args.n_jobs, random_state=seed)
            m.fit(X_tr, y, verbose=False)
            best_iters.append(int(m.get_booster().num_boosted_rounds()))
        else:
            kw = {k: v for k, v in cfg.items() if k != "spw_mode"}
            if X_val is not None:
                m = XGBClassifier(n_estimators=args.n_estimators_cap,
                                  tree_method="hist", device=args.device,
                                  n_jobs=args.n_jobs, eval_metric="aucpr",
                                  early_stopping_rounds=args.early_stopping_rounds,
                                  random_state=seed,
                                  scale_pos_weight=spw_for(y, cfg["spw_mode"]), **kw)
                m.fit(X_tr, y, eval_set=[(X_val, Y_val[:, j])], verbose=False)
                best_iters.append(int(m.best_iteration) + 1)
            else:
                m = XGBClassifier(n_estimators=int(n_rounds[j]), tree_method="hist",
                                  device=args.device, n_jobs=args.n_jobs,
                                  random_state=seed,
                                  scale_pos_weight=spw_for(y, cfg["spw_mode"]), **kw)
                m.fit(X_tr, y, verbose=False)
                best_iters.append(int(n_rounds[j]))
        models.append(m)
    return models, best_iters, time.time() - t0


def predict_br(models, X):
    t0 = time.time()
    P = np.zeros((X.shape[0], len(models)), dtype=np.float32)
    for j, m in enumerate(models):
        P[:, j] = m.predict_proba(X)[:, 1].astype(np.float32)
    return P, time.time() - t0


# -- label powerset -----------------------------------------------------------------
def fit_lp(X_tr, Y_tr, cfg, seed, args, X_val=None, Y_val=None, n_rounds=None,
           default=False):
    """Fit one multiclass model over the observed profiles. Returns ((model, classes), rounds, s)."""
    bits, classes, c2i = encode_lp(Y_tr)
    y = np.array([c2i[b] for b in bits], dtype=np.int32)
    t0 = time.time()
    if default:
        m = XGBClassifier(n_jobs=args.n_jobs, random_state=seed)
        m.fit(X_tr, y, verbose=False)
        best_iter = int(m.get_booster().num_boosted_rounds())
    else:
        kw = {k: v for k, v in cfg.items() if k != "class_weight"}
        sw = lp_sample_weight(y, cfg["class_weight"])
        if X_val is not None:
            # Validation rows whose profile is unseen in training have no class to be
            # scored against, so they are dropped from the early-stopping set only.
            vb = np.array(["".join(r.astype(str)) for r in Y_val])
            keep = np.array([b in c2i for b in vb])
            yv = np.array([c2i[b] for b in vb[keep]], dtype=np.int32)
            m = XGBClassifier(n_estimators=args.n_estimators_cap, tree_method="hist",
                              device=args.device, n_jobs=args.n_jobs,
                              eval_metric="mlogloss",
                              early_stopping_rounds=args.early_stopping_rounds,
                              random_state=seed, **kw)
            m.fit(X_tr, y, sample_weight=sw, eval_set=[(X_val[keep], yv)], verbose=False)
            best_iter = int(m.best_iteration) + 1
        else:
            m = XGBClassifier(n_estimators=int(n_rounds), tree_method="hist",
                              device=args.device, n_jobs=args.n_jobs,
                              random_state=seed, **kw)
            m.fit(X_tr, y, sample_weight=sw, verbose=False)
            best_iter = int(n_rounds)
    return (m, classes), best_iter, time.time() - t0


def predict_lp(fitted, X, n_labels=5):
    """
    Marginalise the profile posterior: P(y_j=1|x) = sum over profiles with bit j set.

    Same marginalisation as src/models/label_powerset.py::LabelPowerset.predict_proba.
    """
    m, classes = fitted
    t0 = time.time()
    mc = m.predict_proba(X)
    fitted_ids = getattr(m, "classes_", np.arange(mc.shape[1]))
    P = np.zeros((X.shape[0], n_labels), dtype=np.float32)
    for k, cid in enumerate(fitted_ids):
        bits = classes[int(cid)]
        for j in range(n_labels):
            if bits[j] == "1":
                P[:, j] += mc[:, k]
    return P, time.time() - t0


# -- search -------------------------------------------------------------------------
def run_search(transform, X_tr, Y_tr, X_val, Y_val, configs, deadline_s, args, tag):
    """
    Score every candidate on the validation fold and keep the best.

    The deadline is checked before each candidate, so a truncated cell has evaluated an
    unbiased prefix of the draw. How many it reached is returned, recorded and printed.
    """
    results, t_start = [], time.time()
    cut_at = None
    for i, cfg in enumerate(configs):
        if deadline_s > 0 and time.time() - t_start > deadline_s:
            cut_at = i
            log(f"  !! BUDGET CUT {tag}: stopped after {i}/{len(configs)} configs "
                f"({(time.time() - t_start) / 60:.1f} min > {deadline_s / 60:.0f} min "
                f"cell deadline)")
            break
        if transform == "BR":
            models, bi, ft = fit_br(X_tr, Y_tr, cfg, args.tune_seed, args, X_val, Y_val)
            P, pt = predict_br(models, X_val)
        else:
            fitted, bi, ft = fit_lp(X_tr, Y_tr, cfg, args.tune_seed, args, X_val, Y_val)
            P, pt = predict_lp(fitted, X_val)
        score = macro_ap(Y_val, P)
        results.append({"config_index": i, "config": cfg, "best_iteration": bi,
                        "val_macro_ap": score, "fit_s": ft, "predict_s": pt})
        log(f"  {tag} cfg {i + 1}/{len(configs)} val_mAP5={score:.4f} "
            f"depth={cfg['max_depth']} lr={cfg['learning_rate']:.4f} "
            f"rounds={bi} fit={ft:.1f}s")
    if not results:
        raise RuntimeError(
            f"{tag}: the deadline expired before a single configuration finished. "
            f"Raise --search_deadline_min or set it to 0."
        )
    best = max(results, key=lambda r: r["val_macro_ap"])
    log(f"  >> {tag} BEST cfg #{best['config_index']} "
        f"val_mAP5={best['val_macro_ap']:.4f} "
        f"({len(results)}/{len(configs)} configs evaluated)")
    if len(results) < len(configs):
        log(f"  >> BUDGET SHORTFALL {tag}: {len(results)} of {len(configs)} "
            f"configurations evaluated. The selected configuration is the best of "
            f"{len(results)}, not of {len(configs)}.")
    return best, results, len(results), cut_at, time.time() - t_start


# -- main ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                   help="Model seeds for the final fits.")
    p.add_argument("--tune_seed", type=int, default=42,
                   help="Seed for the candidate draw and for every search fit. Tuning "
                        "is done once and reused by all model seeds.")
    p.add_argument("--n_configs", type=int, default=30,
                   help="Candidate configurations drawn per transform. A cell may "
                        "evaluate fewer if --search_deadline_min cuts it short; the "
                        "number actually evaluated is recorded and printed.")
    p.add_argument("--search_deadline_min", type=float, default=40.0,
                   help="Wall-clock deadline per (transform, arm) search cell. "
                        "0 disables it and always spends the full budget.")
    p.add_argument("--n_estimators_cap", type=int, default=2000,
                   help="Upper bound on boosting rounds; early stopping picks the "
                        "actual number on the validation fold.")
    p.add_argument("--early_stopping_rounds", type=int, default=50)
    p.add_argument("--n_jobs", type=int, default=12,
                   help="CPU threads. Changing this changes the hist histogram "
                        "reduction order, so the recorded numbers will not reproduce "
                        "bit-for-bit.")
    p.add_argument("--device", type=str, default="cpu",
                   help="Device string passed to the tuned XGBClassifier fits. The "
                        "manuscript numbers are cpu; see the module docstring.")
    p.add_argument("--allow_cuda_build", action="store_true",
                   help="Skip the assertion that the installed XGBoost reports "
                        "USE_CUDA=False.")
    p.add_argument("--data_dir", type=str, default=str(DATA_DIR))
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--pred_dir", type=str, default=str(PRED_DIR))
    p.add_argument("--smoke", type=int, default=0,
                   help="Wiring check: N configs, one seed, row-subsampled folds and a "
                        "tiny round cap. Results are NOT valid and are written to a "
                        "separate directory.")
    return p


def main():
    args = build_parser().parse_args()

    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (
        OUT_DIR.with_name(OUT_DIR.name + "_smoke") if args.smoke else OUT_DIR)
    pred_dir = pathlib.Path(args.pred_dir)
    data_dir = pathlib.Path(args.data_dir)
    seeds = list(args.seeds)
    if args.smoke:
        args.n_configs = args.smoke
        seeds = seeds[:1]
        args.n_estimators_cap = 60
        args.early_stopping_rounds = 10
        pred_dir = pred_dir.with_name(pred_dir.name + "_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    t_wall0 = time.time()
    build_use_cuda = bool(xgb.build_info().get("USE_CUDA"))
    if not args.allow_cuda_build:
        assert build_use_cuda is False, (
            "This XGBoost build reports USE_CUDA=True. The CUDA-enabled 3.2.0 wheel "
            "aborts on multiclass objectives when no CUDA device is visible, which "
            "kills the label-powerset arm. Install xgboost-cpu==3.2.0, or pass "
            "--allow_cuda_build if this machine really does have a visible GPU."
        )

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "xgboost_USE_CUDA": build_use_cuda,
        "device": args.device,
        "n_jobs": args.n_jobs,
        "CUDA_VISIBLE_DEVICES": repr(os.environ.get("CUDA_VISIBLE_DEVICES")),
    }
    for k, v in env.items():
        log(f"{k}: {v}")
    log(f"seeds {seeds} | tune_seed {args.tune_seed} | n_configs {args.n_configs} | "
        f"deadline {args.search_deadline_min} min/cell")
    if args.smoke:
        log("SMOKE TEST: row-subsampled folds and a tiny round cap. "
            "THE RESULTS ARE NOT VALID.")

    set_global_seeds(args.tune_seed)
    X1, Y1, X2, Y2, Xt, Yt, fcols, row_sha, row_sha_matches = load_all(data_dir)
    if args.smoke:
        X1, Y1 = X1[:4000], Y1[:4000]
        X2, Y2 = X2[:4000], Y2[:4000]
    n_test = Xt.shape[0]
    Xfull = np.vstack([X1, X2])
    Yfull = np.vstack([Y1, Y2])
    log(f"full-data training matrix {Xfull.shape}")

    lp_coverage = profile_coverage(
        {"fold1 (armA)": Y1, "fold2 (armB)": Y2, "fold1+fold2 (full)": Yfull}, Yt)

    arms = {"armA": (X1, Y1, X2, Y2), "armB": (X2, Y2, X1, Y1)}
    results, timings, selected, search_log = {}, [], {}, {}
    deadline_s = max(args.search_deadline_min, 0.0) * 60.0

    # ---------------- tuning: once, at tune_seed, never touching the test fold ------
    total_search_s = 0.0
    for transform in TRANSFORMS:
        configs = sample_configs(args.n_configs, transform, args.tune_seed)
        for arm, (Xtr, Ytr, Xv, Yv) in arms.items():
            tag = f"{transform}/{arm}"
            log(f"SEARCH {tag}: {args.n_configs} random configs, scored by macro AP on "
                f"the validation fold ({'fold2' if arm == 'armA' else 'fold1'})")
            best, allr, n_done, cut, s = run_search(transform, Xtr, Ytr, Xv, Yv,
                                                    configs, deadline_s, args, tag)
            selected[tag] = best
            search_log[tag] = {"n_configs_requested": args.n_configs,
                               "n_configs_evaluated": n_done,
                               "budget_cut_after": cut, "search_seconds": s,
                               "all": allr}
            total_search_s += s
    log(f"TOTAL TUNING TIME {total_search_s / 60:.1f} min on {args.n_jobs} CPU threads")

    # ---------------- final fits ---------------------------------------------------
    saved = []

    def save(P, transform, arm, mode, seed):
        """Write one test probability matrix, verify it, and score it."""
        assert P.shape == (n_test, 5), P.shape
        P = np.ascontiguousarray(P.astype(np.float32))
        assert np.isfinite(P).all(), f"non-finite probability in {transform}/{arm}"
        assert P.min() >= 0.0 and P.max() <= 1.0 + 1e-6, \
            f"probability outside [0, 1] in {transform}/{arm}: " \
            f"[{P.min():.6f}, {P.max():.6f}]"
        path = pred_dir / f"{MODEL}_{transform}_{arm}_{mode}_seed{seed}.npy"
        np.save(path, P)
        assert np.array_equal(np.load(path), P), f"{path.name} did not round-trip"
        per_label, macro = aps(Yt, P)
        key = f"{transform}_{arm}_{mode}_seed{seed}"
        results[key] = {"macro_ap": macro,
                        **{f"ap_{LABEL_COLS[j]}": per_label[j] for j in range(5)}}
        saved.append({"file": path.name, "shape": list(P.shape), "dtype": str(P.dtype),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        log(f"  SAVED {path.name} mAP5={macro:.4f} "
            f"[{', '.join(f'{a:.4f}' for a in per_label)}]")
        return P

    for mode in MODES:
        for transform in TRANSFORMS:
            for seed in seeds:
                set_global_seeds(seed)
                test_by_arm = {}
                for arm, (Xtr, Ytr, Xv, Yv) in arms.items():
                    tag = f"{transform}/{arm}"
                    cfg = selected[tag]["config"] if mode == "tuned" else {}
                    is_def = (mode == "default")
                    fit = fit_br if transform == "BR" else fit_lp
                    predict = predict_br if transform == "BR" else predict_lp
                    mdl, bi, ft = fit(Xtr, Ytr, cfg, seed, args,
                                      None if is_def else Xv,
                                      None if is_def else Yv, default=is_def)
                    P, pt = predict(mdl, Xt)
                    test_by_arm[arm] = save(P, transform, arm, mode, seed)
                    timings.append({"transform": transform, "arm": arm, "mode": mode,
                                    "seed": seed, "n_train_rows": int(Xtr.shape[0]),
                                    "fit_seconds": ft, "predict_seconds": pt,
                                    "rounds": bi, "n_jobs": args.n_jobs})

                save(np.mean([test_by_arm["armA"], test_by_arm["armB"]], axis=0),
                     transform, "ensemble", mode, seed)

                # -------- full-data arm ----------------------------------------
                fit = fit_br if transform == "BR" else fit_lp
                predict = predict_br if transform == "BR" else predict_lp
                if mode == "tuned":
                    # Refit on both folds with each arm's configuration, held to the
                    # number of rounds early stopping chose for that arm and seed. The
                    # test fold still never participates in that choice.
                    fulls = {}
                    for arm in ARMS:
                        cfg = selected[f"{transform}/{arm}"]["config"]
                        rounds = [t for t in timings
                                  if t["transform"] == transform and t["arm"] == arm
                                  and t["mode"] == mode and t["seed"] == seed][0]["rounds"]
                        mdl, bi, ft = fit(Xfull, Yfull, cfg, seed, args, n_rounds=rounds)
                        P, pt = predict(mdl, Xt)
                        lab = "fullA" if arm == "armA" else "fullB"
                        fulls[lab] = save(P, transform, lab, mode, seed)
                        timings.append({"transform": transform, "arm": lab, "mode": mode,
                                        "seed": seed, "n_train_rows": int(Xfull.shape[0]),
                                        "fit_seconds": ft, "predict_seconds": pt,
                                        "rounds": rounds, "n_jobs": args.n_jobs})
                    save(np.mean([fulls["fullA"], fulls["fullB"]], axis=0),
                         transform, "full", mode, seed)
                else:
                    mdl, bi, ft = fit(Xfull, Yfull, {}, seed, args, default=True)
                    P, pt = predict(mdl, Xt)
                    save(P, transform, "full", mode, seed)
                    timings.append({"transform": transform, "arm": "full", "mode": mode,
                                    "seed": seed, "n_train_rows": int(Xfull.shape[0]),
                                    "fit_seconds": ft, "predict_seconds": pt,
                                    "rounds": bi, "n_jobs": args.n_jobs})

    # ---------------- row-order control --------------------------------------------
    # Permuting the rows of a stored matrix must collapse its mAP-5 towards prevalence.
    # If it does not, the stored order is not the test fold's order and every
    # downstream comparison is meaningless.
    first = saved[0]["file"]
    P0 = np.load(pred_dir / first)
    perm = np.random.RandomState(0).permutation(len(P0))
    control = {
        "file": first,
        "macro_ap_as_stored": macro_ap(Yt, P0),
        "macro_ap_rows_permuted": macro_ap(Yt, P0[perm]),
        "macro_prevalence": float(np.mean(Yt.mean(axis=0))),
    }
    control["collapses_to_prevalence_when_permuted"] = bool(
        control["macro_ap_rows_permuted"] < control["macro_ap_as_stored"])
    log(f"row-order control on {first}: as stored mAP5="
        f"{control['macro_ap_as_stored'] * 100:.2f}, rows permuted mAP5="
        f"{control['macro_ap_rows_permuted'] * 100:.2f}, macro prevalence="
        f"{control['macro_prevalence'] * 100:.2f}")
    if not control["collapses_to_prevalence_when_permuted"]:
        log("  !! WARNING: permuting the rows did not degrade the score. Either the "
            "stored row order is not the test fold's, or the model is at chance.")

    # ---------------- aggregate and write ------------------------------------------
    # result.csv holds one row per (transform, arm, mode, seed); summary.csv holds the
    # seed mean and sample standard deviation (ddof=1) of each metric, x100, which is
    # the form the supplementary table reports.
    rows = []
    for k, v in sorted(results.items()):
        tr, arm, mode, sd = k.split("_")
        rows.append({"model": MODEL, "transform": tr, "arm": arm, "mode": mode,
                     "seed": int(sd.replace("seed", "")), "macro_ap": v["macro_ap"],
                     **{f"ap_{lb}": v[f"ap_{lb}"] for lb in LABEL_COLS}})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "result.csv", index=False)

    metric_cols = ["macro_ap"] + [f"ap_{lb}" for lb in LABEL_COLS]
    g = df.groupby(["transform", "arm", "mode"])[metric_cols]
    agg = (100 * g.mean()).add_suffix("_mean_x100").join(
        (100 * g.std(ddof=1)).add_suffix("_sd_x100").fillna(0.0))
    agg.insert(0, "n_seeds", g.size())
    agg = agg.reset_index()
    agg.to_csv(out_dir / "summary.csv", index=False)

    manifest_path = pred_dir / f"MANIFEST_{MODEL}.json"
    try:
        manifest_ref = str(manifest_path.relative_to(REPO_ROOT))
    except ValueError:                       # --pred_dir pointed outside the repo
        manifest_ref = str(manifest_path)

    budget_records = [
        {"cell": tag,
         "n_configs_requested": int(v["n_configs_requested"]),
         "n_configs_evaluated": int(v["n_configs_evaluated"]),
         "budget_cut_after": v["budget_cut_after"],
         "search_seconds": float(v["search_seconds"]),
         "best_val_macro_ap": float(selected[tag]["val_macro_ap"])}
        for tag, v in search_log.items()]
    budget = pd.DataFrame(budget_records)

    payload = {
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/tree_baselines_xgboost.py",
        "model": MODEL,
        "protocol": (
            "XGBoost on the 330 descriptors, BR and LP. armA trains on fold1 and "
            "validates on fold2, armB swaps them; ensemble is the elementwise mean of "
            "the two arms' test matrices (fold-matched scope). fullA/fullB refit on "
            "fold1+fold2 with each arm's selected configuration, held to the number of "
            "boosting rounds early stopping chose for that arm and seed; full is their "
            "mean (full-data scope). The test fold is never used for tuning, "
            "thresholding or early stopping. Tuning happens once at tune_seed and is "
            "reused by every model seed. Selection metric: macro average precision "
            "over the 5 labels on the validation fold. The default mode uses the "
            "library defaults, changed only by n_jobs and random_state, and does not "
            "consume the seed, so its across-seed standard deviation is exactly zero."
        ),
        "seeds": seeds,
        "tune_seed": args.tune_seed,
        "smoke_test": bool(args.smoke),
        "environment": env,
        "search_space": SEARCH_SPACE_DOC,
        "search_budget": budget_records,
        "search_budget_note": (
            "n_configs_evaluated is what the cell actually spent. Any cell below "
            "n_configs_requested was cut by the per-cell wall-clock deadline and its "
            "selected configuration is the best of that many candidates, not of the "
            "nominal budget."
        ),
        "lp_unseen_profile_caveat": lp_coverage,
        "verification": {
            "n_features": len(fcols),
            "n_test_rows": int(n_test),
            "test_row_order_sha256": row_sha,
            "test_row_order_matches_manuscript_run": bool(row_sha_matches),
            "row_order_note": (
                "Predictions are emitted in final_test file order. The loaded label "
                "matrix was compared against a fresh read of the raw table, and the "
                "Hash column was fingerprinted."
            ),
            "row_order_permutation_control": control,
            "predictions_manifest": manifest_ref,
        },
        "cost_seconds": {
            "tuning": total_search_s,
            "final_fits": float(sum(t["fit_seconds"] for t in timings)),
            "prediction": float(sum(t["predict_seconds"] for t in timings)),
            "wallclock": time.time() - t_wall0,
        },
        "metrics_csv": "result.csv (per seed), summary.csv (seed mean and sd, x100)",
    }
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2, default=str))
    (out_dir / "selected_config.json").write_text(json.dumps(
        {k: {"config": v["config"], "best_iteration": v["best_iteration"],
             "val_macro_ap": v["val_macro_ap"]} for k, v in selected.items()},
        indent=2, sort_keys=True))
    (out_dir / "search_trace.json").write_text(
        json.dumps(search_log, indent=2, default=str))
    pd.DataFrame(timings).to_csv(out_dir / "timings.csv", index=False)
    manifest_path.write_text(json.dumps({
        "generated_at": payload["generated_at"],
        "generated_by": payload["generated_by"],
        "model": MODEL,
        "canonical_label_order": list(LABEL_COLS),
        "test_row_order_sha256": row_sha,
        "note": "Row order is final_test file order, verified against a fresh read of "
                "the raw table. Each file is an (n_test, 5) float32 matrix of "
                "per-label marginal probabilities.",
        "files": saved,
    }, indent=2))

    # ---------------- report -------------------------------------------------------
    pd.set_option("display.width", 200)
    print("\n" + "=" * 86)
    print("  SEARCH BUDGET ACTUALLY SPENT")
    print("=" * 86)
    print(budget.to_string(index=False))
    short = budget[budget.n_configs_evaluated < budget.n_configs_requested]
    if len(short):
        print(f"\n  BUDGET SHORTFALL in {len(short)} of {len(budget)} cells: "
              f"{', '.join(short.cell)}. Raise --search_deadline_min, or set it to 0, "
              f"to spend the full budget.")

    print("\n" + "=" * 86)
    print(f"  TEST mAP-5 (x100), mean +/- sd over seeds {seeds}, "
          f"{n_test}-row test fold")
    print("=" * 86)
    print(agg[["transform", "arm", "mode", "n_seeds",
               "macro_ap_mean_x100", "macro_ap_sd_x100"]].round(2).to_string(index=False))

    log(f"TOTAL WALL-CLOCK {(time.time() - t_wall0) / 60:.1f} min on {args.n_jobs} CPU "
        f"threads, device={args.device}")
    print(f"\nSaved -> {out_dir}  ({len(saved)} prediction matrices in {pred_dir})")


if __name__ == "__main__":
    with RunLogger(
        script_name="tree_baselines_xgboost.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
