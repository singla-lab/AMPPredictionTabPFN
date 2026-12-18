"""
Random-initialisation control: the same architecture with its learned weights gone.

Backs the "Random initialisation" row of the supplementary table "Controls on the source
of accuracy" (Supplementary Section "Where the accuracy comes from"): mAP-5 of 11.88
(0.04) for BR and 11.97 (0.01) for LP against a prevalence floor of 11.84, and paired
differences against the pre-trained run of -65.13 [-67.56, -62.82] for BR and -65.83
[-68.29, -63.40] for LP over 2,000 shared resamples.

This control ablates the LEARNED WEIGHTS rather than the context; the companion
shuffled-in-context-label control is the mirror image. Context, features, split and every
hyper-parameter are those of the shipped evaluation (scripts/evaluate.py): fit on fold1 +
fold2 concatenated (65,870 rows), predict_proba on the full 16,489-row test fold in chunks
of --chunk_size (10,000 in the committed run), BinaryRelevance / LabelPowerset with
n_estimators=16, random_state=<run seed>, ignore_pretraining_limits=True. The only thing
removed is the pre-trained checkpoint.

Phases 2 and 3 of scripts/evaluate.py:run_one are reproduced; Phase 1 (the 5-fold
out-of-fold pass, used only to pick honest-F1 thresholds) is not, so no threshold-dependent
metric is reported here. That cannot affect average precision. set_global_seeds is not
called: TabPFN takes its preprocessing seed from random_state via infer_random_state, not
from the global RNGs.

HOW THE WEIGHTS ARE RANDOMISED
------------------------------
tabpfn 8.2.0 builds a model in two steps (tabpfn/model_loading.py:load_model):

    architecture = ARCHITECTURES[checkpoint["architecture_name"]]
    cfg, _       = architecture.parse_config(checkpoint["config"])
    model        = architecture.get_architecture(cfg, ...)   # <- constructor init
    model.load_state_dict(state_dict)                        # <- learned weights

This script performs the first three lines and SKIPS the fourth. Nothing is zeroed,
rescaled, perturbed or hand-initialised: the weights are exactly what TabPFNV3.__init__
produces, which is the architecture's own published initialisation scheme
(tabpfn/architectures/tabpfn_v3.py, tabpfn 8.2.0):

    xavier_uniform_   q_projection / k_projection / v_projection weights
    zeros_            every attention out_projection weight      (lines 785, 834, 889)
    zeros_            every MLP second linear layer weight       (line 671)
    zeros_            SoftmaxScalingMLP query_mlp[-1] weight+bias (lines 717-718)
    trunc_normal_     inducing_vectors, std=0.02                 (line 1312)
    trunc_normal_     cls_tokens, std=0.02                       (line 1519)
    torch defaults    everything else (nn.Linear / nn.LayerNorm / nn.Embedding
                      reset_parameters: Kaiming-uniform weights, uniform bias)

EVERY learned tensor is reinitialised, the input embedding and the output head included,
and init_inventory.csv lists them all with shapes and first/second moments so a referee
can check that claim tensor by tensor. In the committed run: 510 state-dict tensors, of
which 509 parameter tensors holding 53,153,144 elements are reinitialised, plus one
non-learned buffer, regression_borders (5,001 elements, read only by the regressor and
never on a classification forward pass), which is COPIED from the checkpoint so that the
learned weights are the only difference between the two arms.

One reinitialised tensor is nevertheless bit-identical to the checkpoint:
column_aggregator.rope.freqs (8 elements), a rotary-embedding frequency table held as a
non-trainable nn.Parameter (requires_grad=False) rather than as a buffer. It is a
deterministic function of the architecture configuration, so the constructor recomputes
the checkpoint's values exactly. It is counted among the 509 and reported separately as
n_parameter_tensors_bit_identical_to_checkpoint, so that a referee diffing the two state
dicts finds the coincidence documented rather than unexplained.

The randomised model reaches TabPFN through its own supported injection point,
tabpfn.base.ClassifierModelSpecs, so preprocessing, ensembling, softmax temperature and
inference config are untouched and identical to the pre-trained arm. One correction is
applied: the ClassifierModelSpecs branch of initialize_tabpfn_model returns before the
line that sets MAX_CPU_SAMPLES, so this script applies the same dataclasses.replace itself
and records whether the resulting InferenceConfig equals the one the normal path builds
(it did, in the committed run). One random network is drawn per run seed and SHARED by
BR's five per-label models and LP's single model, mirroring the pre-trained arm where all
six share one checkpoint; torch.manual_seed(7,000,000 + run_seed) is called immediately
before construction.

THE METRIC, AND THREE VIEWS OF IT
---------------------------------
src/utils/metrics.py:fast_ap breaks ties by row order instead of grouping them. That is
harmless on continuous TabPFN probabilities but catastrophic here, because an untrained
network can emit a CONSTANT column, which is maximally tied: fast_ap would then score the
arbitrary row order of the test file rather than the predictor. This script therefore uses
its own tie-grouped average precision everywhere, point estimates and bootstrap alike,
verifies it against sklearn.metrics.average_precision_score on every matrix it scores, and
reports fast_ap beside it so the size of the effect is measured rather than asserted.

Inference runs in chunks, and the untrained network emits ONE CONSTANT VALUE PER CHUNK:
every column is constant within every chunk in all six committed runs. Across the test
fold a column therefore takes as many distinct values as there are chunks, separated by
float32 round-off, and exact tie grouping reads that round-off as a genuine ranking --
it picks up the prevalence difference between the first chunk and the rest, which is the
row order of the file. All three readings are reported side by side, for both arms:

  exact tie-grouped (rtol=0)  sklearn-equivalent, no tuning parameter. THE HEADLINE, and
                              the conservative choice: it credits the random-init arm with
                              the chunk artefact instead of removing it. 11.88 / 11.97.
  tolerance-grouped (rtol)    differences below a relative tolerance collapse into one tie
                              group; applied identically to both arms, with the effect on
                              the pre-trained arm measured, not assumed.
  scored within chunks        AP inside each chunk, pooled by positives. No tolerance
                              parameter; inside a chunk the predictor is exactly constant,
                              so this is what a constant predictor earns (11.8481 for the
                              random-init runs of both transforms).

The paired bootstrap runs on the exact rtol=0 metric, that is, on the headline.

CAVEATS
-------
* The chunk structure is a function of --chunk_size; the published numbers used 10,000.
* Observed between-chunk relative spreads in the committed run range from exactly 0 to
  2.9e-04, so RTOL_GROUPED = 1e-5 collapses some chunk boundaries and not others. That is
  why the tolerance-grouped reading is one of three views and not the headline.
* The shuffled-in-context-label comparator row is QUOTED (SHUFFLED_CONTEXT_MAP5,
  --shuffled_context_map5); this script does not refit that arm.
* The prevalence floor and the pre-trained arm are recomputed here from this repo's own
  data and prediction cache with the same tie-grouped metric, so every row of the
  supplementary table sits on one axis.

Reads:  data/final/final_fold{1,2} and final_test (Parquet or CSV), and the cached
        pre-trained probabilities under data/preds_prob/ through src.data.preds_cache,
        whose SHA-256 fingerprint check is left on.
Writes: results/analysis_v2/random_init/ -- preds/<model>_randinit_seed<seed>.npy with a
        sidecar .json per run, init_inventory.csv, init_record.json, headline_summary.csv,
        per_label.csv, per_seed.csv, degeneracy.csv, metric_contrast.csv and
        random_init_summary.json. Creates its own directory; nothing else is touched.

Usage:
    python scripts/random_init_control.py --stage all --device cuda:0
    python scripts/random_init_control.py --stage fit --device cuda:0
    python scripts/random_init_control.py --stage analyze --n_bootstraps 5000
    python scripts/random_init_control.py --stage fit --inventory_only --device cpu
"""
import argparse
import csv
import dataclasses
import datetime
import gc
import hashlib
import json
import pathlib
import platform
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, load_dataset
from src.data.preds_cache import ANALYSIS_LABELS, SEEDS, load_labels, load_run
from src.utils import RunLogger
from src.utils.metrics import fast_ap   # for the tie-handling contrast only

DATA_DIR = REPO_ROOT / "data" / "final"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "random_init"
PREDS_DIR = OUT_DIR / "preds"

MODELS = ["BR", "LP"]
N_ESTIMATORS = 16
CHUNK_SIZE = 10_000
IDX4 = [LABEL_COLS.index(c) for c in ANALYSIS_LABELS]

# Base offset for the weight-initialisation seed. Deliberately distinct from the
# permutation seed bases used by the shuffled-in-context-label control, so the two
# controls can never share a random stream.
RANDINIT_SEED_BASE = 7_000_000

# Relative tolerance for the tolerance-grouped metric view. See the docstring: the
# observed between-chunk relative spreads run from 0 to 2.9e-04, so this collapses the
# narrower chunk boundaries and not the wider ones. Its effect on BOTH arms is measured
# and written to the summary rather than assumed to be zero.
RTOL_GROUPED = 1e-5

# Quoted comparator, NOT recomputed here: mAP-5 x100, mean (sd) over the same three
# seeds, of the shuffled-in-context-label control, i.e. the pre-trained checkpoint with
# the five label columns of the in-context set permuted across rows. Supplementary
# table "Controls on the source of accuracy". Override with --shuffled_context_map5,
# or pass "none" to drop the comparator rows.
SHUFFLED_CONTEXT_MAP5 = {"BR": (15.5577, 0.2866), "LP": (10.5277, 0.1981)}
SHUFFLED_CONTEXT_SOURCE = (
    "quoted from the shuffled-in-context-label control; not recomputed by this script"
)


# ── small helpers ─────────────────────────────────────────────────────────────────────
def _now():
    return datetime.datetime.now().isoformat()


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _gpu_name(device: str) -> str:
    try:
        import torch
        if device.startswith("cuda"):
            idx = int(device.split(":")[1]) if ":" in device else 0
            return torch.cuda.get_device_name(idx)
    except Exception:
        pass
    return "cpu"


def _free_memory(*objs):
    for o in objs:
        del o
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _mean_sd(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else 0.0)


def _write_csv(path, rows):
    """Write a list of uniform dicts; a no-op when there is nothing to write."""
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ── tie-grouped average precision ─────────────────────────────────────────────────────
def ap_tiegrouped(y_true: np.ndarray, y_score: np.ndarray, rtol: float = 0.0) -> float:
    """
    Average precision with tied scores GROUPED. At rtol=0 this is exactly
    sklearn.metrics.average_precision_score.

    AP = sum_k (R_k - R_{k-1}) * P_k over DISTINCT score thresholds. A constant score
    column therefore yields exactly the prevalence, which is the correct answer;
    src/utils/metrics.py:fast_ap would instead score the row order of the file. That is
    why this script carries its own average precision rather than calling fast_ap.

    WHY rtol EXISTS
    ---------------
    Test inference runs in chunks (--chunk_size). A randomly initialised network emits a
    value that is constant WITHIN each chunk but differs between chunks by float32
    round-off alone. Exact tie grouping treats that round-off as a genuine ranking, so AP
    picks up the difference in label prevalence between the first chunk and the rest of
    the test file. That is the row order of the file, not a property of the predictor --
    the same failure mode as fast_ap, reached through a different door.

    rtol collapses score differences below a RELATIVE tolerance into one tie group. It is
    applied identically to both arms, and the metric is reported at rtol=0 and at
    rtol=RTOL_GROUPED side by side, so nothing is hidden by the choice.

    Returns 0.5 for a single-class column, matching src/utils/metrics.py:compute_ap.
    """
    y_true = np.asarray(y_true)
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == len(y_true):
        return 0.5
    s_in = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s_in, kind="stable")
    y = y_true[order]
    s = s_in[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    if rtol > 0:
        tol = rtol * np.maximum(np.abs(s[:-1]), np.abs(s[1:]))
        brk = np.nonzero(np.abs(np.diff(s)) > tol)[0]
    else:
        brk = np.nonzero(np.diff(s))[0]
    last = np.r_[brk, len(s) - 1]          # last row of every tie group
    tp_d = tp[last].astype(np.float64)
    fp_d = fp[last].astype(np.float64)
    precision = tp_d / np.maximum(tp_d + fp_d, 1e-300)
    recall = tp_d / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def verify_ap_against_sklearn(y_true, probs, tag):
    """Max |ap_tiegrouped - sklearn| over the label columns of one matrix."""
    from sklearn.metrics import average_precision_score
    worst, k = 0.0, 0
    for j in range(y_true.shape[1]):
        col = np.nan_to_num(probs[:, j], nan=0.5)
        if len(np.unique(y_true[:, j])) < 2:
            continue
        k += 1
        a = ap_tiegrouped(y_true[:, j], col)
        b = float(average_precision_score(y_true[:, j], col))
        worst = max(worst, abs(a - b))
    # A matrix in which every column was skipped must not read as "exact".
    return {"tag": tag, "n_columns_compared": k,
            "max_abs_dev_vs_sklearn": worst if k else None}


def per_label_matrix(Y, probs, rtol=0.0):
    """Per-label tie-grouped AP for one (N, L) matrix."""
    probs = np.nan_to_num(probs, nan=0.5)
    return np.array([ap_tiegrouped(Y[:, j], probs[:, j], rtol)
                     for j in range(Y.shape[1])])


def macro_aps(y_true, probs, rtol=0.0):
    """Per-label AP (tie-grouped), mAP-5 and mAP-4."""
    aps = per_label_matrix(y_true, probs, rtol)
    return (list(map(float, aps)), float(np.mean(aps)),
            float(np.mean([aps[j] for j in IDX4])))


def ap_within_chunks(Y, probs, chunk_size):
    """
    Average precision computed INSIDE each inference chunk and pooled.

    This carries no tolerance parameter. Within a chunk the random-init predictor is
    provably constant (measured spread exactly 0.0 in every committed run), so its AP
    there is exactly that chunk's prevalence. Pooling the per-chunk APs weighted by
    positives therefore reports what a constant predictor earns, with the between-chunk
    ordering -- an artefact of running inference in several calls, not a property of the
    peptides -- removed by construction. Applied identically to both arms.
    """
    n, L = Y.shape
    probs = np.nan_to_num(probs, nan=0.5)
    out = []
    for j in range(L):
        num = den = 0.0
        for st in range(0, n, chunk_size):
            yc = Y[st:st + chunk_size, j]
            npos = int(yc.sum())
            if npos == 0 or npos == len(yc):
                continue
            num += npos * ap_tiegrouped(yc, probs[st:st + chunk_size, j])
            den += npos
        out.append(num / den if den else 0.5)
    return np.array(out)


# ── degeneracy diagnostics ────────────────────────────────────────────────────────────
def degeneracy_report(probs: np.ndarray, chunk_size: int = CHUNK_SIZE) -> dict:
    """
    Is the prediction matrix degenerate? Constant columns, columns that are constant
    WITHIN EACH INFERENCE CHUNK, all-equal rows, NaN. Fractions are of the test rows.

    The chunk test is the decisive one and carries no arbitrary threshold. Inference runs
    in chunks, and a randomly initialised network emits one value per chunk; across the
    whole test set the column then shows n_unique = n_chunks, which a naive
    "n_unique <= 1" test waves through as non-degenerate. Asking instead "is this column
    constant inside every chunk?" answers the referee's question directly, and the
    relative-spread figure says how far apart the chunk values are (float32 round-off, or
    something real).
    """
    n, L = probs.shape
    finite = np.isfinite(probs)
    n_nan = int((~finite).sum())
    rows_any_nan = int((~finite).any(axis=1).sum())
    rows_all_nan = int((~finite).all(axis=1).sum())
    starts = list(range(0, n, chunk_size))

    cols = []
    for j in range(L):
        c = probs[:, j]
        cf = c[np.isfinite(c)]
        nuniq = int(np.unique(cf).size) if cf.size else 0
        ptp = float(np.max(cf) - np.min(cf)) if cf.size else float("nan")
        mu = float(np.mean(cf)) if cf.size else float("nan")
        rel = (ptp / abs(mu)) if (cf.size and mu != 0) else float("nan")
        ulp = (float(np.spacing(np.float32(abs(mu))))
               if cf.size and np.isfinite(mu) and mu != 0 else float("nan"))
        const_in_chunks = bool(cf.size and all(
            np.unique(c[st:st + chunk_size][np.isfinite(c[st:st + chunk_size])]).size <= 1
            for st in starts))
        cols.append({
            "label": LABEL_COLS[j],
            "n_unique": nuniq,
            "n_chunks": len(starts),
            "is_constant": bool(nuniq <= 1),
            "is_constant_within_every_chunk": const_in_chunks,
            "n_unique_equals_n_chunks": bool(nuniq == len(starts)),
            "ptp": ptp,
            "relative_spread": rel,
            "ptp_in_float32_ulps": (ptp / ulp) if (ulp and ulp > 0) else float("nan"),
            # no usable ordering: the whole column spans < 1e-5 relatively
            "is_constant_to_1e-5_relative": bool(np.isfinite(rel) and rel <= 1e-5),
            "min": float(np.min(cf)) if cf.size else float("nan"),
            "max": float(np.max(cf)) if cf.size else float("nan"),
            "mean": mu,
            "sd": float(np.std(cf, ddof=1)) if cf.size > 1 else 0.0,
            "frac_rows_at_modal_value": (
                float(np.max(np.unique(cf, return_counts=True)[1]) / n)
                if cf.size else float("nan")),
        })

    # All label probabilities equal, on rows that are entirely finite. nan_to_num before
    # the test would both invent and destroy equalities.
    fin = finite.all(axis=1)
    rows_all_equal = int(np.sum(
        fin & ((np.max(np.where(finite, probs, np.nan), axis=1)
                - np.min(np.where(finite, probs, np.nan), axis=1)) == 0)))
    return {
        "n_rows": n,
        "n_labels": L,
        "chunk_size": int(chunk_size),
        "n_chunks": len(starts),
        "n_nan_cells": n_nan,
        "n_rows_all_nan": rows_all_nan,
        "frac_rows_with_any_nan": rows_any_nan / n,
        "n_constant_columns": int(sum(c["is_constant"] for c in cols)),
        "all_columns_constant": bool(all(c["is_constant"] for c in cols)),
        "n_columns_constant_within_every_chunk":
            int(sum(c["is_constant_within_every_chunk"] for c in cols)),
        "all_columns_constant_within_every_chunk":
            bool(all(c["is_constant_within_every_chunk"] for c in cols)),
        "n_columns_constant_to_1e-5_relative":
            int(sum(c["is_constant_to_1e-5_relative"] for c in cols)),
        "max_relative_spread": float(np.nanmax([c["relative_spread"] for c in cols])),
        "max_column_sd": float(max(c["sd"] for c in cols)),
        "n_rows_all_labels_equal": rows_all_equal,
        "frac_rows_all_labels_equal": rows_all_equal / n,
        "columns": cols,
    }


# ── data ──────────────────────────────────────────────────────────────────────────────
def load_train_test():
    """Exactly scripts/evaluate.py:load_train_test -- fold1 + fold2 as context."""
    X1, Y1, feat = load_dataset(str(DATA_DIR / "final_fold1.csv"))
    X2, Y2, _ = load_dataset(str(DATA_DIR / "final_fold2.csv"), feature_cols=feat)
    X_te, Y_te, _ = load_dataset(str(DATA_DIR / "final_test.csv"), feature_cols=feat)
    X_tr = np.concatenate([X1, X2], axis=0)
    Y_tr = np.concatenate([Y1, Y2], axis=0)
    del X1, X2, Y1, Y2
    gc.collect()
    return X_tr, Y_tr, X_te, Y_te, feat


def predict_chunked(model, X, chunk_size):
    """Identical to scripts/evaluate.py:_predict_chunked."""
    chunks = []
    for start in range(0, len(X), chunk_size):
        p = model.predict_proba(X[start:start + chunk_size])
        chunks.append(np.asarray(p, dtype=np.float32))
    return np.concatenate(chunks, axis=0)


# ── the random-weight model ───────────────────────────────────────────────────────────
def _checkpoint_path():
    from tabpfn.model_loading import resolve_model_path
    paths, _, names, _ = resolve_model_path(
        model_path=None, which="classifier", version="v3"
    )
    return paths[0], names[0]


def _tensor_stats(t):
    """First and second moments of one state-dict tensor, for the inventory."""
    x = t.detach().float().cpu()
    return {
        "numel": int(x.numel()),
        "shape": list(x.shape),
        "mean": float(x.mean()),
        "sd": float(x.std(unbiased=False)),
        "min": float(x.min()),
        "max": float(x.max()),
        "frac_exactly_zero": float((x == 0).float().mean()),
    }


def build_random_model(seed: int, verbose: bool = True):
    """
    Construct TabPFNV3 from the released checkpoint's config WITHOUT loading its learned
    weights. Returns (ClassifierModelSpecs, record). See the module docstring.
    """
    import torch
    from tabpfn.architectures import ARCHITECTURES
    from tabpfn.base import ClassifierModelSpecs
    from tabpfn.checkpoint import Checkpoint
    from tabpfn.constants import ModelVersion
    from tabpfn.inference_config import cpu_sample_limit
    from tabpfn.model_loading import load_model

    path, name = _checkpoint_path()
    ck = Checkpoint(str(path)).load()
    arch_name = ck.get("architecture_name", "tabpfn_v2")
    arch = ARCHITECTURES[arch_name]
    cfg, unused = arch.parse_config(ck["config"])

    # the config the NORMAL path would hand the classifier. load_model is the honest way
    # to obtain it, but it also builds a full 53M-parameter pre-trained model we do not
    # want and leaves a second copy of the checkpoint in an lru_cache.
    _pretrained, criterion, arch_cfg_pre, inf_cfg_raw = load_model(
        path=path, cache_trainset_representation=False
    )
    del _pretrained
    inf_cfg = dataclasses.replace(
        inf_cfg_raw, MAX_CPU_SAMPLES=cpu_sample_limit(ModelVersion.V3)
    )

    init_seed = RANDINIT_SEED_BASE + seed
    torch.manual_seed(init_seed)
    torch.cuda.manual_seed_all(init_seed)
    model = arch.get_architecture(cfg, cache_trainset_representation=False)

    ck_sd = {k: v for k, v in ck["state_dict"].items() if "criterion." not in k}
    fresh_sd = model.state_dict()
    param_names = {n for n, _ in model.named_parameters()}
    buf_names = {n for n, _ in model.named_buffers()}

    assert set(fresh_sd) == set(ck_sd), (
        "state_dict keys differ between the fresh architecture and the checkpoint: "
        f"only-fresh={sorted(set(fresh_sd) - set(ck_sd))[:5]} "
        f"only-ckpt={sorted(set(ck_sd) - set(fresh_sd))[:5]}"
    )

    # Keep the non-learned buffers identical to the checkpoint so that the LEARNED
    # weights are the only difference between the arms.
    copied = []
    for n in sorted(buf_names):
        fresh_sd[n] = ck_sd[n].clone()
        copied.append(n)
    model.load_state_dict(fresh_sd)
    model.eval()

    requires_grad = {n: bool(t.requires_grad) for n, t in model.named_parameters()}
    inventory = []
    n_coincide = 0
    coinciding = []
    for n in sorted(fresh_sd):
        kind = "parameter" if n in param_names else "buffer"
        # Does the freshly built tensor happen to EQUAL the checkpoint's? For a
        # deterministic table (the RoPE frequency table, a non-trainable nn.Parameter)
        # it does, and a referee diffing the two will find it.
        same = bool(torch.equal(fresh_sd[n], ck_sd[n])) if kind == "parameter" else None
        if same:
            n_coincide += 1
            coinciding.append(n)
        r = {"tensor": n, "kind": kind,
             "requires_grad": requires_grad.get(n, ""),
             "reinitialised": kind == "parameter",
             "equals_checkpoint": same,
             "source": ("constructor init" if kind == "parameter"
                        else "copied from checkpoint")}
        rs = _tensor_stats(fresh_sd[n])
        ps = _tensor_stats(ck_sd[n])
        r.update({f"rand_{k}": v for k, v in rs.items()})
        r.update({f"pre_{k}": v for k, v in ps.items() if k not in ("numel", "shape")})
        inventory.append(r)

    n_param_elems = sum(int(fresh_sd[n].numel()) for n in param_names)
    n_buf_elems = sum(int(fresh_sd[n].numel()) for n in buf_names)

    # Claim 1, computed not asserted: the inference config handed to the random arm is
    # the one the NORMAL path would build. The ClassifierModelSpecs branch of
    # initialize_tabpfn_model returns before the MAX_CPU_SAMPLES replace, so this is the
    # fairness check that matters.
    from tabpfn.base import initialize_tabpfn_model
    _pre_models, _pre_cfgs, _pre_norm, pre_inf = initialize_tabpfn_model(
        model_path=str(path), which="classifier", fit_mode="fit_preprocessors")
    inf_cfg_matches = bool(inf_cfg == pre_inf)
    del _pre_models, _pre_cfgs, _pre_norm

    # Claim 2, computed not asserted: every embedding / decoder / output-head tensor
    # really is reinitialised, i.e. differs from the checkpoint.
    import re as _re
    emb_out = [n for n in fresh_sd
               if _re.search(r"embedding|cls_token|inducing|decoder|output|head|"
                             r"y_encoder", n, _re.I)]
    n_emb_out = len(emb_out)
    emb_out_reinit = bool(n_emb_out > 0 and all(
        (n in param_names) and not torch.equal(fresh_sd[n], ck_sd[n])
        for n in emb_out))

    record = {
        # the checkpoint is identified by name and content hash, never by local path
        "checkpoint_name": name,
        "checkpoint_sha256": _sha256_file(path),
        "architecture_name": arch_name,
        "unused_config_keys": sorted(unused.keys()),
        "init_seed_rule": f"torch.manual_seed({RANDINIT_SEED_BASE} + run_seed)",
        "init_seed": init_seed,
        "n_state_dict_tensors": len(fresh_sd),
        "n_parameter_tensors": len(param_names),
        "n_buffer_tensors": len(buf_names),
        "n_parameter_elements_reinitialised": n_param_elems,
        "n_buffer_elements_copied_from_checkpoint": n_buf_elems,
        "buffers_copied_from_checkpoint": copied,
        "state_dict_keys_match_checkpoint": True,
        "criterion_from_checkpoint_is_none": criterion is None,
        "embedding_and_output_layers_reinitialised": emb_out_reinit,
        "embedding_and_output_tensors_checked": n_emb_out,
        "n_parameter_tensors_bit_identical_to_checkpoint": n_coincide,
        "parameter_tensors_bit_identical_to_checkpoint": coinciding,
        "bit_identical_note": (
            "A reinitialised parameter can still equal the checkpoint when it is a "
            "deterministic table rather than a learned weight; the rotary-embedding "
            "frequency table column_aggregator.rope.freqs is held as a non-trainable "
            "nn.Parameter and coincides by construction."),
        "load_state_dict_of_learned_weights_called": False,
        "MAX_CPU_SAMPLES_raw_from_checkpoint": int(inf_cfg_raw.MAX_CPU_SAMPLES),
        "MAX_CPU_SAMPLES_applied": int(inf_cfg.MAX_CPU_SAMPLES),
        "inference_config_matches_normal_path": inf_cfg_matches,
        "architecture_config_matches_normal_path": bool(cfg == arch_cfg_pre),
        "inventory": inventory,
    }
    if verbose:
        print(f"[init] seed={seed} torch.manual_seed({init_seed}) "
              f"{len(param_names)} parameter tensors ({n_param_elems:,} elements) "
              f"reinitialised; {len(buf_names)} buffer(s) ({n_buf_elems:,} elements) "
              f"copied from the checkpoint", flush=True)

    specs = ClassifierModelSpecs(
        model=model, architecture_config=cfg, inference_config=inf_cfg
    )
    del ck, ck_sd, fresh_sd
    from tabpfn.model_loading import _load_checkpoint_cached
    _load_checkpoint_cached.cache_clear()
    gc.collect()
    return specs, record


def install_random_weights(specs):
    """
    Point src.models.* at the randomly initialised network.

    src/models/binary_relevance.py and src/models/label_powerset.py each do
    ``from src.models.base import _get_tabpfn``, which binds the name into THEIR module
    namespace, so both bindings are replaced. Nothing under src/ is edited on disk; the
    patch lives and dies with this process. Every keyword argument the shipped factory
    passes is passed unchanged -- only ``model_path`` is added.
    """
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    import src.models  # noqa: F401  (ensures the submodules are imported)

    def _get_tabpfn_random(device="auto", n_estimators=16, seed=42,
                           ignore_pretraining_limits=True):
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V3,
            model_path=specs,
            device=device,
            n_estimators=n_estimators,
            random_state=seed,
            ignore_pretraining_limits=ignore_pretraining_limits,
        )

    # Every submodule, not just the two this control uses: classifier_chain.py,
    # ensemble_cc.py and probabilistic_cc.py import _get_tabpfn the same way, and
    # src/models/__init__.py imports all of them. Patching only BR and LP would leave a
    # trap where extending --models to CC/ECC/PCC silently ran the PRE-TRAINED checkpoint
    # while the log claimed otherwise.
    patched = []
    for name, mod in sorted(sys.modules.items()):
        if (name == "src.models" or name.startswith("src.models.")) and \
                mod is not None and hasattr(mod, "_get_tabpfn"):
            mod._get_tabpfn = _get_tabpfn_random
            patched.append(name)
    return patched


def write_init_artefacts(record, seed):
    """init_inventory.csv (one row per state-dict tensor) and init_record.json."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import tabpfn
    import torch

    rec = dict(record)
    inv = rec.pop("inventory")
    _write_csv(OUT_DIR / "init_inventory.csv", inv)
    rec.update({"describes_run_seed": int(seed), "generated_at": _now(),
                "generated_by": "scripts/random_init_control.py",
                "python": platform.python_version(), "numpy_version": np.__version__,
                "tabpfn_version": tabpfn.__version__, "torch_version": torch.__version__})
    (OUT_DIR / "init_record.json").write_text(json.dumps(rec, indent=2, default=float))
    print(f"[init] wrote init_inventory.csv ({len(inv)} tensors) and init_record.json; "
          f"parameter tensors bit-identical to the checkpoint: "
          f"{rec['parameter_tensors_bit_identical_to_checkpoint']}", flush=True)


# ── stage: fit ────────────────────────────────────────────────────────────────────────
def stage_fit(args):
    from src.models import BinaryRelevance, LabelPowerset
    import tabpfn

    model_cls = {"BR": BinaryRelevance, "LP": LabelPowerset}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.inventory_only:
        # CPU-cheap path: build one random network, write the tensor inventory, stop.
        # Lets a referee audit the randomisation without a GPU and without fitting.
        _specs, record = build_random_model(args.seeds[0])
        write_init_artefacts(record, args.seeds[0])
        return

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    X_tr, Y_tr, X_te, Y_te, feat = load_train_test()
    load_s = time.perf_counter() - t_load
    print(f"[data] context {X_tr.shape}  test {X_te.shape}  n_features={len(feat)} "
          f"({load_s:.1f}s)", flush=True)

    wrote_inventory = False
    for seed in args.seeds:
        specs, record = build_random_model(seed)
        if not wrote_inventory:
            write_init_artefacts(record, seed)
            wrote_inventory = True
        patched = install_random_weights(specs)
        print(f"[patch] _get_tabpfn replaced in: {', '.join(patched)}", flush=True)

        for model in args.models:
            tag = f"{model.lower()}_randinit_seed{seed}"
            out_npy = PREDS_DIR / f"{tag}.npy"
            out_json = PREDS_DIR / f"{tag}.json"
            if out_npy.exists() and not args.overwrite:
                print(f"[skip] {tag} exists", flush=True)
                continue

            kwargs = {"n_estimators": args.n_estimators, "seed": seed,
                      "device": args.device, "ignore_pretraining_limits": True}
            print(f"[fit ] {tag}  {model_cls[model].__name__}({kwargs})", flush=True)
            t_fit = time.perf_counter()
            m = model_cls[model](**kwargs)
            m.fit(X_tr, Y_tr)
            fit_s = time.perf_counter() - t_fit

            # confirm the fitted estimator really holds the random net
            def _holds_random(est):
                mods = getattr(est, "models_", None)
                if mods is None:
                    return None
                return bool(any(mm is specs.model for mm in mods))
            if model == "BR":
                holds = [_holds_random(c) for c in m.classifiers_]
            else:
                holds = [_holds_random(m.classifier_)]

            if not all(h is True for h in holds):
                raise RuntimeError(
                    f"{tag}: fitted estimator(s) do not hold the randomly initialised "
                    f"network (holds={holds}). The monkeypatch did not take effect; "
                    f"refusing to record a contaminated run.")

            t_inf = time.perf_counter()
            probs = predict_chunked(m, X_te, args.chunk_size)
            inf_s = time.perf_counter() - t_inf

            n_lp_classes = (int(len(getattr(m, "class_to_id_", {})))
                            if model == "LP" else None)
            del m
            _free_memory()

            np.save(out_npy, np.asarray(probs, dtype=np.float32))
            aps, map5, map4 = macro_aps(Y_te, probs)
            deg = degeneracy_report(probs, args.chunk_size)
            chk = verify_ap_against_sklearn(Y_te, probs, tag)

            meta = {
                "arm": "random_init", "model": model, "seed": seed,
                "generated_by": "scripts/random_init_control.py",
                "init_seed": record["init_seed"],
                "init_seed_rule": record["init_seed_rule"],
                "checkpoint_name": record["checkpoint_name"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "n_parameter_tensors_reinitialised": record["n_parameter_tensors"],
                "n_parameter_elements_reinitialised":
                    record["n_parameter_elements_reinitialised"],
                "buffers_copied_from_checkpoint":
                    record["buffers_copied_from_checkpoint"],
                "fitted_estimator_holds_random_model": holds,
                "model_kwargs": kwargs,
                "device": args.device, "gpu_name": _gpu_name(args.device),
                "tabpfn_version": tabpfn.__version__,
                "numpy_version": np.__version__,
                "chunk_size": args.chunk_size,
                "context_shape": list(X_tr.shape), "test_shape": list(X_te.shape),
                "label_cols": list(LABEL_COLS),
                "n_lp_powerset_classes_fitted": n_lp_classes,
                "fit_s": round(fit_s, 2), "infer_s": round(inf_s, 2),
                "probs_path": str(out_npy.relative_to(REPO_ROOT)),
                "probs_sha256": _sha256_file(out_npy),
                "per_label_ap": {LABEL_COLS[j]: float(aps[j])
                                 for j in range(len(LABEL_COLS))},
                "map5": map5, "map4": map4,
                "ap_metric": "tie-grouped (sklearn-equivalent), NOT fast_ap",
                "ap_verification": chk,
                "degeneracy": deg,
                "finished_at": _now(),
            }
            out_json.write_text(json.dumps(meta, indent=2, default=float))
            print(f"[done] {tag}  mAP-5={map5:.4f}  mAP-4={map4:.4f}  "
                  f"const_cols={deg['n_constant_columns']}/{len(LABEL_COLS)}  "
                  f"const_within_chunk="
                  f"{deg['n_columns_constant_within_every_chunk']}/{len(LABEL_COLS)}  "
                  f"nan_cells={deg['n_nan_cells']}  "
                  f"fit={fit_s:.0f}s infer={inf_s:.0f}s", flush=True)
            del probs
            _free_memory()

        del specs
        _free_memory()


# ── stage: analyze ────────────────────────────────────────────────────────────────────
def load_random_init(model, seed):
    """
    Load one random-init matrix and check it against the fingerprint its own run wrote.

    The .npy holds a plain (N, L) float32 array, as written by the fit stage; the sidecar
    .json carries the SHA-256 of that file. The pre-trained arm is fingerprint-checked
    the same way by src.data.preds_cache.load_run.
    """
    path = PREDS_DIR / f"{model.lower()}_randinit_seed{seed}.npy"
    if not path.exists():
        return None, str(path.relative_to(REPO_ROOT))
    side = path.with_suffix(".json")
    if side.exists():
        meta = json.loads(side.read_text())
        stored = meta.get("probs_sha256")
        if stored and stored != _sha256_file(path):
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: the sidecar .json does not describe "
                f"this array. Re-run --stage fit --overwrite for this cell.")
        if meta.get("label_cols") and list(meta["label_cols"]) != list(LABEL_COLS):
            raise ValueError(f"label order mismatch in {path.name}")
    return np.load(path).astype(np.float64), None


def load_pretrained(model, seed, n_test):
    """
    The shipped pre-trained arm, from the canonical cache, with its stored fingerprint
    verified and its row count checked against the ground-truth matrix.
    """
    P = load_run(model, seed, verify=True)["test_probs"].astype(np.float64)
    if P.shape != (n_test, len(LABEL_COLS)):
        raise ValueError(
            f"cached {model} seed{seed} test probabilities are {P.shape}, expected "
            f"{(n_test, len(LABEL_COLS))}: the cache is not row-aligned with "
            f"data/final/final_test.")
    return P


def paired_bootstrap(Y, probs_rand, probs_pre, n_boot=2000, seed=42):
    """
    Paired bootstrap on AP differences using IDENTICAL resamples for both arms.

    probs_rand / probs_pre are lists of (N, L) matrices, one per seed. Each resample
    draws one index set, scores every seed of both arms on it, and averages over seeds
    (convention A: mean of per-seed metrics). Returns the full-sample delta, the
    percentile interval, and the per-label versions. Scored at rtol=0, the exact
    sklearn-equivalent metric.
    """
    rng = np.random.RandomState(seed)
    n = len(Y)
    L = Y.shape[1]
    rand = [np.nan_to_num(p, nan=0.5) for p in probs_rand]
    pre = [np.nan_to_num(p, nan=0.5) for p in probs_pre]

    boot_rand = np.empty((n_boot, L))
    boot_pre = np.empty((n_boot, L))
    kept = np.zeros(n_boot, dtype=bool)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        yb = Y[idx]
        # a resample with a single-class column is undefined for AP; skip it
        if any(len(np.unique(yb[:, j])) < 2 for j in range(L)):
            continue
        kept[b] = True
        boot_rand[b] = np.mean(
            [[ap_tiegrouped(yb[:, j], p[idx, j]) for j in range(L)] for p in rand],
            axis=0)
        boot_pre[b] = np.mean(
            [[ap_tiegrouped(yb[:, j], p[idx, j]) for j in range(L)] for p in pre],
            axis=0)

    br_ = boot_rand[kept]
    bp_ = boot_pre[kept]
    d_label = br_ - bp_
    d_map5 = d_label.mean(axis=1)
    d_map4 = d_label[:, IDX4].mean(axis=1)

    full_rand = np.mean([per_label_matrix(Y, p) for p in rand], axis=0)
    full_pre = np.mean([per_label_matrix(Y, p) for p in pre], axis=0)

    def summarise(full_delta, draws):
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return {
            "delta": float(full_delta),
            "ci_lower": float(lo), "ci_upper": float(hi),
            "significant": bool(lo > 0 or hi < 0),
            "boot_mean": float(draws.mean()), "boot_sd": float(draws.std(ddof=1)),
            "frac_draws_delta_ge_0": float(np.mean(draws >= 0)),
        }

    return {
        "n_bootstraps_requested": int(n_boot),
        "n_bootstraps_used": int(kept.sum()),
        "n_bootstraps_skipped_single_class": int(n_boot - kept.sum()),
        "resample_seed": int(seed),
        "convention": "A (mean over seeds of per-seed metric), shared resamples",
        "direction": "random_init minus pretrained",
        "mAP5": summarise(full_rand.mean() - full_pre.mean(), d_map5),
        "mAP4": summarise(full_rand[IDX4].mean() - full_pre[IDX4].mean(), d_map4),
        "per_label": {
            LABEL_COLS[j]: summarise(full_rand[j] - full_pre[j], d_label[:, j])
            for j in range(L)
        },
    }


def parse_comparator(values):
    """
    Parse ``MODEL=mean[,sd]`` pairs (mAP-5 x100) for the quoted shuffled-context row.
    None keeps SHUFFLED_CONTEXT_MAP5; a single "none" drops the comparator rows.
    """
    if values is None:
        return dict(SHUFFLED_CONTEXT_MAP5)
    if len(values) == 1 and values[0].strip().lower() == "none":
        return {}
    out = {}
    for item in values:
        model, _, rhs = item.partition("=")
        if not rhs:
            raise ValueError(f"--shuffled_context_map5 expects MODEL=mean[,sd], got "
                             f"{item!r}")
        parts = [p for p in rhs.split(",") if p != ""]
        out[model.strip().upper()] = (
            float(parts[0]), float(parts[1]) if len(parts) > 1 else float("nan"))
    return out


def stage_analyze(args):
    import tabpfn

    comparator = parse_comparator(args.shuffled_context_map5)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Ground truth through the same loader the prediction cache is aligned to.
    _Y_train, Y_te = load_labels()
    n_test, L = Y_te.shape
    seeds = list(args.seeds)
    models = list(args.models)

    ap_checks = []

    # ── arm matrices ──────────────────────────────────────────────────────────────────
    rand_probs, pre_probs, used_seeds = {}, {}, {}
    missing = []
    for model in models:
        rp, pp, ss = [], [], []
        for s in seeds:
            mat, miss = load_random_init(model, s)
            if mat is None:
                missing.append(miss)
                continue
            if mat.shape != (n_test, L):
                raise ValueError(
                    f"random-init {model} seed{s} is {mat.shape}, expected "
                    f"{(n_test, L)}: not row-aligned with the test fold.")
            rp.append(mat)
            ap_checks.append(verify_ap_against_sklearn(Y_te, mat, f"random_{model}_seed{s}"))
            pre = load_pretrained(model, s, n_test)
            pp.append(pre)
            ap_checks.append(
                verify_ap_against_sklearn(Y_te, pre, f"pretrained_{model}_seed{s}"))
            ss.append(s)
        rand_probs[model], pre_probs[model], used_seeds[model] = rp, pp, ss
    if missing:
        print(f"[warn] {len(missing)} random-init matrices missing; run --stage fit. "
              f"First: {missing[0]}", flush=True)

    # ── point estimates: the three metric views, side by side ─────────────────────────
    def arm_summary(mats, ss):
        A = np.array([per_label_matrix(Y_te, m) for m in mats])      # (n_seed, L), rtol=0
        map5 = A.mean(axis=1)
        map4 = A[:, IDX4].mean(axis=1)
        B = per_label_matrix(Y_te, np.mean(mats, axis=0))            # convention B
        # the same thing with chunk-boundary round-off collapsed
        Ag = np.array([per_label_matrix(Y_te, m, args.rtol_grouped) for m in mats])
        map5g = Ag.mean(axis=1)
        Ac = np.array([ap_within_chunks(Y_te, m, args.chunk_size) for m in mats])
        map5c = Ac.mean(axis=1)
        return {
            "mAP5_mean_within_chunk": _mean_sd(map5c)[0],
            "mAP5_sd_within_chunk": _mean_sd(map5c)[1],
            "per_label_mean_within_chunk": {
                LABEL_COLS[j]: _mean_sd(Ac[:, j])[0] for j in range(L)},
            "mAP5_mean_rtol_grouped": _mean_sd(map5g)[0],
            "mAP5_sd_rtol_grouped": _mean_sd(map5g)[1],
            "per_label_mean_rtol_grouped": {
                LABEL_COLS[j]: _mean_sd(Ag[:, j])[0] for j in range(L)},
            "rtol_used_for_grouped": args.rtol_grouped,
            "per_seed_per_label_ap": {
                str(ss[i]): {LABEL_COLS[j]: float(A[i, j]) for j in range(L)}
                for i in range(len(mats))},
            "per_label_mean": {LABEL_COLS[j]: _mean_sd(A[:, j])[0] for j in range(L)},
            "per_label_sd": {LABEL_COLS[j]: _mean_sd(A[:, j])[1] for j in range(L)},
            "per_seed_map5": {str(ss[i]): float(map5[i]) for i in range(len(mats))},
            "mAP5_mean_convA": _mean_sd(map5)[0], "mAP5_sd_convA": _mean_sd(map5)[1],
            "mAP4_mean_convA": _mean_sd(map4)[0], "mAP4_sd_convA": _mean_sd(map4)[1],
            "mAP5_convB_seed_averaged_probs": float(B.mean()),
            "mAP4_convB_seed_averaged_probs": float(B[IDX4].mean()),
            "n_seeds": len(mats),
        }

    summaries = {}
    for model in models:
        if rand_probs[model]:
            summaries[model] = {
                "random_init": arm_summary(rand_probs[model], used_seeds[model]),
                "pretrained": arm_summary(pre_probs[model], used_seeds[model]),
            }
    if not summaries:
        raise SystemExit("No random-init predictions found; run --stage fit first.")

    # ── degeneracy ────────────────────────────────────────────────────────────────────
    degen = {}
    for model in models:
        for i, m in enumerate(rand_probs[model]):
            degen[f"{model}_seed{used_seeds[model][i]}"] = degeneracy_report(
                m.astype(np.float32), args.chunk_size)

    # ── what fast_ap would have reported, made concrete ───────────────────────────────
    # The random-init columns are constant to within float32 rounding, so almost every
    # test row is tied. fast_ap breaks those ties by ROW ORDER, i.e. by the order of the
    # test file, which is not a property of the predictor at all. Quantify the damage
    # rather than just asserting it.
    contrast = []
    for model in models:
        for arm, mats in (("random_init", rand_probs[model]),
                          ("pretrained", pre_probs[model])):
            for i, m in enumerate(mats):
                mm = np.nan_to_num(m, nan=0.5)
                tg = float(np.mean([ap_tiegrouped(Y_te[:, j], mm[:, j]) for j in range(L)]))
                fa = float(np.mean([fast_ap(Y_te[:, j], mm[:, j]) for j in range(L)]))
                contrast.append({
                    "model": model, "arm": arm, "seed": used_seeds[model][i],
                    "map5_tiegrouped_x100": round(tg * 100, 4),
                    "map5_fast_ap_x100": round(fa * 100, 4),
                    "fast_ap_minus_tiegrouped_x100": round((fa - tg) * 100, 4),
                })

    # ── floor ─────────────────────────────────────────────────────────────────────────
    prevalence = Y_te.mean(axis=0)
    floor_recomputed = float(prevalence.mean())
    # the AP a constant predictor actually achieves, by label: equals the prevalence
    # under tie grouping, which is the check that the floor row means what it says
    const_ap = np.array([ap_tiegrouped(Y_te[:, j], np.zeros(n_test)) for j in range(L)])

    # ── bootstraps ────────────────────────────────────────────────────────────────────
    boots = {}
    for model in models:
        if rand_probs[model]:
            boots[model] = paired_bootstrap(
                Y_te, rand_probs[model], pre_probs[model],
                n_boot=args.n_bootstraps, seed=args.bootstrap_seed)

    # ── summary JSON ──────────────────────────────────────────────────────────────────
    res = {
        "generated_at": _now(),
        "generated_by": "scripts/random_init_control.py",
        "experiment": "random-weight TabPFN control",
        "manuscript_element": ("Supplementary 'Where the accuracy comes from', "
                               "random-initialisation row and paired differences"),
        "protocol": (
            "Architecture rebuilt from the released checkpoint's own config with the "
            "learned weights never loaded; context, features, split, n_estimators=16 "
            "and chunked inference identical to the shipped evaluation. One random "
            "network per run seed, shared by BR's per-label models and LP's single "
            "model. The pre-trained arm is the canonical cache, rescored here with the "
            "same tie-grouped average precision."),
        "preds_cache": "data/preds_prob/ (see MANIFEST.json)",
        "random_init_preds": str(PREDS_DIR.relative_to(REPO_ROOT)),
        "tabpfn_version": tabpfn.__version__,
        "numpy_version": np.__version__,
        "python": platform.python_version(),
        "seeds": seeds, "seeds_used": used_seeds, "models": models,
        "n_test": int(n_test), "n_labels": int(L),
        "chunk_size": int(args.chunk_size),
        "n_bootstraps": int(args.n_bootstraps),
        "bootstrap_seed": int(args.bootstrap_seed),
        "missing_prediction_files": missing,
        "ap_metric": ("tie-grouped, equivalent to "
                      "sklearn.metrics.average_precision_score; "
                      "src/utils/metrics.py:fast_ap deliberately NOT used because a "
                      "constant column is maximally tied"),
        "ap_verification_max_abs_dev_vs_sklearn": (
            max(c["max_abs_dev_vs_sklearn"] for c in ap_checks) if ap_checks else None),
        "ap_verification_detail": ap_checks,
        "floor": {
            "map5_prevalence_floor_recomputed": floor_recomputed,
            "map4_prevalence_floor_recomputed": float(prevalence[IDX4].mean()),
            "per_label_prevalence": {LABEL_COLS[j]: float(prevalence[j])
                                     for j in range(L)},
            "per_label_ap_of_a_constant_predictor": {
                LABEL_COLS[j]: float(const_ap[j]) for j in range(L)},
            "map5_of_a_constant_predictor": float(const_ap.mean()),
            "floor_equals_constant_predictor_ap":
                bool(abs(float(const_ap.mean()) - floor_recomputed) < 1e-12),
        },
        "chunk_boundary_artefact": {
            "what": (f"Inference runs in chunks of {args.chunk_size:,} rows and the "
                     "random-init network emits one value per chunk, so each column "
                     "takes as many distinct values as there are chunks, separated by "
                     "float32 round-off. Exact tie grouping reads that round-off as a "
                     "ranking and picks up the prevalence difference between the first "
                     "chunk and the rest of the file, which is the row order of the "
                     "file and not the predictor. Per-column spreads, relative and in "
                     "float32 ULPs, are in degeneracy.csv."),
            "rtol_grouped": args.rtol_grouped,
            "effect_x100": {
                m: {
                    "random_init": round(
                        (summaries[m]["random_init"]["mAP5_mean_rtol_grouped"]
                         - summaries[m]["random_init"]["mAP5_mean_convA"]) * 100, 6),
                    "pretrained": round(
                        (summaries[m]["pretrained"]["mAP5_mean_rtol_grouped"]
                         - summaries[m]["pretrained"]["mAP5_mean_convA"]) * 100, 6),
                } for m in summaries},
            "note": ("The same tolerance is applied to both arms and its effect on the "
                     "pre-trained arm is measured, not assumed. The paired bootstrap "
                     "runs at rtol=0, the exact sklearn-equivalent metric with no "
                     "tuning parameter and the conservative choice: it credits the "
                     "random-init arm with the chunk artefact rather than removing it."),
        },
        "fast_ap_contrast": {
            "why": ("src/utils/metrics.py:fast_ap breaks ties by row order, and the "
                    "random-init columns are constant to within float32 rounding, so "
                    "it would score the row order of the test file, not the predictor."),
            "rows": contrast,
            "max_abs_inflation_x100_random_init": max(
                [abs(c["fast_ap_minus_tiegrouped_x100"]) for c in contrast
                 if c["arm"] == "random_init"] or [None]),
            "max_abs_inflation_x100_pretrained": max(
                [abs(c["fast_ap_minus_tiegrouped_x100"]) for c in contrast
                 if c["arm"] == "pretrained"] or [None]),
        },
        "shuffled_context_comparator": {
            "map5_x100": {k: {"mean": v[0], "sd": v[1]} for k, v in comparator.items()},
            "source": SHUFFLED_CONTEXT_SOURCE,
        },
        "arms": summaries,
        "degeneracy": degen,
        "paired_bootstrap": boots,
    }
    (OUT_DIR / "random_init_summary.json").write_text(
        json.dumps(res, indent=2, default=float))

    # ── headline_summary.csv — every arm of the table on one axis ─────────────────────
    rows = []

    def add(block, arm, model, metric, value, sd="", lo="", hi="", note=""):
        rows.append({"block": block, "arm": arm, "model": model, "metric": metric,
                     "value_x100": "" if value == "" else round(float(value) * 100, 4),
                     "sd_x100": "" if sd == "" else round(float(sd) * 100, 4),
                     "ci_lo_x100": "" if lo == "" else round(float(lo) * 100, 4),
                     "ci_hi_x100": "" if hi == "" else round(float(hi) * 100, 4),
                     "note": note})

    add("headline", "prevalence floor", "-", "mAP-5", floor_recomputed, note=(
        "mean test-set prevalence over the labels; AP of any constant-score predictor"))
    for model in models:
        if model in comparator:
            mu, sd = comparator[model]
            add("headline", "shuffled in-context labels", model, "mAP-5",
                mu / 100.0, "" if not np.isfinite(sd) else sd / 100.0,
                note=SHUFFLED_CONTEXT_SOURCE)
    # (block, arm label, which arm, which metric view, note). All three views of the
    # random-init arm are emitted; the exact rtol=0 one is the headline.
    views = [
        ("headline", "random-init weights", "random_init", "convA",
         lambda a, p: f"mean over {a['n_seeds']} seeds (convention A), exact rtol=0 AP"),
        ("headline", "pre-trained weights (shipped)", "pretrained", "convA",
         lambda a, p: "recomputed from data/preds_prob with the tie-grouped AP"),
        ("secondary view", "random-init weights, chunk round-off collapsed",
         "random_init", "rtol_grouped",
         lambda a, p: (f"tie grouping at rtol={args.rtol_grouped:g}; the same tolerance "
                       f"moves the pre-trained arm's mAP-5 by "
                       f"{(p['mAP5_mean_rtol_grouped'] - p['mAP5_mean_convA'])*100:+.6f}")),
        ("secondary view", "random-init weights, scored within chunks",
         "random_init", "within_chunk",
         lambda a, p: ("no tolerance parameter; the predictor is constant inside each "
                       "chunk, so this is what a constant predictor earns. The same "
                       f"metric puts the pre-trained arm at "
                       f"{p['mAP5_mean_within_chunk']*100:.3f}")),
    ]
    for block, label, arm, view, note_fn in views:
        for model in models:
            if model not in summaries:
                continue
            a, pre = summaries[model][arm], summaries[model]["pretrained"]
            add(block, label, model, "mAP-5", a[f"mAP5_mean_{view}"],
                a[f"mAP5_sd_{view}"], note=note_fn(a, pre))
    for model in models:
        if model in boots:
            b = boots[model]["mAP5"]
            add("paired delta", "random-init minus pre-trained", model, "mAP-5 delta",
                b["delta"], "", b["ci_lower"], b["ci_upper"],
                note=(f"{boots[model]['n_bootstraps_used']} shared resamples; "
                      f"significant={b['significant']}"))
    _write_csv(OUT_DIR / "headline_summary.csv", rows)

    # ── per_label.csv ─────────────────────────────────────────────────────────────────
    pl = []
    for model in models:
        if model not in summaries:
            continue
        for j, lab in enumerate(LABEL_COLS):
            r = {"model": model, "label": lab,
                 "prevalence_x100": round(float(prevalence[j]) * 100, 4)}
            for arm in ("random_init", "pretrained"):
                a = summaries[model][arm]
                r[f"{arm}_ap_mean_x100"] = round(a["per_label_mean"][lab] * 100, 4)
                r[f"{arm}_ap_sd_x100"] = round(a["per_label_sd"][lab] * 100, 4)
            if model in boots:
                b = boots[model]["per_label"][lab]
                r["delta_x100"] = round(b["delta"] * 100, 4)
                r["ci_lo_x100"] = round(b["ci_lower"] * 100, 4)
                r["ci_hi_x100"] = round(b["ci_upper"] * 100, 4)
                r["significant"] = b["significant"]
            pl.append(r)
    _write_csv(OUT_DIR / "per_label.csv", pl)

    # ── degeneracy.csv ────────────────────────────────────────────────────────────────
    dg = []
    for key, d in degen.items():
        model, seed = key.split("_seed")
        for c in d["columns"]:
            dg.append({
                "model": model, "seed": seed, "label": c["label"],
                "n_unique_values": c["n_unique"], "n_chunks": c["n_chunks"],
                "is_constant": c["is_constant"],
                "is_constant_within_every_chunk": c["is_constant_within_every_chunk"],
                "relative_spread": c["relative_spread"],
                "ptp_in_float32_ulps": c["ptp_in_float32_ulps"],
                "min": round(c["min"], 8), "max": round(c["max"], 8),
                "mean": round(c["mean"], 8), "sd": round(c["sd"], 10),
                "frac_rows_at_modal_value": round(c["frac_rows_at_modal_value"], 6),
                "n_nan_cells_matrix": d["n_nan_cells"],
                "frac_rows_with_any_nan": round(d["frac_rows_with_any_nan"], 6),
                "n_rows_all_labels_equal": d["n_rows_all_labels_equal"],
                "frac_rows_all_labels_equal": round(d["frac_rows_all_labels_equal"], 6),
                "n_rows": d["n_rows"],
            })
    _write_csv(OUT_DIR / "degeneracy.csv", dg)

    # ── per_seed.csv ──────────────────────────────────────────────────────────────────
    ps = []
    for model in models:
        if model not in summaries:
            continue
        for arm in ("random_init", "pretrained"):
            a = summaries[model][arm]
            for s in a["per_seed_map5"]:
                ps.append({"model": model, "arm": arm, "seed": s,
                           "map5_x100": round(a["per_seed_map5"][s] * 100, 4)})
    _write_csv(OUT_DIR / "per_seed.csv", ps)
    _write_csv(OUT_DIR / "metric_contrast.csv", contrast)

    # ── report ────────────────────────────────────────────────────────────────────────
    print("\n--- Controls on the source of accuracy (mAP-5 x100) ---")
    print(f"  prevalence floor                 {floor_recomputed*100:.3f}")
    for model in models:
        if model not in summaries:
            continue
        a = summaries[model]["random_init"]
        p = summaries[model]["pretrained"]
        line = (f"  {model}: random-init {a['mAP5_mean_convA']*100:.3f} "
                f"(sd {a['mAP5_sd_convA']*100:.3f})   "
                f"pre-trained {p['mAP5_mean_convA']*100:.3f} "
                f"(sd {p['mAP5_sd_convA']*100:.3f})")
        if model in comparator:
            line += f"   shuffled context {comparator[model][0]:.3f} (quoted)"
        print(line)
        print(f"      other views: rtol={args.rtol_grouped:g} grouped "
              f"{a['mAP5_mean_rtol_grouped']*100:.3f}   within-chunk "
              f"{a['mAP5_mean_within_chunk']*100:.3f}")
        if model in boots:
            b = boots[model]["mAP5"]
            print(f"      paired delta {b['delta']*100:+.2f} "
                  f"[{b['ci_lower']*100:.2f}, {b['ci_upper']*100:.2f}] over "
                  f"{boots[model]['n_bootstraps_used']} shared resamples")
    worst = res["ap_verification_max_abs_dev_vs_sklearn"]
    if worst is not None:
        print(f"  tie-grouped AP vs sklearn, worst column deviation: {worst:.3e}")
    print(f"\nSaved -> {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["fit", "analyze", "all"],
                    help="fit needs a GPU; analyze is CPU-only")
    ap.add_argument("--device", default="auto",
                    help="TabPFN device for the fit stage (auto | cuda:0 | cpu)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--n_estimators", type=int, default=N_ESTIMATORS)
    ap.add_argument("--chunk_size", type=int, default=CHUNK_SIZE,
                    help=("test-set prediction chunk size. The committed run used "
                          "10,000; this also sets the chunk-boundary structure the "
                          "degeneracy diagnostics report"))
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--bootstrap_seed", type=int, default=42)
    ap.add_argument("--rtol_grouped", type=float, default=RTOL_GROUPED,
                    help="relative tolerance for the tolerance-grouped metric view")
    ap.add_argument("--overwrite", action="store_true",
                    help="refit cells whose prediction file already exists")
    ap.add_argument("--inventory_only", action="store_true",
                    help=("with --stage fit: build one random network, write "
                          "init_inventory.csv and init_record.json, and stop. CPU-cheap "
                          "audit of the randomisation, no fitting"))
    ap.add_argument("--shuffled_context_map5", nargs="+", default=None,
                    metavar="MODEL=MEAN[,SD]",
                    help=("quoted mAP-5 x100 of the shuffled-in-context-label control "
                          "for the comparator row; default "
                          f"{SHUFFLED_CONTEXT_MAP5}. Pass 'none' to omit the row"))
    args = ap.parse_args()

    if args.stage in ("fit", "all"):
        stage_fit(args)
    if args.stage in ("analyze", "all"):
        if args.inventory_only:
            print("[skip] --inventory_only: the analyze stage is not run", flush=True)
        else:
            stage_analyze(args)


if __name__ == "__main__":
    with RunLogger(
        script_name="random_init_control.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
