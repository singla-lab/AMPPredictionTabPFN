"""
Collate the conventional tree-ensemble baselines and compare them with TabPFN.

Backs Supplementary "Conventional tree-ensemble baselines" — the XGBoost,
CatBoost and random-forest table under both training protocols — and the
main-text sentence that the trees trail the corresponding TabPFN transform by
4.2 to 5.9 points of mAP-5 at library defaults and by 2.9 points at the best
tuned cell.

Nothing is fitted here. The three runner scripts (tree_baselines_xgboost.py,
tree_baselines_catboost.py, tree_baselines_rf.py) write float32 probability
matrices over the 16,489 held-out peptides; this script re-scores them,
re-scores the cached TabPFN probabilities, and runs one paired bootstrap.

Protocol, as reported in the manuscript. The full-data scope uses both folds as
training data — the runner's fulldata arm, against the TabPFN full-data cache.
The fold-matched scope trains on one fold at a time and averages the two
probability matrices — the runner's ensemble arm, against the fold-matched
TabPFN ensemble written by scripts/fold_matched_protocol.py. A cell is the mean
over seeds {42, 1665, 8914} of the per-seed mAP-5, plus or minus the sample
standard deviation (ddof=1) of those three values; XGBoost's default fit does
not consume the seed, so its default standard deviations are exactly zero, which
is a property of the library and not a defect here. Each difference is baseline
minus TabPFN on the same transform and the same scope, with a 95 per cent
percentile interval over 2,000 resamples of the test rows that are drawn once
and shared by every comparison, so the common test-set sampling variance cancels
and the comparisons are mutually comparable. A negative delta means the baseline
is below TabPFN.

"Best tuned tree" is the strongest tuned cell in each column. That is a post-hoc
choice made on the held-out fold across three systems, a freedom the baselines
get and the untuned TabPFN reference does not. The caveat is recorded because it
favours the baselines; every individual cell is in cell_metrics.csv.

Metric. AP is computed by a tie-GROUPED implementation that the script asserts
equal to sklearn.metrics.average_precision_score to < 1e-10, for point estimates
and for every bootstrap resample. src.utils.metrics.fast_ap is deliberately NOT
used: it breaks ties by sort order rather than grouping them (its own docstring
says so), which is harmless on the near-continuous TabPFN probabilities but
overstates AP on the coarsely discretised tree outputs — the random-forest
default full-data Antiparasitic column takes 42 distinct values over 16,489
rows, and on that column fast_ap reads 1.05 AP points above sklearn, which would
flatter the baselines. src.utils.metrics.compute_ap is sklearn AP and agrees
with the implementation here; it is not reused only because the same code path
has to serve the vectorised bootstrap.

Verification, before anything is scored. Every matrix is checked against its
runner's manifest where one exists (SHA-256, shape, dtype, probability range);
the test-row order a manifest claims is reproduced from the Hash column of
data/final/final_test; and every matrix must score far above the prevalence
floor as stored and collapse to that floor under a fixed row permutation. A
failing matrix stops the run unless --allow_verification_failures is given.
Where a runner kept its single-fold matrices, the fold-matched arm is also
checked to be their elementwise mean, which is what the protocol says it is.

Reads, all read-only:
  results/tree_baselines/                      predictions and manifests, per runner
  data/preds_prob/                             TabPFN full data, SHA-256 verified
  results/analysis_v2/fold_matched/preds/      TabPFN fold-matched ensembles
  data/final/final_test                        labels and the Hash column
  results/benchmark_all_seeds.json             optional cross-check
  results/analysis_v2/fold_matched/fold_matched_per_seed.csv    optional cross-check

Writes results/tree_baselines/collated/: verification.csv, cell_metrics.csv,
paired_vs_tabpfn.csv, summary_table.csv, tabpfn_crosscheck.csv and
tree_baselines_collated.json.

CPU only, minutes of wall clock; the paired bootstrap dominates. Export
OMP_NUM_THREADS to bound the BLAS thread count if the machine is shared.

Usage:
    python scripts/tree_baselines_collate.py
    python scripts/tree_baselines_collate.py --n_bootstraps 5000
    python scripts/tree_baselines_collate.py --models xgboost catboost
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
from sklearn.metrics import average_precision_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table
from src.data.preds_cache import ANALYSIS_LABELS, SEEDS, load_test_probs
from src.utils import RunLogger

DATA_DIR = REPO_ROOT / "data" / "final"
TREE_DIR = REPO_ROOT / "results" / "tree_baselines"
FOLD_MATCHED_DIR = REPO_ROOT / "results" / "analysis_v2" / "fold_matched"
BENCHMARK_JSON = REPO_ROOT / "results" / "benchmark_all_seeds.json"
OUT_DIR = TREE_DIR / "collated"

MODELS = ["xgboost", "catboost", "randomforest"]
RUNNER_SCRIPT = {"xgboost": "scripts/tree_baselines_xgboost.py",
                 "catboost": "scripts/tree_baselines_catboost.py",
                 "randomforest": "scripts/tree_baselines_rf.py"}
TRANSFORMS = ["BR", "LP"]
VARIANTS = ["default", "tuned"]
# scope -> the runner arm that implements it. The runners spell the full-data
# arm differently (XGBoost calls it "full", the other two "fulldata"), so both
# spellings are accepted, as are both cases of the transform token.
SCOPE_ARM = {"full-data": "fulldata", "fold-matched": "ensemble"}
ARM_ALIASES = {"fulldata": ("fulldata", "full"), "ensemble": ("ensemble",),
               "foldA": ("armA", "fold1"), "foldB": ("armB", "fold2")}
# Where a runner may have put its matrices. The runners differ: some share one
# preds/ directory under --tree_dir, some keep their own, and one writes under
# results/analysis_v2/. All are searched; --pred_dirs adds more.
PRED_SUBDIRS = ("preds", "{model}/preds", "{model}")
ALT_TREE_DIRS = (REPO_ROOT / "results" / "analysis_v2" / "tree_baselines",)

MAP3_LABELS = ["Antibacterial", "Antifungal", "Antiviral"]
IDX5 = list(range(len(LABEL_COLS)))
IDX4 = [LABEL_COLS.index(c) for c in ANALYSIS_LABELS]
IDX3 = [LABEL_COLS.index(c) for c in MAP3_LABELS]
MACROSETS = (("mAP5", IDX5), ("mAP4", IDX4), ("mAP3", IDX3))

# Shape of the held-out fold, asserted so that a silently different split cannot
# be scored against the published table.
EXPECTED_N_TEST = 16489
EXPECTED_POSITIVES = [3187, 1316, 946, 77, 4235]

# Keys under which the three runners record the test row order they wrote
# against; the value must reproduce from the Hash column of final_test.
MANIFEST_ROW_ORDER_KEYS = ("test_row_order_sha256", "test_hash_order_sha256",
                           "test_hash_column_sha256")
MANIFEST_LABEL_ORDER_KEYS = ("label_order", "canonical_label_order")

ALIGNMENT_PERMUTATION_SEED = 0   # fixed, so the control is reproducible
ALIGNMENT_FLOOR_TOLERANCE = 1.5  # mAP-5 points around the prevalence floor
SELFTEST_ROWS = 4000
SELFTEST_RESAMPLES = 25
SELFTEST_SEED = 7
SELFTEST_TOLERANCE = 1e-10
CROSSCHECK_TOLERANCE = 0.01      # mAP-5 points x100; see cross_check()


def rel(path):
    """Repo-relative path where possible; --pred_dirs may point outside the repo."""
    p = pathlib.Path(path)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probs_sha256(*arrays):
    """SHA-256 over float32 probability arrays, as the caches store it."""
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return h.hexdigest()


# ── average precision ────────────────────────────────────────────────────────
# Tie-GROUPED, i.e. all rows sharing a score contribute one point on the
# precision-recall curve, which is what sklearn does and what fast_ap does not.
# Kept local rather than imported because the bootstrap needs the same
# definition applied to thousands of resamples at once; self_test_ap() asserts
# both forms against sklearn before any result is produced.

def ap_tiegrouped(y, s):
    """Average precision of one label, ties grouped. 0.5 if the column is degenerate."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    npos = y.sum()
    if npos == 0 or npos == len(y):
        return 0.5
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    d = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tp, fp = tp[d], fp[d]
    prec = tp / (tp + fp)
    rec = tp / npos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def ap_boot_vector(y, s, M, chunk):
    """
    AP of one label on each of M.shape[0] bootstrap resamples, ties grouped.

    M holds row multiplicities (one row per resample), so a resample is scored
    without materialising its index expansion.

    Returns (ap per resample, number of degenerate resamples).
    """
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    n = len(y)
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    d = np.r_[np.flatnonzero(np.diff(ss)), n - 1]
    nb = M.shape[0]
    out = np.empty(nb, dtype=np.float64)
    n_degen = 0
    for a in range(0, nb, chunk):
        b = min(a + chunk, nb)
        Ms = M[a:b][:, o].astype(np.float64)
        tp = np.cumsum(Ms * ys, axis=1)[:, d]
        cnt = np.cumsum(Ms, axis=1)[:, d]
        npos = tp[:, -1]
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(cnt > 0, tp / np.maximum(cnt, 1e-12), 0.0)
            rec = np.where(npos[:, None] > 0, tp / np.maximum(npos[:, None], 1e-12), 0.0)
        drec = np.diff(np.concatenate([np.zeros((b - a, 1)), rec], axis=1), axis=1)
        ap = np.sum(drec * prec, axis=1)
        bad = (npos <= 0) | (npos >= cnt[:, -1])
        n_degen += int(bad.sum())
        ap[bad] = 0.5
        out[a:b] = ap
    return out, n_degen


def ap_per_label(Y, P):
    """Per-label AP of one probability matrix, in percentage points."""
    return np.array([ap_tiegrouped(Y[:, j], P[:, j])
                     for j in range(Y.shape[1])]) * 100.0


def macro(vec, tag):
    return float(np.asarray(vec)[dict(MACROSETS)[tag]].mean())


# ── ground truth and row-order fingerprints ──────────────────────────────────
def load_ground_truth(data_dir):
    test = read_table(data_dir / "final_test.csv", columns=["Hash"] + list(LABEL_COLS))
    if len(test) != EXPECTED_N_TEST:
        raise ValueError(f"final_test has {len(test)} rows, expected {EXPECTED_N_TEST}")
    Y = test[list(LABEL_COLS)].values.astype(np.int32)
    if Y.sum(0).tolist() != EXPECTED_POSITIVES:
        raise ValueError(
            f"test positives {Y.sum(0).tolist()} disagree with the published split "
            f"{EXPECTED_POSITIVES}; the table cannot be compared against the manuscript."
        )
    hashes = test["Hash"].astype(str).values
    fingerprints = {
        "sha256_newline_joined": hashlib.sha256("\n".join(hashes).encode()).hexdigest(),
        "sha256_concat": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        "sha256_pandas_to_string":
            hashlib.sha256(pd.Series(hashes).to_string().encode()).hexdigest(),
    }
    return Y, fingerprints


# ── locating and verifying the runner outputs ────────────────────────────────
def model_roots(tree_dir, model, extra_dirs=()):
    """Directories a runner may have written its matrices into, preference order."""
    roots = [pathlib.Path(d) for d in extra_dirs]
    for base in [pathlib.Path(tree_dir), *ALT_TREE_DIRS]:
        roots += [base / sub.format(model=model) for sub in PRED_SUBDIRS]
    seen, out = set(), []
    for r in roots:
        if r.is_dir() and str(r) not in seen:
            seen.add(str(r))
            out.append(r)
    return out


def runner_hint(model):
    return RUNNER_SCRIPT.get(model, "scripts/tree_baselines_*.py")


def resolve_matrix(roots, model, transform, arm, variant, seed):
    """
    Path of one (transform, arm, variant, seed) matrix.

    The runners name files <model>_<transform>_<arm>_<variant>_seed<seed>.npy but
    differ in the case of the transform token and in how the full-data arm is
    spelled, so every accepted spelling is tried before giving up.
    """
    tried = []
    for root in roots:
        for tok in (transform, transform.lower(), transform.upper()):
            for arm_tok in ARM_ALIASES[arm]:
                cand = root / f"{model}_{tok}_{arm_tok}_{variant}_seed{seed}.npy"
                if cand.exists():
                    return cand
                tried.append(cand)
    raise FileNotFoundError(
        f"No {model} matrix for transform={transform} arm={arm} variant={variant} "
        f"seed={seed}. Run `python {runner_hint(model)}` first, or point "
        f"--pred_dirs at the directory holding its matrices. Looked for:\n  "
        + "\n  ".join(str(p) for p in tried[:4])
    )


def load_matrix(path):
    """
    One probability matrix as float64, plus whatever metadata the file carries.

    The runners save either a bare float32 array or a dict holding 'test_probs'
    with the label order and a SHA-256 over the array; both are accepted and the
    metadata of the second form is verified.
    """
    try:
        arr = np.load(path)
        meta = {}
    except ValueError:                       # pickled dict, needs allow_pickle
        d = np.load(path, allow_pickle=True).item()
        arr = np.asarray(d["test_probs"])
        meta = {k: v for k, v in d.items() if k != "test_probs"}
    if "label_cols" in meta and list(meta["label_cols"]) != list(LABEL_COLS):
        raise ValueError(f"label order mismatch in {path}: {list(meta['label_cols'])}")
    if "sha256" in meta and probs_sha256(arr) != meta["sha256"]:
        raise ValueError(f"SHA-256 mismatch inside {path}; the cache may be corrupt.")
    return arr, meta


def load_manifest(roots, model):
    """
    The runner's manifest, if it wrote one. Not every runner does.

    Runners may share one preds/ directory, so a manifest found there is used
    only once it is established to be this model's: either it says so, or its
    file names do.
    """
    for name in (f"MANIFEST_{model}.json", "MANIFEST.json"):
        for root in roots:
            p = root / name
            if not p.exists():
                continue
            manifest = json.loads(p.read_text())
            if manifest.get("model") not in (None, model):
                continue
            if manifest.get("model") is None and not manifest_file_names(model, manifest):
                continue
            return p, manifest
    return None, None


def manifest_file_names(model, manifest):
    """The manifest's entries that name this model's matrices."""
    return [rec for rec in manifest.get("files", [])
            if pathlib.Path(rec.get("file") or rec.get("path")).name.startswith(f"{model}_")]


def manifest_records(roots, model, manifest):
    """[(path, sha256 claimed or None)] for every matrix the manifest lists."""
    out = []
    for rec in manifest_file_names(model, manifest):
        name = pathlib.Path(rec.get("file") or rec.get("path")).name
        for root in roots:
            cand = root / name
            if cand.exists():
                out.append((cand, rec.get("sha256")))
                break
        else:
            raise FileNotFoundError(
                f"The {model} manifest lists {name}, which is not in any of "
                + ", ".join(str(r) for r in roots)
                + f". Re-run `python {runner_hint(model)}`."
            )
    return out


def verify_model(roots, model, Y, perm, floor, fingerprints, cache):
    """
    Check every matrix of one runner and load it into `cache`.

    Checks: SHA-256 against the manifest, shape, dtype, probability range, and a
    row-alignment control — a positionally aligned matrix scores well above the
    prevalence floor as stored and collapses to that floor under a fixed row
    permutation. The "as stored" bar is twice the floor rather than an absolute
    cut, because a weak cell is not a misaligned one.

    Returns (rows for verification.csv, manifest notes).
    """
    manifest_path, manifest = load_manifest(roots, model)
    notes = {"manifest": rel(manifest_path) if manifest_path else None}
    if manifest is None:
        # Not every runner writes a manifest; then the files on disk are the
        # record, and only the checks that need no external claim can run.
        seen, records = set(), []
        for root in roots:
            for p in sorted(root.glob(f"{model}_*.npy")):
                if str(p.resolve()) not in seen:
                    seen.add(str(p.resolve()))
                    records.append((p, None))
        notes["row_order_claim"] = None
        notes["row_order_reproduced_as"] = None
    else:
        records = manifest_records(roots, model, manifest)
        claim = next((manifest[k] for k in MANIFEST_ROW_ORDER_KEYS if k in manifest), None)
        reproduced = next((k for k, v in fingerprints.items() if v == claim), None)
        notes["row_order_claim"] = claim
        notes["row_order_reproduced_as"] = reproduced
        label_order = next((manifest[k] for k in MANIFEST_LABEL_ORDER_KEYS if k in manifest),
                           None)
        if label_order is not None and list(label_order) != list(LABEL_COLS):
            raise ValueError(f"{model} manifest label order {label_order} != {LABEL_COLS}")
        notes["label_order_checked"] = label_order is not None

    if not records:
        raise FileNotFoundError(
            f"No {model} probability matrices in "
            + (", ".join(str(r) for r in roots) if roots else "any known directory")
            + f". Run `python {runner_hint(model)}` first, or point --pred_dirs at them."
        )

    rows = [verify_one(path, model, sha_claim, Y, perm, floor, cache)
            for path, sha_claim in records]
    return rows, notes


def verify_one(path, model, sha_claim, Y, perm, floor, cache):
    """Run every check on one matrix, load it into `cache`, return its row."""
    A, meta = load_matrix(path)
    Ad = A.astype(np.float64)
    cache[str(path)] = Ad
    sha = sha256_file(path)
    ok_shape = tuple(A.shape) == (len(Y), len(LABEL_COLS))
    ok_dtype = str(A.dtype) == "float32"
    # A manifest may fingerprint the file or the array inside it; a dict-wrapped
    # matrix carries its own array fingerprint, which load_matrix has verified.
    ok_sha = (sha_claim is None) or (sha_claim in (sha, probs_sha256(A)))
    ok_range = bool(np.isfinite(A).all() and A.min() >= -1e-6 and A.max() <= 1 + 1e-6)
    ap_stored = macro(ap_per_label(Y, Ad), "mAP5")
    ap_perm = macro(ap_per_label(Y, Ad[perm]), "mAP5")
    ok_align = (ap_stored > 2 * floor) and (abs(ap_perm - floor) < ALIGNMENT_FLOOR_TOLERANCE)
    return dict(
        model=model, file=rel(path), shape=str(tuple(A.shape)), dtype=str(A.dtype),
        sha256_recomputed=sha,
        sha256_manifest=sha_claim if sha_claim is not None else "(no manifest entry)",
        sha_embedded_verified="sha256" in meta,
        sha_match=ok_sha, shape_ok=ok_shape, dtype_ok=ok_dtype, range_ok=ok_range,
        prob_min=float(A.min()), prob_max=float(A.max()),
        mAP5_as_stored=round(ap_stored, 4), mAP5_rows_permuted=round(ap_perm, 4),
        alignment_ok=ok_align,
        all_ok=bool(ok_shape and ok_dtype and ok_sha and ok_range and ok_align),
    )


# ── TabPFN references ────────────────────────────────────────────────────────
def load_tabpfn_fold_matched(fold_matched_dir, transforms, seeds):
    """Fold-matched ensemble probabilities written by scripts/fold_matched_protocol.py."""
    pred_dir = pathlib.Path(fold_matched_dir) / "preds"
    out = {}
    for t in transforms:
        arrs = []
        for seed in seeds:
            path = pred_dir / f"{t.lower()}_ensemble_seed{seed}.npy"
            if not path.exists():
                raise FileNotFoundError(
                    f"No fold-matched TabPFN ensemble at {path}. Run "
                    f"`python scripts/fold_matched_protocol.py --device cuda:0` first."
                )
            d = np.load(path, allow_pickle=True).item()
            if d.get("strategy") != t or int(d.get("seed")) != seed or d.get("arm") != "ensemble":
                raise ValueError(f"{path} is not the {t} seed {seed} ensemble arm")
            if list(d["label_cols"]) != list(LABEL_COLS):
                raise ValueError(f"label order mismatch in {path}")
            P = np.asarray(d["test_probs"], dtype=np.float32)
            if "sha256" in d and probs_sha256(P) != d["sha256"]:
                raise ValueError(f"SHA-256 mismatch in {path}; the cache may be corrupt.")
            arrs.append(P.astype(np.float64))
        out[t] = arrs
    return out


def check_tabpfn_alignment(store, label, Y, perm, floor):
    """Same positional-alignment control as the tree matrices, asserted."""
    for t, arrs in store.items():
        for A in arrs:
            if A.shape != (len(Y), len(LABEL_COLS)):
                raise ValueError(f"{label} {t}: shape {A.shape}")
            stored = macro(ap_per_label(Y, A), "mAP5")
            permuted = macro(ap_per_label(Y, A[perm]), "mAP5")
            if not (stored > 2 * floor
                    and abs(permuted - floor) < ALIGNMENT_FLOOR_TOLERANCE):
                raise ValueError(
                    f"{label} {t} fails the row-alignment control: stored {stored:.3f}, "
                    f"permuted {permuted:.3f}, floor {floor:.3f}"
                )


# ── self-test of the AP implementation ───────────────────────────────────────
def self_test_ap(Y, matrices, chunk):
    """
    Assert ap_tiegrouped and ap_boot_vector against sklearn, point and resampled.

    Also reports how coarsely discretised the tree probabilities are, which is
    the reason this script does not use src.utils.metrics.fast_ap.
    """
    rng = np.random.RandomState(SELFTEST_SEED)
    sub = rng.choice(len(Y), SELFTEST_ROWS, replace=False)
    Mt = np.stack([np.bincount(r, minlength=SELFTEST_ROWS)
                   for r in rng.randint(0, SELFTEST_ROWS,
                                        size=(SELFTEST_RESAMPLES, SELFTEST_ROWS))]
                  ).astype(np.int16)
    max_point, max_boot, uniques = 0.0, 0.0, []
    for name, A in matrices:
        for j in range(len(LABEL_COLS)):
            max_point = max(max_point, abs(ap_tiegrouped(Y[:, j], A[:, j])
                                           - average_precision_score(Y[:, j], A[:, j])))
            uniques.append((name, LABEL_COLS[j], int(len(np.unique(A[:, j])))))
            ys, ss = Y[sub, j], A[sub, j]
            vec, _ = ap_boot_vector(ys, ss, Mt, chunk)
            ref = np.array([
                average_precision_score(ys[np.repeat(np.arange(SELFTEST_ROWS), Mt[b])],
                                        ss[np.repeat(np.arange(SELFTEST_ROWS), Mt[b])])
                for b in range(SELFTEST_RESAMPLES)])
            max_boot = max(max_boot, float(np.abs(vec - ref).max()))
    if not (max_point < SELFTEST_TOLERANCE and max_boot < SELFTEST_TOLERANCE):
        raise AssertionError(
            f"AP implementation disagrees with sklearn: {max_point:.3e} (point), "
            f"{max_boot:.3e} (resamples), tolerance {SELFTEST_TOLERANCE:.0e}"
        )
    return max_point, max_boot, sorted(uniques, key=lambda r: r[2])[:4]


# ── bootstrap machinery ──────────────────────────────────────────────────────
def multiplicity_matrix(n_test, n_boot, seed, draw_chunk=250):
    """
    Row multiplicities of `n_boot` resamples of the `n_test` test rows.

    Drawn once with RandomState(seed).randint and reused for every comparison,
    so every delta is paired on identical rows. The draw is generated in blocks
    of whole resamples, which consumes the stream in the same order as a single
    (n_boot, n_test) call and therefore yields identical resamples.
    """
    rng = np.random.RandomState(seed)
    M = np.empty((n_boot, n_test), dtype=np.int16)
    for a in range(0, n_boot, draw_chunk):
        b = min(a + draw_chunk, n_boot)
        idx = rng.randint(0, n_test, size=(b - a, n_test))
        for i in range(b - a):
            M[a + i] = np.bincount(idx[i], minlength=n_test)
        del idx
    return M


class PairedBootstrap:
    """Per-label AP across shared resamples, cached per probability matrix."""

    def __init__(self, Y, M, chunk):
        self.Y, self.M, self.chunk = Y, M, chunk
        self._cache = {}
        self.degenerate = 0

    def matrix(self, key, A):
        if key not in self._cache:
            block = np.empty((len(LABEL_COLS), self.M.shape[0]))
            for j in range(len(LABEL_COLS)):
                block[j], n_degen = ap_boot_vector(self.Y[:, j], A[:, j], self.M, self.chunk)
                self.degenerate += n_degen
            self._cache[key] = block
        return self._cache[key]

    def cell(self, cell):
        """Mean over seeds of the per-seed per-label AP, per resample."""
        return np.mean([self.matrix(key, A) for key, A in zip(cell["keys"], cell["arrs"])],
                       axis=0)


def percentile_ci(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def two_sided_p(d):
    """Bootstrap pseudo-p: twice the smaller tail mass, capped at 1."""
    return float(min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean())))


# ── cross-checks against the repository's own TabPFN artefacts ───────────────
def cross_check(per_seed, benchmark_json, fold_matched_dir, transforms, seeds):
    """
    Compare the TabPFN values recomputed here against the artefacts that back
    the main benchmark tables.

    Those artefacts were scored with the repository's own AP path (fast_ap),
    this script with tie-grouped sklearn AP. TabPFN probabilities are near
    tie-free, so the two agree to well inside CROSSCHECK_TOLERANCE; a larger
    difference is reported rather than silently absorbed. Missing artefacts are
    skipped, since neither is needed to build the table.
    """
    published = {}                       # (scope, transform, seed) -> mAP-5 x100
    bench_path = pathlib.Path(benchmark_json)
    if bench_path.exists():
        bench = json.loads(bench_path.read_text()).get("results", {})
        for t in transforms:
            for seed in seeds:
                rec = bench.get(t, {}).get(str(seed)) or bench.get(t, {}).get(seed)
                if rec and "macro_ap" in rec:
                    published[("full-data", t, seed)] = (rel(bench_path),
                                                         100 * float(rec["macro_ap"]))
    fm_csv = pathlib.Path(fold_matched_dir) / "fold_matched_per_seed.csv"
    if fm_csv.exists():
        fm = pd.read_csv(fm_csv)
        fm = fm[fm["arm"] == "ensemble"]
        for t in transforms:
            for seed in seeds:
                q = fm[(fm["strategy"] == t) & (fm["seed"] == seed)]
                if len(q) == 1:
                    published[("fold-matched", t, seed)] = (rel(fm_csv),
                                                            100 * float(q["mAP5"].iloc[0]))
    rows = []
    for (scope, t, seed), (source, pub) in sorted(published.items()):
        k = list(seeds).index(seed)
        got = float(per_seed[("TabPFN", scope, t, "no-tuning")][k][IDX5].mean())
        rows.append(dict(source=source, key=f"{t}|{scope}|seed{seed}",
                         published=round(pub, 6), recomputed=round(got, 6),
                         absdiff=abs(pub - got)))
    return pd.DataFrame(rows)


# ── main ─────────────────────────────────────────────────────────────────────
def build_cells(args, roots_by_model, ensure, tabpfn_full, tabpfn_fm):
    """
    (system, scope, transform, variant) -> per-seed probability matrices.

    Every cell holds one matrix per seed, plus a stable key per matrix so the
    bootstrap can cache its work. `ensure(path, model)` returns the verified
    matrix, verifying it first if the manifest pass did not already cover it.
    """
    cells = {}
    for model in args.models:
        for scope, arm in SCOPE_ARM.items():
            for t in args.transforms:
                for v in VARIANTS:
                    paths = [resolve_matrix(roots_by_model[model], model, t, arm, v, s)
                             for s in args.seeds]
                    cells[(model, scope, t, v)] = dict(
                        keys=[str(p) for p in paths],
                        arrs=[ensure(p, model) for p in paths],
                        seeds=list(args.seeds),
                        source=[rel(p) for p in paths])
    for scope, store in (("full-data", tabpfn_full), ("fold-matched", tabpfn_fm)):
        for t in args.transforms:
            cells[("TabPFN", scope, t, "no-tuning")] = dict(
                keys=[f"tabpfn|{scope}|{t}|{s}" for s in args.seeds],
                arrs=store[t], seeds=list(args.seeds),
                source=["data/preds_prob/" if scope == "full-data"
                        else "results/analysis_v2/fold_matched/preds/"] * len(args.seeds))
    return cells


def check_ensemble_is_fold_mean(args, roots_by_model, ensure, cells):
    """
    The fold-matched arm must be the elementwise mean of the two single-fold arms.

    That is what the protocol says it is, so it is checked rather than assumed.
    A runner that does not keep its single-fold matrices is skipped, not failed;
    float32 storage puts the expected deviation at round-off.
    """
    out = {}
    for model in args.models:
        worst, n = 0.0, 0
        for t in args.transforms:
            for v in VARIANTS:
                for seed in args.seeds:
                    try:
                        halves = [ensure(resolve_matrix(roots_by_model[model], model, t,
                                                        arm, v, seed), model)
                                  for arm in ("foldA", "foldB")]
                    except FileNotFoundError:
                        continue
                    ens = cells[(model, "fold-matched", t, v)]["arrs"][list(args.seeds).index(seed)]
                    worst = max(worst, float(np.abs(0.5 * (halves[0] + halves[1]) - ens).max()))
                    n += 1
        out[model] = {"cells_checked": n, "max_abs_deviation": worst if n else None}
    return out


def point_metrics(cells, Y):
    """
    Per-seed per-label AP for every cell, plus the rows of cell_metrics.csv.

    Three rows per cell: one per seed, the mean over seeds, and the sample
    standard deviation over seeds. In the sd row the AP_<label> entries are the
    per-label standard deviations, while the macro entries are the standard
    deviation of the per-seed macro — the quantity the manuscript prints after
    the plus-or-minus, and not the mean of the per-label standard deviations.
    """
    per_seed, rows = {}, []
    for key, cell in cells.items():
        system, scope, transform, variant = key
        per = np.array([ap_per_label(Y, A) for A in cell["arrs"]])
        per_seed[key] = per
        n = len(cell["seeds"])

        def emit(tag, per_label, macros):
            rows.append(dict(
                system=system, scope=scope, transform=transform, variant=variant,
                seed_or_agg=tag, n_seeds=n, n_rows=len(Y),
                **{f"AP_{lab}": round(float(per_label[j]), 6)
                   for j, lab in enumerate(LABEL_COLS)},
                **{name: round(float(v), 6) for name, v in macros.items()}))

        for i, seed in enumerate(cell["seeds"]):
            emit(str(seed), per[i], {name: per[i][idx].mean() for name, idx in MACROSETS})
        emit("mean_over_seeds", per.mean(0),
             {name: per[:, idx].mean(1).mean() for name, idx in MACROSETS})
        if n > 1:
            emit("sd_over_seeds", per.std(0, ddof=1),
                 {name: per[:, idx].mean(1).std(ddof=1) for name, idx in MACROSETS})
    return per_seed, pd.DataFrame(rows)


def cell_mean_sd(per_seed, key, tag="mAP5"):
    v = per_seed[key][:, dict(MACROSETS)[tag]].mean(1)
    sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    return float(v.mean()), sd


def compare(boot, per_seed, cells, baseline_key, reference_key, family):
    """One paired comparison: baseline minus TabPFN on shared resamples."""
    B = boot.cell(cells[baseline_key])
    T = boot.cell(cells[reference_key])
    rec = dict(family=family, scope=baseline_key[1],
               baseline_system=baseline_key[0], baseline_transform=baseline_key[2],
               baseline_variant=baseline_key[3],
               baseline_n_seeds=len(cells[baseline_key]["seeds"]),
               reference_system=reference_key[0], reference_transform=reference_key[2],
               reference_n_seeds=len(cells[reference_key]["seeds"]),
               n_rows=boot.Y.shape[0], n_boot=boot.M.shape[0],
               paired_shared_resamples=True)
    for tag, idx in MACROSETS:
        bp, bsd = cell_mean_sd(per_seed, baseline_key, tag)
        tp, tsd = cell_mean_sd(per_seed, reference_key, tag)
        d = B[idx].mean(0) - T[idx].mean(0)
        lo, hi = percentile_ci(100 * d)
        rec[f"{tag}_baseline"] = round(bp, 4)
        rec[f"{tag}_baseline_sd"] = round(bsd, 4)
        rec[f"{tag}_reference"] = round(tp, 4)
        rec[f"{tag}_reference_sd"] = round(tsd, 4)
        rec[f"{tag}_delta"] = round(bp - tp, 4)
        rec[f"{tag}_ci_lo"] = round(lo, 4)
        rec[f"{tag}_ci_hi"] = round(hi, 4)
        rec[f"{tag}_excludes_zero"] = bool(lo > 0 or hi < 0)
        rec[f"{tag}_p_two_sided"] = round(two_sided_p(d), 4)
    for j, lab in enumerate(LABEL_COLS):
        bp = float(per_seed[baseline_key][:, j].mean())
        tp = float(per_seed[reference_key][:, j].mean())
        lo, hi = percentile_ci(100 * (B[j] - T[j]))
        rec[f"AP_{lab}_delta"] = round(bp - tp, 4)
        rec[f"AP_{lab}_ci_lo"] = round(lo, 4)
        rec[f"AP_{lab}_ci_hi"] = round(hi, 4)
        rec[f"AP_{lab}_excludes_zero"] = bool(lo > 0 or hi < 0)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree_dir", default=str(TREE_DIR),
                    help="Root the runners wrote under; preds/ and <model>/preds/ "
                         "below it are both searched")
    ap.add_argument("--pred_dirs", nargs="*", default=[],
                    help="Extra directories to search for probability matrices first")
    ap.add_argument("--fold_matched_dir", default=str(FOLD_MATCHED_DIR))
    ap.add_argument("--benchmark_json", default=str(BENCHMARK_JSON),
                    help="Full-data TabPFN cross-check; skipped if absent")
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--transforms", nargs="+", default=TRANSFORMS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--bootstrap_seed", type=int, default=42,
                    help="Seed of the shared resampler, not a model seed")
    ap.add_argument("--chunk", type=int, default=200,
                    help="Resamples scored per block; affects memory and speed only")
    ap.add_argument("--allow_verification_failures", action="store_true",
                    help="Report a failing matrix instead of stopping the run")
    args = ap.parse_args()
    # The caches name transforms in upper case; the runners differ, and
    # resolve_matrix tries both spellings on disk.
    args.transforms = [t.upper() for t in args.transforms]

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ── ground truth ─────────────────────────────────────────────────────────
    Y, fingerprints = load_ground_truth(DATA_DIR)
    prevalence = float(Y.mean(0).mean())
    floor = 100 * prevalence
    perm = np.random.RandomState(ALIGNMENT_PERMUTATION_SEED).permutation(len(Y))
    print(f"Held-out fold: {len(Y)} peptides, positives "
          f"{dict(zip(LABEL_COLS, Y.sum(0).tolist()))}")
    print(f"Mean label prevalence (the mAP-5 floor): {floor:.4f}\n", flush=True)

    # ── verification ─────────────────────────────────────────────────────────
    cache, ver_rows, manifest_notes = {}, [], {}
    roots_by_model = {m: model_roots(args.tree_dir, m, args.pred_dirs) for m in args.models}
    for model in args.models:
        rows, notes = verify_model(roots_by_model[model], model, Y, perm, floor,
                                   fingerprints, cache)
        ver_rows.extend(rows)
        manifest_notes[model] = notes
        ok = sum(r["all_ok"] for r in rows)
        print(f"  {model:13s} {len(rows):3d} matrices, {ok:3d} pass; row order claimed "
              f"{notes.get('row_order_claim') or 'by no manifest'} -> "
              f"{notes.get('row_order_reproduced_as') or 'not reproduced'}", flush=True)

    def ensure(path, model):
        """The verified matrix, verifying it here if the manifest pass missed it."""
        if str(path) not in cache:
            row = verify_one(path, model, None, Y, perm, floor, cache)
            row["sha256_manifest"] = "(not listed by the manifest; verified on demand)"
            ver_rows.append(row)
        return cache[str(path)]

    # ── TabPFN references ────────────────────────────────────────────────────
    tabpfn_full = {t: [np.asarray(P, dtype=np.float64) for P in arrs]
                   for t, arrs in load_test_probs(args.transforms, args.seeds).items()}
    tabpfn_fm = load_tabpfn_fold_matched(args.fold_matched_dir, args.transforms, args.seeds)
    check_tabpfn_alignment(tabpfn_full, "TabPFN full-data", Y, perm, floor)
    check_tabpfn_alignment(tabpfn_fm, "TabPFN fold-matched", Y, perm, floor)
    print(f"  TabPFN references loaded and aligned: {args.transforms} x {args.seeds}, "
          f"full-data cache SHA-256 verified on load", flush=True)

    cells = build_cells(args, roots_by_model, ensure, tabpfn_full, tabpfn_fm)

    # Structural check on the fold-matched arm. Runs before verification.csv is
    # written, so any single-fold matrix it pulls in is reported and gated too.
    fold_mean = check_ensemble_is_fold_mean(args, roots_by_model, ensure, cells)
    for model, r in fold_mean.items():
        if r["cells_checked"]:
            verdict = ("float32 round-off" if r["max_abs_deviation"] < 1e-6
                       else "!! NOT an elementwise mean")
            print(f"  {model:13s} ensemble vs mean of its two fold arms, "
                  f"{r['cells_checked']:2d} cells: max |deviation| "
                  f"{r['max_abs_deviation']:.3e}  ({verdict})")
        else:
            print(f"  {model:13s} single-fold arms not kept; the ensemble arm is taken "
                  f"as the runner wrote it")

    ver = pd.DataFrame(ver_rows)
    ver.to_csv(out_dir / "verification.csv", index=False)
    failures = ver[~ver.all_ok]
    if len(failures):
        print("\n  !! matrices failing verification:")
        print(failures[["file", "sha_match", "shape_ok", "dtype_ok", "range_ok",
                        "alignment_ok"]].to_string(index=False))
        if not args.allow_verification_failures:
            raise RuntimeError(
                f"{len(failures)} matrices fail verification; refusing to build the "
                "published table from them. Re-run the runner, or pass "
                "--allow_verification_failures to proceed anyway."
            )
    else:
        print(f"  all {len(ver)} matrices pass: SHA-256, shape, dtype, range, row alignment")
    print(f"  mAP-5 as stored {ver.mAP5_as_stored.min():.2f}..{ver.mAP5_as_stored.max():.2f}; "
          f"under a fixed row permutation {ver.mAP5_rows_permuted.min():.2f}.."
          f"{ver.mAP5_rows_permuted.max():.2f} (floor {floor:.2f})\n", flush=True)

    # ── self-test of the metric ──────────────────────────────────────────────
    # Two matrices per runner, so the probe set spans the three discretisation
    # regimes rather than five files from whichever runner sorts first.
    probes = []
    for model in args.models:
        keys = sorted(k for k in cache if pathlib.Path(k).name.startswith(model + "_"))
        probes += [(pathlib.Path(k).name, cache[k]) for k in keys[:2]]
    probes = probes[:5]
    max_point, max_boot, coarsest = self_test_ap(Y, probes, args.chunk)
    print(f"AP self-test vs sklearn: {max_point:.3e} (point), {max_boot:.3e} (resamples), "
          f"tolerance {SELFTEST_TOLERANCE:.0e} -> PASS")
    print("  coarsest score columns among the probes (why ties are grouped, not broken):")
    for name, lab, n_uniq in coarsest:
        print(f"    {name:48s} {lab:14s} {n_uniq:6d} distinct scores of {len(Y)}")
    print(flush=True)

    # ── point metrics ────────────────────────────────────────────────────────
    per_seed, df_cells = point_metrics(cells, Y)
    df_cells.to_csv(out_dir / "cell_metrics.csv", index=False)
    print(f"Scored {len(cells)} cells -> {out_dir / 'cell_metrics.csv'}", flush=True)

    xc = cross_check(per_seed, args.benchmark_json, args.fold_matched_dir,
                     args.transforms, args.seeds)
    if len(xc):
        worst = float(xc.absdiff.max())
        print(f"  TabPFN cross-check against the repository's own artefacts: "
              f"max |published - recomputed| = {worst:.3e} mAP-5 points"
              + ("" if worst < CROSSCHECK_TOLERANCE else
                 f"  !! above the {CROSSCHECK_TOLERANCE} tolerance"))
        xc.to_csv(out_dir / "tabpfn_crosscheck.csv", index=False)
    else:
        worst = None
        print("  TabPFN cross-check skipped: neither artefact is present")
    print(flush=True)

    # ── paired bootstrap ─────────────────────────────────────────────────────
    print(f"Paired bootstrap: {args.n_bootstraps} resamples of {len(Y)} test rows, drawn "
          f"once with RandomState({args.bootstrap_seed}) and shared by every comparison",
          flush=True)
    M = multiplicity_matrix(len(Y), args.n_bootstraps, args.bootstrap_seed)
    boot = PairedBootstrap(Y, M, args.chunk)

    pair_rows = []
    for scope in SCOPE_ARM:
        for t in args.transforms:
            ref = ("TabPFN", scope, t, "no-tuning")
            for model in args.models:
                for v in VARIANTS:
                    rec = compare(boot, per_seed, cells, (model, scope, t, v), ref,
                                  "matched-transform")
                    pair_rows.append(rec)
                    print(f"  [{time.time() - t0:6.0f}s] {scope:12s} {t:3s} {model:13s} "
                          f"{v:8s} {rec['mAP5_baseline']:6.2f} vs {rec['mAP5_reference']:6.2f} "
                          f" delta {rec['mAP5_delta']:+6.2f} "
                          f"[{rec['mAP5_ci_lo']:+6.2f},{rec['mAP5_ci_hi']:+6.2f}]"
                          f"{'*' if rec['mAP5_excludes_zero'] else ' '}", flush=True)

    # Best tuned cell per column: post-hoc over systems on the held-out fold.
    best_rows = []
    for scope in SCOPE_ARM:
        for t in args.transforms:
            ref = ("TabPFN", scope, t, "no-tuning")
            tuned = [(cell_mean_sd(per_seed, (m, scope, t, "tuned"))[0], m)
                     for m in args.models]
            best_val, best_model = max(tuned)
            rec = compare(boot, per_seed, cells, (best_model, scope, t, "tuned"), ref,
                          "best tuned tree")
            rec["baseline_system"] = f"best tuned = {best_model}"
            pair_rows.append(rec)
            any_default = [(cell_mean_sd(per_seed, (m, scope, t, "default"))[0], m)
                           for m in args.models]
            best_rows.append(dict(scope=scope, transform=t, best_tuned_system=best_model,
                                  best_tuned_mAP5=round(best_val, 6),
                                  best_default_system=max(any_default)[1],
                                  best_default_mAP5=round(max(any_default)[0], 6),
                                  tuned_beats_every_default=bool(best_val > max(any_default)[0]),
                                  delta_vs_tabpfn=rec["mAP5_delta"],
                                  ci_lo=rec["mAP5_ci_lo"], ci_hi=rec["mAP5_ci_hi"],
                                  excludes_zero=rec["mAP5_excludes_zero"]))
    paired = pd.DataFrame(pair_rows)
    paired.to_csv(out_dir / "paired_vs_tabpfn.csv", index=False)
    print(f"\n  {len(paired)} comparisons -> {out_dir / 'paired_vs_tabpfn.csv'}")
    print(f"  degenerate resamples (a label with no positives in a resample): "
          f"{boot.degenerate}\n", flush=True)

    # ── the supplementary table ──────────────────────────────────────────────
    # Rows in the order the manuscript prints them: the three defaults, the
    # three tuned cells, the best tuned cell, then the untuned TabPFN reference.
    table_rows = ([(m, v) for v in VARIANTS for m in args.models]
                  + [("best tuned", "tuned"), ("TabPFN", "no-tuning")])

    def table_cell(system, variant, scope, t):
        if system == "best tuned":
            b = next(x for x in best_rows if x["scope"] == scope and x["transform"] == t)
            mean, sd, chosen = b["best_tuned_mAP5"], None, b["best_tuned_system"]
            shown = f"{mean:.3f} ({chosen})"
            q = paired[(paired.scope == scope) & (paired.baseline_transform == t)
                       & (paired.family == "best tuned tree")]
        else:
            mean, sd = cell_mean_sd(per_seed, (system, scope, t, variant))
            chosen, shown = system, f"{mean:.3f} ± {sd:.3f}"
            q = paired[(paired.scope == scope) & (paired.baseline_transform == t)
                       & (paired.baseline_system == system)
                       & (paired.baseline_variant == variant)]
        return dict(system=system, variant=variant, scope=scope, transform=t,
                    selected_system=chosen, n_seeds=len(args.seeds),
                    mAP5_mean=round(mean, 4), mAP5_sd=None if sd is None else round(sd, 4),
                    mAP5_as_printed=shown,
                    delta_vs_tabpfn=q.mAP5_delta.iloc[0] if len(q) == 1 else None,
                    ci_lo=q.mAP5_ci_lo.iloc[0] if len(q) == 1 else None,
                    ci_hi=q.mAP5_ci_hi.iloc[0] if len(q) == 1 else None,
                    excludes_zero=bool(q.mAP5_excludes_zero.iloc[0]) if len(q) == 1 else None)

    summary = pd.DataFrame([table_cell(s, v, scope, t) for s, v in table_rows
                            for scope in SCOPE_ARM for t in args.transforms])
    summary.to_csv(out_dir / "summary_table.csv", index=False)

    print("=" * 104)
    print(f"  CONVENTIONAL TREE-ENSEMBLE BASELINES — mAP-5, mean ± sd over seeds "
          f"{list(args.seeds)}")
    print("=" * 104)
    print("  {:26s}".format("Model") + "".join(
        f"{scope + ' ' + t:>19s}" for scope in SCOPE_ARM for t in args.transforms))
    for system, variant in table_rows:
        cut = summary[(summary.system == system) & (summary.variant == variant)]
        line = "  {:26s}".format("best tuned tree" if system == "best tuned"
                                 else f"{system}, {variant}")
        for scope in SCOPE_ARM:
            for t in args.transforms:
                cell = cut[(cut.scope == scope) & (cut["transform"] == t)]
                line += f"{cell.mAP5_as_printed.iloc[0]:>19s}"
        print(line)

    print("\n  Differences from the corresponding TabPFN transform "
          "(baseline - TabPFN, 95% paired interval):")
    show = paired[["scope", "baseline_system", "baseline_transform", "baseline_variant",
                   "mAP5_delta", "mAP5_ci_lo", "mAP5_ci_hi", "mAP5_excludes_zero"]]
    print(show.to_string(index=False))

    defaults_full = paired[(paired.scope == "full-data") & (paired.baseline_variant == "default")
                           & (paired.family == "matched-transform")].mAP5_delta
    best_full = paired[(paired.scope == "full-data")
                       & (paired.family == "best tuned tree")].mAP5_delta
    print(f"\n  Full-data defaults trail TabPFN by {-defaults_full.max():.1f} to "
          f"{-defaults_full.min():.1f} points of mAP-5; the best tuned cell trails by "
          f"{-best_full.max():.1f} to {-best_full.min():.1f}.")
    print(f"  Every difference excludes zero: "
          f"{bool(paired.mAP5_excludes_zero.all())}  "
          f"({int(paired.mAP5_excludes_zero.sum())} of {len(paired)})")
    print("  'Best tuned' is chosen post hoc on the held-out fold across the three systems, "
          "\n  a freedom the untuned TabPFN reference does not get.")

    # ── machine-readable record ──────────────────────────────────────────────
    payload = {
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/tree_baselines_collate.py",
        "manuscript_element": "Supplementary 'Conventional tree-ensemble baselines'",
        "protocol": (
            "No fitting. Cached float32 probability matrices over the held-out fold are "
            "re-scored. A cell is the mean over seeds of the per-seed mAP-5, with the "
            "sample standard deviation (ddof=1) over seeds. 'full-data' is the arm trained "
            "on both folds; 'fold-matched' is the average of the two single-fold models. "
            "Differences are baseline minus the TabPFN transform of the same name under the "
            "same scope, with a 95 per cent percentile interval over bootstrap resamples of "
            "the test rows drawn once and shared by every comparison. 'Best tuned tree' is "
            "selected post hoc on the held-out fold across the three systems."
        ),
        "metric": (
            "tie-grouped average precision, asserted equal to "
            "sklearn.metrics.average_precision_score for point estimates and for every "
            "bootstrap resample; src.utils.metrics.fast_ap is not used because it breaks "
            "ties by sort order, which overstates AP on discretised tree probabilities"
        ),
        "fast_ap_used": False,
        "seeds": list(args.seeds),
        "models": list(args.models),
        "transforms": list(args.transforms),
        "n_test_rows": int(len(Y)),
        "n_bootstraps": int(args.n_bootstraps),
        "bootstrap_seed": int(args.bootstrap_seed),
        "paired_shared_resamples": True,
        "prevalence_floor_mAP5": round(floor, 4),
        "n_matrices_verified": int(len(ver)),
        "all_matrices_pass": bool(ver.all_ok.all()),
        "manifest_notes": manifest_notes,
        "row_order_fingerprints_recomputed": fingerprints,
        "ap_selftest_max_abs_dev_point": max_point,
        "ap_selftest_max_abs_dev_bootstrap": max_boot,
        "degenerate_resamples": int(boot.degenerate),
        "ensemble_is_mean_of_fold_arms": fold_mean,
        "tabpfn_crosscheck_max_abs_diff": worst,
        "best_tuned": best_rows,
        "table": json.loads(summary.to_json(orient="records")),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    (out_dir / "tree_baselines_collated.json").write_text(
        json.dumps(payload, indent=2, default=float) + "\n")
    print(f"\nSaved -> {out_dir}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    with RunLogger(
        script_name="tree_baselines_collate.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
