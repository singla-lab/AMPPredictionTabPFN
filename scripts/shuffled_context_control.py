"""
Shuffled in-context label control: is the forward pass conditioning on the
labelled evidence in its context, or only on the features?

This ablates the INFORMATION in the TabPFN in-context set rather than the
weights. The labels of the 65,870 in-context rows are permuted across peptides
while the features, the split and the test rows are left untouched. If the
forward pass genuinely conditions on the labelled evidence, test performance
must collapse toward the prevalence floor, which is the expected average
precision of a ranker that ignores its input.

Backs the supplementary section "Where the accuracy comes from", the
"Shuffled in-context labels" row of the controls table (archived result:
15.56 (0.29) mAP-5 for BR and 10.53 (0.20) for LP against a prevalence floor of
11.84), and the Discussion paragraph that reads those numbers together with the
random-weight control.

Two arms, computed and reported separately and NEVER pooled:

  arm1_rowwise (PRIMARY, the arm the manuscript reports) — one permutation pi of
      the 65,870 context row indices per seed, applied to ALL five label
      columns: Y_ctx[pi]. Preserves each label's marginal prevalence and the
      joint co-occurrence structure of the label vector, so the Label-Powerset
      class distribution is preserved exactly; destroys only the
      feature-to-label association.
  arm2_colwise (SECONDARY) — an independent permutation per label column, which
      additionally destroys co-occurrence, including the deterministic
      Antimicrobial = OR(other four) relation. The arm1-to-arm2 gap is what is
      attributable to label structure.

Protocol, copied from scripts/evaluate.py, the script that produced the paper's
headline numbers: fit on fold1+fold2 concatenated as the context, predict_proba
on the full test set in chunks, BinaryRelevance / LabelPowerset with
n_estimators=16, seed=<run seed>, ignore_pretraining_limits=True. Only Phase 2
(final full-data fit) and Phase 3 (chunked test inference) are reproduced; Phase
1 (5-fold out-of-fold predictions) is not needed, because every metric reported
here is threshold-free. The unshuffled comparator is NOT refitted: it is read
from the canonical prediction cache under data/preds_prob/, whose SHA-256
fingerprints and row counts the `verify` stage checks against MANIFEST.json
before any comparison is made.

Caveats that matter for reading the numbers
-------------------------------------------
1. Three permutation draws per arm, perfectly confounded with the three TabPFN
   seeds: nothing here carries permutation-level error bars. That applies to the
   small arm1-vs-arm2 deltas and equally to the floor-to-real headroom
   fractions. Mitigating but not a substitute: the six BR draws across the two
   arms all land between +0.033 and +0.041 mAP-5 above the floor.
2. The prevalence floor is a label-free AND feature-blind null, while the
   shuffled-context model is label-free but still feature-aware: it sees all 330
   descriptors of every context and test row. The stricter reference is what a
   feature-aware, label-free ranker reaches, for instance ranking the test set
   by a single raw descriptor with the sign fixed without consulting the test
   labels. That reference is NOT computed here, and arm 1's residual above the
   prevalence floor should be read with it in mind.
3. An arm can land BELOW the floor, and LP does: average precision under a
   label's prevalence is attainable by a mildly anti-correlated ranker. The
   negative headroom fraction reported for LP is that, not a failed run.

Reads  data/final/final_fold{1,2} and final_test (Parquet is read transparently
       where the CSV is absent, see src/data/loader.py); data/preds_prob/ with
       its MANIFEST.json; results/benchmark_all_seeds.json for the archived
       per-seed mAP-5 (optional, see --archived_json).

Writes, all under results/analysis_v2/shuffled_context/: comparator_verification
       .json (verify); preds/<model>_<arm>_seed<seed>.npy with a .json sidecar,
       and preds/perm_<arm>_seed<seed>.npz holding the permutations verbatim
       (fit); shuffled_context_metrics.csv, paired_deltas.csv and
       shuffled_context_summary.json (analyze).

Usage:
    python scripts/shuffled_context_control.py --stage verify
    python scripts/shuffled_context_control.py --stage fit --arm rowwise --device cuda:0
    python scripts/shuffled_context_control.py --stage fit --arm colwise --device cuda:0
    python scripts/shuffled_context_control.py --stage analyze
    python scripts/shuffled_context_control.py --stage analyze --arm rowwise --n_bootstraps 5000
"""
import argparse
import csv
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
from src.data.preds_cache import (
    ANALYSIS_LABELS,
    SEEDS,
    label_indices,
    load_labels,
    load_run,
)
# The array fingerprint is recomputed with the cache's own hash function rather
# than a copy of it, so a change to the cache convention cannot silently
# desynchronise this check from src/data/preds_cache.py.
from src.data.preds_cache import _probs_hash as probs_hash
from src.utils import RunLogger
from src.utils.metrics import compute_ap, compute_paired_bootstrap_delta, fast_ap

DATA_DIR = REPO_ROOT / "data" / "final"
CANON_PREDS = REPO_ROOT / "data" / "preds_prob"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "shuffled_context"
PREDS_DIR = OUT_DIR / "preds"

MODELS = ["BR", "LP"]
ARMS = ["rowwise", "colwise"]
ARM_OF = {"rowwise": "arm1_rowwise", "colwise": "arm2_colwise"}

# Permutation seeds are derived from the run seed so that the label permutation
# is independent of (and cannot collide with) the model seed, and so that the
# two arms never share a permutation. Recorded verbatim in the summary JSON.
PERM_SEED_BASE = {"rowwise": 1_000_000, "colwise": 2_000_000}

# Archived per-seed mAP-5 of the unshuffled runs, used only as the harness
# cross-check target for the `verify` stage. Read from
# results/benchmark_all_seeds.json when that file is present (see
# --archived_json); these constants are the fallback for a checkout that has the
# prediction cache but not the collated benchmark, and are the same values to
# 4 d.p., as printed in the supplementary per-seed benchmark table.
ARCHIVED_MAP5_FALLBACK = {
    ("BR", 42): 0.7693, ("BR", 1665): 0.7690, ("BR", 8914): 0.7720,
    ("LP", 42): 0.7805, ("LP", 1665): 0.7760, ("LP", 8914): 0.7774,
}
DEFAULT_ARCHIVED_JSON = REPO_ROOT / "results" / "benchmark_all_seeds.json"


# ── small helpers ─────────────────────────────────────────────────────────────
def _now():
    return datetime.datetime.now().isoformat()


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_perm(perm: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(perm, dtype=np.int64).tobytes())
    return h.hexdigest()


def _free_memory(*objs):
    for obj in objs:
        del obj
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _mean_sd(vals):
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


def _basenames_only(meta: dict) -> dict:
    """Sidecars written elsewhere can carry absolute paths; keep the file name."""
    return {k: (pathlib.Path(v).name if isinstance(v, str) and v.startswith("/") else v)
            for k, v in meta.items()}


def resolve_arms(arm: str):
    """--arm is a selector, never a pooling instruction: results stay separate."""
    return list(ARMS) if arm == "both" else [arm]


def load_archived_map5(path, seeds):
    """
    Archived per-seed mAP-5 for the unshuffled BR / LP runs.

    Prefers results/benchmark_all_seeds.json, written by scripts/evaluate.py and
    regenerable without a GPU by scripts/collate_benchmark.py, because that is
    full precision and is an artefact of this repository. Falls back to
    ARCHIVED_MAP5_FALLBACK, the same values at the 4 d.p. the supplementary
    per-seed table prints, when the file is absent.

    Returns (mapping {(model, seed): mAP5}, source string).
    """
    path = pathlib.Path(path)
    if path.exists():
        payload = json.loads(path.read_text())
        results = payload.get("results", payload)
        out = {}
        for model in MODELS:
            for seed in seeds:
                try:
                    out[(model, seed)] = float(results[model][str(seed)]["macro_ap"])
                except (KeyError, TypeError, ValueError):
                    pass
        if len(out) == len(MODELS) * len(seeds):
            try:
                shown = str(path.relative_to(REPO_ROOT))
            except ValueError:
                shown = path.name
            return out, shown
        print(f"[warn] {path} does not carry macro_ap for every (model, seed); "
              f"falling back to the 4 d.p. published values", flush=True)
    missing = [(m, s) for m in MODELS for s in seeds
               if (m, s) not in ARCHIVED_MAP5_FALLBACK]
    if missing:
        raise SystemExit(
            f"No archived mAP-5 available for {missing}. Pass --archived_json "
            f"pointing at a benchmark_all_seeds.json that covers these seeds, or "
            f"restrict --seeds to {sorted({s for _, s in ARCHIVED_MAP5_FALLBACK})}."
        )
    return (
        {(m, s): ARCHIVED_MAP5_FALLBACK[(m, s)] for m in MODELS for s in seeds},
        "published supplementary per-seed benchmark table (4 d.p.)",
    )


def load_train_test():
    """
    fold1 + fold2 concatenated as the in-context set, plus the held-out test set.

    Identical in order and content to scripts/evaluate.py:load_train_test and to
    src.data.preds_cache.load_labels, so the labels here are row-aligned with the
    cached probabilities.
    """
    X1, Y1, feat = load_dataset(str(DATA_DIR / "final_fold1.csv"))
    X2, Y2, _ = load_dataset(str(DATA_DIR / "final_fold2.csv"), feature_cols=feat)
    X_te, Y_te, _ = load_dataset(str(DATA_DIR / "final_test.csv"), feature_cols=feat)
    X_tr = np.concatenate([X1, X2], axis=0)
    Y_tr = np.concatenate([Y1, Y2], axis=0)
    _free_memory(X1, X2, Y1, Y2)
    return X_tr, Y_tr, X_te, Y_te, feat


# ── the permutation itself ────────────────────────────────────────────────────
def make_permutations(arm: str, seed: int, n_rows: int, n_labels: int):
    """
    Return (permutation seed, list of permutation arrays).

    rowwise: one permutation, applied to every label column.
    colwise: one independent permutation per label column, drawn sequentially
             from a single RandomState so the stream is reproducible.
    """
    perm_seed = PERM_SEED_BASE[arm] + seed
    rng = np.random.RandomState(perm_seed)
    if arm == "rowwise":
        perms = [rng.permutation(n_rows)]
    elif arm == "colwise":
        perms = [rng.permutation(n_rows) for _ in range(n_labels)]
    else:
        raise ValueError(arm)
    return perm_seed, perms


def apply_permutations(Y: np.ndarray, arm: str, perms) -> np.ndarray:
    if arm == "rowwise":
        return Y[perms[0]]
    out = np.empty_like(Y)
    for j in range(Y.shape[1]):
        out[:, j] = Y[perms[j], j]
    return out


def permute_context(Y_tr: np.ndarray, arm: str, seed: int):
    """
    Permuted context labels plus the invariants that characterise the draw.

    The shuffle is asserted to preserve marginal prevalence exactly. Everything
    else here is a PER-DRAW quantity, not an invariant of the arm, and is
    labelled as such: both the number of distinct label vectors after a
    column-wise shuffle and the fraction of rows whose label vector survives the
    shuffle move with the seed.

    `expected_unchanged_share` is reported for the row-wise arm only. For a
    uniform permutation pi, P(pi(i) lands on a row carrying i's own label vector)
    = n_v / n, so the expected share of rows with an unchanged label vector is
    sum_v p_v^2 over the distinct label vectors v. That collision probability,
    not the share of all-zero context rows (reported separately, and larger), is
    what the observed share should be compared against.
    """
    perm_seed, perms = make_permutations(arm, seed, Y_tr.shape[0], Y_tr.shape[1])
    Y_shuf = apply_permutations(Y_tr, arm, perms)

    prev_orig = Y_tr.mean(axis=0)
    prev_shuf = Y_shuf.mean(axis=0)
    assert np.allclose(prev_orig, prev_shuf), "prevalence not preserved by the shuffle"

    n = len(Y_tr)
    counts = {}
    for row in map(tuple, Y_tr):
        counts[row] = counts.get(row, 0) + 1
    p_v = np.array([c / n for c in counts.values()], dtype=np.float64)
    all_zero = tuple(0 for _ in range(Y_tr.shape[1]))

    stats = {
        "arm": ARM_OF[arm],
        "seed": int(seed),
        "perm_seed": int(perm_seed),
        "perm_sha256": [_sha256_perm(p) for p in perms],
        "context_shape": [int(v) for v in Y_tr.shape],
        "prevalence_original": [float(v) for v in prev_orig],
        "prevalence_shuffled": [float(v) for v in prev_shuf],
        "prevalence_preserved": True,
        "n_label_vectors_original": len(counts),
        "n_label_vectors_shuffled": len(set(map(tuple, Y_shuf))),
        "frac_rows_with_unchanged_label_vector": float(
            np.mean((Y_shuf == Y_tr).all(axis=1))
        ),
        "context_all_zero_share": float(counts.get(all_zero, 0) / n),
        "expected_unchanged_share": (
            float(np.sum(p_v ** 2)) if arm == "rowwise" else None
        ),
        "per_draw_not_invariant": [
            "n_label_vectors_shuffled",
            "frac_rows_with_unchanged_label_vector",
        ],
    }
    return Y_shuf, perms, stats


def summarise_permutation_report(per_draw):
    """Range and mean across draws for the two per-draw quantities, so neither
    is ever quoted as if a single seed's value held for the arm."""
    out = {}
    for arm in sorted({d["arm"] for d in per_draw}):
        rows = [d for d in per_draw if d["arm"] == arm]
        out[arm] = {"n_draws": len(rows), "seeds": [d["seed"] for d in rows]}
        for key in ("n_label_vectors_shuffled", "frac_rows_with_unchanged_label_vector"):
            vals = [d[key] for d in rows]
            out[arm][key] = {
                "per_seed": {str(d["seed"]): d[key] for d in rows},
                "min": min(vals), "max": max(vals), "mean": float(np.mean(vals)),
            }
        out[arm]["context_all_zero_share"] = rows[0]["context_all_zero_share"]
        out[arm]["expected_unchanged_share"] = rows[0]["expected_unchanged_share"]
    return out


# ── metrics ───────────────────────────────────────────────────────────────────
def predict_chunked(model, X, chunk_size):
    """Identical to scripts/evaluate.py's chunked inference."""
    chunks = []
    for start in range(0, len(X), chunk_size):
        p = model.predict_proba(X[start:start + chunk_size])
        chunks.append(np.asarray(p, dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def per_label_and_macros(Y_true, probs):
    """sklearn-backed AP per label, plus mAP-5 and mAP-4 (ANALYSIS_LABELS)."""
    aps, map5 = compute_ap(Y_true, probs)
    idx4 = label_indices(ANALYSIS_LABELS)
    map4 = float(np.mean([aps[j] for j in idx4]))
    return aps, float(map5), map4


def empirical_random_ranker(Y_true, n_draws, seed):
    """
    Monte-Carlo AP of a genuinely random ranker on this test set.

    Prevalence is the asymptotic expected AP of a random ranker; at finite n_pos
    the expectation sits slightly ABOVE prevalence (the bias grows as n_pos
    shrinks, so it matters most for Antiparasitic, which has 77 test positives).
    Reporting the Monte-Carlo distribution alongside the prevalence floor is what
    lets us say whether a shuffled-context result is "at the floor" or measurably
    above it. Uses fast_ap, the same AP the bootstrap uses.
    """
    rng = np.random.RandomState(seed)
    n, L = Y_true.shape
    idx4 = label_indices(ANALYSIS_LABELS)
    per_label = np.empty((n_draws, L))
    for b in range(n_draws):
        scores = rng.rand(n, L)
        for j in range(L):
            per_label[b, j] = fast_ap(Y_true[:, j], scores[:, j])
    out = {"n_draws": int(n_draws), "seed": int(seed), "per_label": {}}
    for j in range(L):
        v = per_label[:, j]
        out["per_label"][LABEL_COLS[j]] = {
            "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "p2.5": float(np.percentile(v, 2.5)),
            "p97.5": float(np.percentile(v, 97.5)),
        }
    for name, v in (("mAP5", per_label.mean(axis=1)),
                    ("mAP4", per_label[:, idx4].mean(axis=1))):
        out[name] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                     "p2.5": float(np.percentile(v, 2.5)),
                     "p97.5": float(np.percentile(v, 97.5))}
    return out


# ── stage: verify ─────────────────────────────────────────────────────────────
def stage_verify(args):
    """
    Comparator integrity, before anything is compared against it.

    Three checks per cached run: the SHA-256 over (OOF, test) probabilities
    recomputed from the arrays must equal both the fingerprint stored inside the
    file and the one recorded in data/preds_prob/MANIFEST.json; the stored shapes
    must match the manifest's and the test rows must align with the label matrix;
    and mAP-5 recomputed from the stored probabilities must reproduce the
    archived per-seed value within --map5_tol. Exits non-zero if any fails.
    """
    t0 = time.perf_counter()
    manifest_path = CANON_PREDS / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"Prediction cache manifest not found at {manifest_path}. The cache is "
            f"not tracked in git; see docs/DATA.md for how to obtain or regenerate "
            f"data/preds_prob/."
        )
    manifest = json.loads(manifest_path.read_text())
    by_file = {e["file"]: e for e in manifest["files"]}

    _, Y_test = load_labels()
    archived, archived_source = load_archived_map5(args.archived_json, args.seeds)

    out = {
        "generated_at": _now(),
        "generated_by": "scripts/shuffled_context_control.py --stage verify",
        "canonical_cache": "data/preds_prob/ (see MANIFEST.json)",
        "manifest_tabpfn_version": manifest.get("tabpfn_version"),
        "manifest_producing_scripts": manifest.get("producing_scripts"),
        "archived_map5_source": archived_source,
        "n_test": int(len(Y_test)),
        "runs": [],
        "all_sha_ok": True,
        "all_shapes_ok": True,
        "all_map5_reproduced": True,
    }
    tol = float(args.map5_tol)

    for model in MODELS:
        s = model.lower()
        for seed in args.seeds:
            rel = f"{s}/{s}_seed{seed}.npy"
            path = CANON_PREDS / rel
            entry = by_file[rel]
            # Read the raw payload rather than going through load_run, because a
            # mismatch here must be REPORTED in full (load_run raises), and the
            # fingerprint stored inside the file is needed for the comparison.
            payload = np.load(path, allow_pickle=True).item()
            oof = np.asarray(payload["train_oof_probs"], dtype=np.float32)
            test = np.asarray(payload["test_probs"], dtype=np.float32)
            sha_in_file = payload.get("sha256")
            sha_recomputed = probs_hash(oof, test)

            aps, map5, map4 = per_label_and_macros(Y_test, test)
            diff = map5 - archived[(model, seed)]
            ok_sha = (sha_recomputed == sha_in_file == entry["sha256_stored"])
            ok_shape = (
                list(test.shape) == list(entry["test_probs_shape"])
                and list(oof.shape) == list(entry["train_oof_probs_shape"])
                and test.shape[0] == len(Y_test)
            )
            ok_map = abs(diff) <= tol
            out["all_sha_ok"] &= bool(ok_sha)
            out["all_shapes_ok"] &= bool(ok_shape)
            out["all_map5_reproduced"] &= bool(ok_map)
            out["runs"].append({
                "model": model, "seed": seed, "file": rel,
                "file_sha256": _sha256_file(path),
                "array_sha256_in_file": sha_in_file,
                "array_sha256_recomputed": sha_recomputed,
                "array_sha256_in_manifest": entry["sha256_stored"],
                "sha256_match": bool(ok_sha),
                "test_probs_shape": list(test.shape),
                "manifest_test_probs_shape": entry["test_probs_shape"],
                "manifest_train_oof_probs_shape": entry["train_oof_probs_shape"],
                "rows_aligned_with_labels": bool(test.shape[0] == len(Y_test)),
                "shapes_match": bool(ok_shape),
                "manifest_producing_script": entry.get("producing_script"),
                "manifest_oof_scheme": entry.get("oof_scheme"),
                "per_label_ap": {LABEL_COLS[j]: float(aps[j]) for j in range(len(aps))},
                "map5_recomputed": map5,
                "map4_recomputed": map4,
                "map5_archived": archived[(model, seed)],
                "map5_abs_diff": abs(diff),
                "map5_reproduced_within_tol": bool(ok_map),
                "tolerance": tol,
            })
            _free_memory(payload, oof, test)

    for model in MODELS:
        vals = [r["map5_recomputed"] for r in out["runs"] if r["model"] == model]
        out[f"map5_mean_{model}"] = float(np.mean(vals))

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "comparator_verification.json").write_text(json.dumps(out, indent=2))
    for r in out["runs"]:
        print(f"{r['model']} seed={r['seed']}  mAP-5 recomputed={r['map5_recomputed']:.4f}"
              f"  archived={r['map5_archived']:.4f}  |diff|={r['map5_abs_diff']:.6f}"
              f"  sha_ok={r['sha256_match']}  shapes_ok={r['shapes_match']}", flush=True)
    print(f"all_sha_ok={out['all_sha_ok']}  all_shapes_ok={out['all_shapes_ok']}  "
          f"all_map5_reproduced={out['all_map5_reproduced']}")
    print(f"\nSaved → {OUT_DIR / 'comparator_verification.json'}")
    if not (out["all_sha_ok"] and out["all_shapes_ok"] and out["all_map5_reproduced"]):
        print("COMPARATOR VERIFICATION FAILED — stopping.", file=sys.stderr)
        sys.exit(2)
    return out


# ── stage: fit ────────────────────────────────────────────────────────────────
def stage_fit(args):
    """
    The GPU stage: one fit per (arm, model, seed) on the permuted context.

    Each run writes its probabilities and a sidecar JSON holding the permutation
    seed and fingerprints, the context invariants, and the library versions. The
    sidecar is written AFTER the array, so the analyze stage can require both and
    never read a run that is still in flight.
    """
    from src.models import BinaryRelevance, LabelPowerset
    import tabpfn

    model_cls = {"BR": BinaryRelevance, "LP": LabelPowerset}
    PREDS_DIR.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    X_tr, Y_tr, X_te, Y_te, feat = load_train_test()
    print(f"[data] context {X_tr.shape}  test {X_te.shape}  n_features={len(feat)}  "
          f"({time.perf_counter() - t_load:.1f}s)", flush=True)

    for arm in resolve_arms(args.arm):
        for seed in args.seeds:
            Y_shuf, perms, stats = permute_context(Y_tr, arm, seed)
            perm_path = PREDS_DIR / f"perm_{arm}_seed{seed}.npz"
            np.savez_compressed(
                perm_path, **{f"perm{i}": p for i, p in enumerate(perms)}
            )
            print(f"[perm] {ARM_OF[arm]} seed={seed} perm_seed={stats['perm_seed']}  "
                  f"label vectors {stats['n_label_vectors_original']} → "
                  f"{stats['n_label_vectors_shuffled']}  unchanged rows "
                  f"{stats['frac_rows_with_unchanged_label_vector']:.6f}", flush=True)

            for model in args.models:
                tag = f"{model.lower()}_{arm}_seed{seed}"
                out_npy = PREDS_DIR / f"{tag}.npy"
                out_json = PREDS_DIR / f"{tag}.json"
                if out_npy.exists() and not args.overwrite:
                    print(f"[skip] {tag} exists", flush=True)
                    continue

                kwargs = {
                    "n_estimators": args.n_estimators,
                    "seed": seed,
                    "device": args.device,
                    "ignore_pretraining_limits": True,
                }
                print(f"[fit ] {tag}  {model_cls[model].__name__}({kwargs})", flush=True)
                t_fit = time.perf_counter()
                m = model_cls[model](**kwargs)
                m.fit(X_tr, Y_shuf)
                fit_s = time.perf_counter() - t_fit

                t_inf = time.perf_counter()
                probs = predict_chunked(m, X_te, args.chunk_size)
                inf_s = time.perf_counter() - t_inf

                n_lp_classes = (
                    int(len(getattr(m, "class_to_id_", {}))) if model == "LP" else None
                )
                _free_memory(m)

                np.save(out_npy, np.asarray(probs, dtype=np.float32))
                aps, map5, map4 = per_label_and_macros(Y_te, probs)
                meta = {
                    **stats,
                    "model": model,
                    "model_kwargs": kwargs,
                    "perm_file": perm_path.name,
                    "tabpfn_version": tabpfn.__version__,
                    "numpy_version": np.__version__,
                    "python_version": platform.python_version(),
                    "chunk_size": args.chunk_size,
                    "test_shape": list(X_te.shape),
                    "n_lp_powerset_classes_fitted": n_lp_classes,
                    "fit_s": round(fit_s, 2), "infer_s": round(inf_s, 2),
                    "probs_file": out_npy.name,
                    "probs_sha256": _sha256_file(out_npy),
                    "per_label_ap": {LABEL_COLS[j]: float(aps[j])
                                     for j in range(len(aps))},
                    "map5": map5, "map4": map4,
                    "finished_at": _now(),
                }
                out_json.write_text(json.dumps(meta, indent=2))
                print(f"[done] {tag}  mAP-5={map5:.4f}  mAP-4={map4:.4f}  "
                      f"fit={fit_s:.0f}s infer={inf_s:.0f}s", flush=True)
                _free_memory(probs)

            _free_memory(Y_shuf, perms)

    print(f"\nSaved → {PREDS_DIR}")


# ── stage: analyze ────────────────────────────────────────────────────────────
def stage_analyze(args):
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Y_tr, Y_te = load_labels()
    n_labels = Y_te.shape[1]
    idx4 = label_indices(ANALYSIS_LABELS)
    arms = resolve_arms(args.arm)

    # ---- floors ----------------------------------------------------------
    prev_test = Y_te.mean(axis=0)
    prev_ctx = Y_tr.mean(axis=0)
    floor = {
        "per_label": {LABEL_COLS[j]: float(prev_test[j]) for j in range(n_labels)},
        "map5_floor": float(np.mean(prev_test)),
        "map4_floor": float(np.mean(prev_test[idx4])),
        "context_prevalence": {
            LABEL_COLS[j]: float(prev_ctx[j]) for j in range(n_labels)
        },
        "n_test": int(len(Y_te)), "n_context": int(len(Y_tr)),
        "n_pos_test": {LABEL_COLS[j]: int(Y_te[:, j].sum()) for j in range(n_labels)},
        "note": ("The prevalence floor is label-free AND feature-blind; the "
                 "shuffled-context model remains feature-aware. See the module "
                 "docstring, caveat 2."),
    }
    t_rr = time.perf_counter()
    rand_ranker = empirical_random_ranker(Y_te, args.n_random_draws,
                                          args.random_ranker_seed)
    rand_ranker["elapsed_s"] = round(time.perf_counter() - t_rr, 1)
    floor["empirical_random_ranker"] = rand_ranker

    # ---- context permutation report, recomputed without a GPU ------------
    # The permutations are a deterministic function of (arm, seed), so the
    # invariants and the per-draw quantities are reproduced here from the seed
    # rule alone rather than trusted from the sidecars.
    per_draw = [permute_context(Y_tr, arm, seed)[2]
                for arm in arms for seed in args.seeds]
    perm_report = summarise_permutation_report(per_draw)

    # ---- predictions -----------------------------------------------------
    real = {m: [load_run(m, seed)["test_probs"] for seed in args.seeds]
            for m in MODELS}
    shuf, sidecars = {}, []
    for arm in arms:
        for model in MODELS:
            arrs, ok = [], True
            for seed in args.seeds:
                p = PREDS_DIR / f"{model.lower()}_{arm}_seed{seed}.npy"
                if not (p.exists() and p.with_suffix(".json").exists()):
                    ok = False
                    break
                arr = np.load(p).astype(np.float32)
                if arr.shape[0] != len(Y_te):
                    raise SystemExit(
                        f"{p.name} has {arr.shape[0]} rows but the test label matrix "
                        f"has {len(Y_te)}; the predictions are not row-aligned."
                    )
                arrs.append(arr)
                sidecars.append(
                    _basenames_only(json.loads(p.with_suffix(".json").read_text()))
                )
            if ok:
                shuf[(model, arm)] = arrs
            else:
                print(f"[warn] missing predictions for {model}/{arm}; skipped",
                      flush=True)

    # ---- tidy rows -------------------------------------------------------
    rows = []

    def add(arm_key, transform, model, seed, metric, value, note=""):
        rows.append({"arm": arm_key, "transform": transform, "model": model,
                     "seed": seed, "metric": metric, "value": value, "note": note})

    for j in range(n_labels):
        add("floor", "test_prevalence", "none", "n/a", f"AP_{LABEL_COLS[j]}",
            float(prev_test[j]), "expected AP of a random ranker = label prevalence")
    add("floor", "test_prevalence", "none", "n/a", "mAP5", floor["map5_floor"],
        "mean test prevalence over 5 labels")
    add("floor", "test_prevalence", "none", "n/a", "mAP4", floor["map4_floor"],
        "mean test prevalence over the 4 activities")
    rr_note = (f"Monte-Carlo random ranker, {rand_ranker['n_draws']} draws, "
               f"RandomState({rand_ranker['seed']}); finite-n_pos AP sits "
               f"slightly above prevalence")
    for j in range(n_labels):
        d = rand_ranker["per_label"][LABEL_COLS[j]]
        add("floor", "random_ranker_mc", "none", "mean", f"AP_{LABEL_COLS[j]}",
            d["mean"], rr_note)
        add("floor", "random_ranker_mc", "none", "p97.5", f"AP_{LABEL_COLS[j]}",
            d["p97.5"], rr_note)
    for metric in ("mAP5", "mAP4"):
        add("floor", "random_ranker_mc", "none", "mean", metric,
            rand_ranker[metric]["mean"], rr_note)
        add("floor", "random_ranker_mc", "none", "p97.5", metric,
            rand_ranker[metric]["p97.5"], rr_note)

    summary = {}   # (arm_key, model) -> {metric: {per_seed, mean, sd}}

    def record(arm_key, transform, model, probs_list, note):
        per_metric = {}
        for seed, probs in zip(args.seeds, probs_list):
            aps, map5, map4 = per_label_and_macros(Y_te, probs)
            vals = {f"AP_{LABEL_COLS[j]}": float(aps[j]) for j in range(n_labels)}
            vals["mAP5"], vals["mAP4"] = map5, map4
            for metric, v in vals.items():
                per_metric.setdefault(metric, {})[seed] = v
                add(arm_key, transform, model, str(seed), metric, v, note)
        for metric, d in per_metric.items():
            m, sd = _mean_sd([d[s] for s in args.seeds])
            add(arm_key, transform, model, "mean", metric, m, note)
            add(arm_key, transform, model, "sd", metric, sd, note)
        # Keyed on (arm, model): arm 1 and arm 2 are never pooled anywhere.
        summary[(arm_key, model)] = {
            metric: {"per_seed": {str(k): v for k, v in d.items()},
                     "mean": _mean_sd([d[s] for s in args.seeds])[0],
                     "sd": _mean_sd([d[s] for s in args.seeds])[1]}
            for metric, d in per_metric.items()
        }

    for model in MODELS:
        record("real", "none", model, real[model],
               "canonical stored predictions, data/preds_prob (unshuffled context)")
    for arm in arms:
        for model in MODELS:
            if (model, arm) in shuf:
                record(ARM_OF[arm], arm, model, shuf[(model, arm)],
                       "shuffled in-context labels; test labels untouched")

    # ---- position between floor and real ---------------------------------
    positions = {}
    for arm in arms:
        for model in MODELS:
            key = (ARM_OF[arm], model)
            if key not in summary:
                continue
            for metric in [f"AP_{c}" for c in LABEL_COLS] + ["mAP5", "mAP4"]:
                if metric == "mAP5":
                    fl, rr = floor["map5_floor"], rand_ranker["mAP5"]
                elif metric == "mAP4":
                    fl, rr = floor["map4_floor"], rand_ranker["mAP4"]
                else:
                    fl = float(prev_test[LABEL_COLS.index(metric[3:])])
                    rr = rand_ranker["per_label"][metric[3:]]
                sh = summary[key][metric]["mean"]
                re_ = summary[("real", model)][metric]["mean"]
                denom = re_ - fl
                frac = float((sh - fl) / denom) if abs(denom) > 1e-12 else float("nan")
                positions[f"{ARM_OF[arm]}|{model}|{metric}"] = {
                    "floor": fl, "shuffled_mean": sh, "real_mean": re_,
                    "shuffled_minus_floor": float(sh - fl),
                    "real_minus_floor": float(denom),
                    "fraction_of_real_headroom_retained": frac,
                    "random_ranker_mc_mean": rr["mean"],
                    "random_ranker_mc_p97.5": rr["p97.5"],
                    "shuffled_above_random_ranker_p97.5": bool(sh > rr["p97.5"]),
                }
                add(ARM_OF[arm], arm, model, "mean", f"headroom_fraction_{metric}",
                    frac, "(shuffled_mean - floor) / (real_mean - floor); no "
                          "permutation-level error bar, see docstring caveat 1")

    # ---- diagnostics on the shuffled predictions -------------------------
    # An above-floor shuffled result needs characterising rather than explaining
    # away: is the shuffled model's output flat (a constant ranker whose AP is
    # floor-like by construction) or structured, and does whatever structure it
    # has agree with the real model's ranking?
    from scipy.stats import spearmanr
    diagnostics = {}
    for arm in arms:
        for model in MODELS:
            if (model, arm) not in shuf:
                continue
            for seed, p_sh, p_re in zip(args.seeds, shuf[(model, arm)], real[model]):
                for j in range(n_labels):
                    diagnostics[f"{ARM_OF[arm]}|{model}|{seed}|{LABEL_COLS[j]}"] = {
                        "shuffled_prob_mean": float(p_sh[:, j].mean()),
                        "shuffled_prob_sd": float(p_sh[:, j].std()),
                        "shuffled_prob_min": float(p_sh[:, j].min()),
                        "shuffled_prob_max": float(p_sh[:, j].max()),
                        "context_prevalence": floor["context_prevalence"][LABEL_COLS[j]],
                        "real_prob_sd": float(p_re[:, j].std()),
                        "spearman_rho_shuffled_vs_real": float(
                            spearmanr(p_sh[:, j], p_re[:, j]).statistic
                        ),
                    }

    # ---- cross-seed rank agreement among the shuffled runs ---------------
    # Decisive for interpreting any above-floor shuffled result. The three seeds
    # use three DIFFERENT permutations (and three different model seeds). If the
    # residual ranking came from chance feature-label association inside one
    # particular permutation, the three runs would be mutually rank-uncorrelated.
    # If they agree, the residual is a label-independent, feature-driven
    # component of the model's output. The cell-level range is summarised below
    # so the figure quoted is the range over ALL cells, not over a subset.
    cross_seed = {}
    for arm in arms:
        for model in MODELS:
            if (model, arm) not in shuf:
                continue
            arrs = shuf[(model, arm)]
            pairs = [(a, b) for a in range(len(args.seeds))
                     for b in range(a + 1, len(args.seeds))]
            for j in range(n_labels):
                rhos = [float(spearmanr(arrs[a][:, j], arrs[b][:, j]).statistic)
                        for a, b in pairs]
                cross_seed[f"{ARM_OF[arm]}|{model}|{LABEL_COLS[j]}"] = {
                    "pairwise_spearman_rho": rhos,
                    "mean_pairwise_rho": float(np.mean(rhos)),
                    "seed_pairs": [f"{args.seeds[a]}-{args.seeds[b]}"
                                   for a, b in pairs],
                }
    cross_seed_summary = None
    if cross_seed:
        means = {k: v["mean_pairwise_rho"] for k, v in cross_seed.items()}
        lo_k = min(means, key=means.get)
        hi_k = max(means, key=means.get)
        cross_seed_summary = {
            "n_cells": len(means),
            "cells_are": "(arm, model, label)",
            "min_cell": lo_k, "min_mean_pairwise_rho": means[lo_k],
            "max_cell": hi_k, "max_mean_pairwise_rho": means[hi_k],
            "n_cells_positive": int(sum(v > 0 for v in means.values())),
            "all_cells_positive": bool(all(v > 0 for v in means.values())),
            "note": ("Range is over every cell computed. Quoting a range that "
                     "omits the extreme cells understates it."),
        }

    # ---- paired bootstraps ------------------------------------------------
    deltas = []
    if not args.skip_bootstrap:
        def boot(a_list, b_list, arm_key, transform, model, direction):
            specs = [("mAP5", None, None), ("mAP4", None, idx4)]
            specs += [(f"AP_{LABEL_COLS[j]}", j, None) for j in range(n_labels)]
            for metric, label_index, cols in specs:
                t_b = time.perf_counter()
                if label_index is None:
                    yt = Y_te[:, cols] if cols is not None else Y_te
                    aa = [p[:, cols] for p in a_list] if cols is not None else a_list
                    bb = [p[:, cols] for p in b_list] if cols is not None else b_list
                    d = compute_paired_bootstrap_delta(
                        yt, aa, bb, n_bootstraps=args.n_bootstraps,
                        confidence_level=0.95, seed=args.bootstrap_seed,
                    )
                else:
                    d = compute_paired_bootstrap_delta(
                        Y_te, a_list, b_list, n_bootstraps=args.n_bootstraps,
                        confidence_level=0.95, seed=args.bootstrap_seed,
                        label_index=label_index,
                    )
                deltas.append({
                    "arm": arm_key, "transform": transform, "model": model,
                    "metric": metric, "direction": direction,
                    "delta": d["delta"], "ci_lower": d["ci_lower"],
                    "ci_upper": d["ci_upper"],
                    "delta_boot_mean": d["delta_boot_mean"],
                    "pseudo_p_frac_resamples_delta_le_0": d["pseudo_p"],
                    "ci_excludes_zero": d["significant"],
                    "n_bootstraps": args.n_bootstraps, "n_test": d["n_test"],
                    "bootstrap_seed": args.bootstrap_seed,
                    "elapsed_s": round(time.perf_counter() - t_b, 1),
                })
                print(f"[boot] {arm_key} {model} {metric}: delta={d['delta']:+.4f} "
                      f"[{d['ci_lower']:+.4f}, {d['ci_upper']:+.4f}] "
                      f"({time.perf_counter() - t_b:.0f}s)", flush=True)

        for arm in arms:
            for model in MODELS:
                if (model, arm) in shuf:
                    # delta = real - shuffled, on identical resampled rows.
                    boot(shuf[(model, arm)], real[model], ARM_OF[arm], arm, model,
                         "real_minus_shuffled")

        # Arm 1 vs arm 2, same paired machinery, so the gap attributable to label
        # co-occurrence is measured rather than eyeballed from the seed means.
        # Every (model, metric) row is computed and written out; reporting only
        # the rows that go one way misrepresents the set.
        if "rowwise" in arms and "colwise" in arms:
            for model in MODELS:
                if (model, "rowwise") in shuf and (model, "colwise") in shuf:
                    boot(shuf[(model, "colwise")], shuf[(model, "rowwise")],
                         "arm1_vs_arm2", "rowwise_vs_colwise", model,
                         "rowwise_minus_colwise")

    arm_gap_rows = [d for d in deltas if d["arm"] == "arm1_vs_arm2"]
    arm_gap_summary = {
        "n_rows_computed": len(arm_gap_rows),
        "n_rows_ci_excludes_zero": sum(d["ci_excludes_zero"] for d in arm_gap_rows),
        "rows_ci_excludes_zero": [
            {k: d[k] for k in ("model", "metric", "delta", "ci_lower", "ci_upper")}
            for d in arm_gap_rows if d["ci_excludes_zero"]
        ],
        "note": ("Complete set. Rows that cut both ways are listed together; the "
                 "deltas carry no permutation-level error bar (docstring caveat 1)."),
    }

    # ---- write outputs ----------------------------------------------------
    with open(OUT_DIR / "shuffled_context_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "transform", "model", "seed",
                                           "metric", "value", "note"])
        w.writeheader()
        w.writerows(rows)

    if deltas:
        with open(OUT_DIR / "paired_deltas.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(deltas[0].keys()))
            w.writeheader()
            w.writerows(deltas)

    verify_path = OUT_DIR / "comparator_verification.json"
    result = {
        "generated_at": _now(),
        "generated_by": "scripts/shuffled_context_control.py --stage analyze",
        "experiment": "shuffled in-context label control",
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "seeds": list(args.seeds),
        "models": MODELS,
        "arms_analysed": [ARM_OF[a] for a in arms],
        "protocol": (
            "Context = fold1+fold2 (65,870 rows); test = the held-out test set. "
            "Label columns of the context are permuted across rows; features, "
            "split and test labels are untouched. Fits follow scripts/evaluate.py "
            f"Phase 2/3: n_estimators={args.n_estimators}, seed=<run seed>, "
            "ignore_pretraining_limits=True, chunked predict_proba. The "
            "unshuffled comparator is read from data/preds_prob/, not refitted. "
            "The two arms are reported separately and are never pooled."
        ),
        "arms": {
            "arm1_rowwise": "one permutation pi of the context rows per seed, "
                            "applied to all five label columns (Y_ctx[pi]); "
                            "preserves marginal prevalence and label "
                            "co-occurrence. PRIMARY arm.",
            "arm2_colwise": "independent permutation per label column; also "
                            "destroys co-occurrence, including the "
                            "Antimicrobial = OR(other four) relation.",
        },
        "permutation_seed_rule": {
            "rowwise": "np.random.RandomState(1000000 + run_seed)"
                       ".permutation(n_context_rows)",
            "colwise": "np.random.RandomState(2000000 + run_seed); one "
                       ".permutation(n_context_rows) per label column, in "
                       "column order",
        },
        "permutation_seeds": {
            a: {str(s): PERM_SEED_BASE[a] + s for s in args.seeds} for a in arms
        },
        "bootstrap": {
            "n_bootstraps": args.n_bootstraps,
            "seed": args.bootstrap_seed,
            "confidence_level": 0.95,
            "scheme": "paired; identical resampled test rows score both sides",
        },
        "random_ranker": {"n_draws": args.n_random_draws,
                          "seed": args.random_ranker_seed},
        "caveats": [
            "Three permutation draws per arm, perfectly confounded with the three "
            "TabPFN seeds: no permutation-level error bars anywhere, including on "
            "the headroom fractions.",
            "The prevalence floor is label-free and feature-blind; the "
            "shuffled-context model is label-free but feature-aware. A "
            "feature-aware label-free reference is not computed here.",
            "n_label_vectors_shuffled and frac_rows_with_unchanged_label_vector "
            "are per-draw quantities, not invariants of an arm.",
        ],
        "floor": floor,
        "context_permutation_report": {
            "per_draw": per_draw,
            "across_draws": perm_report,
            "reading_note": (
                "frac_rows_with_unchanged_label_vector is a collision rate, to be "
                "compared against expected_unchanged_share = sum_v p_v^2 over the "
                "distinct context label vectors. It is NOT the share of all-zero "
                "context rows, which is context_all_zero_share and is larger."
            ),
        },
        "comparator_verification": (
            json.loads(verify_path.read_text()) if verify_path.exists() else None
        ),
        "metrics": {f"{k[0]}|{k[1]}": v for k, v in summary.items()},
        "position_between_floor_and_real": positions,
        "shuffled_prediction_diagnostics": diagnostics,
        "cross_seed_rank_agreement": cross_seed,
        "cross_seed_rank_agreement_summary": cross_seed_summary,
        "paired_deltas": deltas,
        "arm1_vs_arm2_summary": arm_gap_summary,
        "per_run_provenance": sidecars,
        "analyze_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "shuffled_context_summary.json").write_text(
        json.dumps(result, indent=2, default=float)
    )

    # ---- report ----------------------------------------------------------
    print("\n" + "=" * 86)
    print("  SHUFFLED IN-CONTEXT LABELS — mAP-5, mean (sd) over "
          f"{len(args.seeds)} seeds")
    print("=" * 86)
    print(f"  prevalence floor : {floor['map5_floor']:.4f}      "
          f"random ranker (MC) mean {rand_ranker['mAP5']['mean']:.4f}, "
          f"p97.5 {rand_ranker['mAP5']['p97.5']:.4f}")
    for key in ["real"] + [ARM_OF[a] for a in arms]:
        for model in MODELS:
            if (key, model) not in summary:
                continue
            d = summary[(key, model)]["mAP5"]
            pos = positions.get(f"{key}|{model}|mAP5")
            tail = (f"   headroom retained "
                    f"{pos['fraction_of_real_headroom_retained']:+.4f}"
                    if pos else "")
            print(f"  {key:<14} {model:<3} {d['mean']:.4f} ({d['sd']:.4f}){tail}")
    if cross_seed_summary:
        c = cross_seed_summary
        print(f"\n  cross-seed mean pairwise Spearman rho over {c['n_cells']} "
              f"(arm, model, label) cells: {c['min_mean_pairwise_rho']:+.4f} "
              f"({c['min_cell']}) to {c['max_mean_pairwise_rho']:+.4f} "
              f"({c['max_cell']}); {c['n_cells_positive']}/{c['n_cells']} positive")
    if arm_gap_rows:
        print(f"\n  arm1 - arm2: {arm_gap_summary['n_rows_ci_excludes_zero']} of "
              f"{arm_gap_summary['n_rows_computed']} rows have an interval "
              f"excluding zero —")
        for r in arm_gap_summary["rows_ci_excludes_zero"]:
            print(f"    {r['model']:<3} {r['metric']:<20} {r['delta']:+.4f} "
                  f"[{r['ci_lower']:+.4f}, {r['ci_upper']:+.4f}]")
    for arm, rep in perm_report.items():
        u = rep["frac_rows_with_unchanged_label_vector"]
        v = rep["n_label_vectors_shuffled"]
        exp = rep["expected_unchanged_share"]
        print(f"\n  {arm}: distinct label vectors {v['min']}-{v['max']}; rows with "
              f"an unchanged label vector {u['min']:.6f}-{u['max']:.6f} "
              f"(mean {u['mean']:.6f})"
              + (f", expected sum_v p_v^2 = {exp:.6f}" if exp is not None else ""))
        print(f"    all-zero share of the context "
              f"{rep['context_all_zero_share']:.6f} is a different quantity")

    print(f"\n[write] shuffled_context_metrics.csv ({len(rows)} rows), "
          f"paired_deltas.csv ({len(deltas)} rows), shuffled_context_summary.json")
    print(f"Saved → {OUT_DIR}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--stage", choices=["verify", "fit", "analyze"], required=True)
    ap.add_argument("--arm", choices=["rowwise", "colwise", "both"], default="both",
                    help="arm1_rowwise is the primary arm and the one the "
                         "manuscript reports; arm2_colwise is the secondary "
                         "co-occurrence-breaking arm. Selecting both runs them "
                         "separately; results are never pooled across arms.")
    ap.add_argument("--device", type=str, default="auto",
                    help="TabPFN device, passed straight through to the model "
                         "('auto', 'cpu', 'cuda', 'cuda:N'). The archived runs "
                         "used a single CUDA device; CPU inference over a "
                         "65,870-row context is impractically slow.")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--n_estimators", type=int, default=16,
                    help="TabPFN ensemble members. 16 is the protocol value used "
                         "by scripts/evaluate.py; changing it departs from the "
                         "published comparator.")
    ap.add_argument("--chunk_size", type=int, default=10000,
                    help="Test-set inference chunk; 10000 matches the archived "
                         "evaluate.py run recorded in data/preds_prob/MANIFEST.json.")
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--bootstrap_seed", type=int, default=42)
    ap.add_argument("--n_random_draws", type=int, default=1000,
                    help="Monte-Carlo draws for the empirical random-ranker floor.")
    ap.add_argument("--random_ranker_seed", type=int, default=12345)
    ap.add_argument("--archived_json", type=str, default=str(DEFAULT_ARCHIVED_JSON),
                    help="benchmark_all_seeds.json holding the archived per-seed "
                         "mAP-5 of the unshuffled runs. Falls back to the "
                         "published 4 d.p. values if absent.")
    ap.add_argument("--map5_tol", type=float, default=5e-4,
                    help="Tolerance for the archived-vs-recomputed mAP-5 check; "
                         "the published values are printed to 4 d.p.")
    ap.add_argument("--skip_bootstrap", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    print(f"[shuffled-context] stage={args.stage} arm={args.arm} started {_now()}",
          flush=True)
    t = time.perf_counter()
    if args.stage == "verify":
        stage_verify(args)
    elif args.stage == "fit":
        stage_fit(args)
    else:
        stage_analyze(args)
    print(f"[shuffled-context] stage={args.stage} finished in "
          f"{time.perf_counter() - t:.1f}s", flush=True)


if __name__ == "__main__":
    with RunLogger(
        script_name="shuffled_context_control.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
