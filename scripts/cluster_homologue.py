"""
Cluster-level re-analysis of the remote-homologue margin against ESCAPE.

The identity-stratified comparison reports a paired PER-PEPTIDE margin over the
reproduced ESCAPE ensemble inside the <30%-identity band, which treats every
test peptide as an independent piece of evidence. If that band were redundant
among itself -- many near-identical peptides -- the margin would rest on fewer
independent observations than the peptide count suggests and its interval would
be too narrow. The Discussion names this as a limitation: homology is handled by
stratification on the predefined split rather than by holding out whole identity
clusters. This script measures how much it costs. It clusters each band AGAINST
ITSELF and recomputes the margin with one representative per cluster, so the
resampling unit is the cluster, not the peptide.

Entirely post-processing of cached predictions: no refitting, no GPU.

  1. Re-derives the identity bands from results/analysis_v2/homology/
     test_max_identity.csv and checks the <30% band size against the manuscript.
  2. Clusters a band's peptides among themselves with `mmseqs easy-cluster
     --min-seq-id 0.4 -c 0.5`; reports cluster count, size distribution and
     singleton fraction.
  3. Recomputes the paired margin (ours - ESCAPE) with ONE REPRESENTATIVE PER
     CLUSTER, two ways: (a) the longest covered sequence in each cluster,
     (b) averaged over --n_draws seeded random covered representatives. ESCAPE
     predictions exist only for the peptides whose structural maps its authors
     released, so representatives are drawn from the covered members only and
     the real n is the band-by-covered intersection.
  4. Repeats for the >=90% band, so the band contrast is cluster-level on both
     sides.

Metric convention follows scripts/escape_paired_compare.py: seed-averaged
probabilities, average precision per label, macro restricted to labels with at
least --min_pos positives in the band-by-covered intersection. The label set is
FROZEN per band, so per-peptide and cluster-level margins use identical labels
and are comparable. All margins are on the 0-100 scale.

Bootstrap: --n_bootstraps resamples, percentile 95% intervals, resampling units
shared across the two arms (paired) and across the five transforms within a
(band, scheme). For the cluster-level schemes the unit is the CLUSTER; under
cluster_random the representative is redrawn each iteration, so the interval
carries both cluster-sampling and representative-choice variance.

Scope and caveats.

  - The bands were defined by the -s 7.5 easy-search of
    scripts/homology_analysis.py. easy-cluster uses a cascaded clustering whose
    prefilter is less sensitive than that search, and its cluster assignment is
    less aggressive than single-linkage connected components. A more sensitive
    search or a single-linkage grouping merges more peptides, so the cluster
    counts here bound the number of independent units FROM ABOVE.

    That bound on the COUNT does NOT make the correction a lower bound on the
    margin, and it is worth saying so plainly because the obvious inference runs
    the wrong way. Re-running the grouping two further ways on the revision data
    (easy-cluster at -s 7.5, and all-vs-all easy-search followed by
    single-linkage components) moves the LP mAP-5 margin like this:

                       grouping                clusters   LP margin   95% CI
      <30%    easy-cluster -s 7.5                  1259      +11.12   [ +7.37, +15.01]
      <30%    single linkage -s 7.5                1262      +11.03   [ +7.49, +14.80]
      >=90%   easy-cluster -s 7.5                   970       +2.27   [ -5.06,  +7.92]
      >=90%   single linkage -s 7.5                 617      +10.94   [ +5.88, +17.86]

    In the <30% band, which is the one the response letter quotes, aggressive
    merging barely moves the margin (+11.12 to +11.03), so the headline is
    robust. In the >=90% band the same merging RAISES the margin from +2.27 to
    +10.94 and turns a non-significant result significant. Merging therefore
    does not push the margin down in general, and no claim here rests on its
    doing so.
  - This is not a re-split. The ESCAPE release ships inference checkpoints only
    -- the vendored copy under external/escape/ has no training script -- and
    its structural maps cover only part of the test split (docs/DATA.md §4), so
    ESCAPE cannot be retrained on a new partition. A similarity-based re-split
    would measure our method alone and break the comparison to prior work, a
    different question from the one asked here. This analysis asks it on the
    benchmark's own split with the ESCAPE arm intact.

Backs the response to referee comment 2.5: the cluster count and singleton
fraction of the <30% band, and the movement of the LP mAP-5 margin from its
per-peptide to its cluster-level value. Not a manuscript element.

Needs MMseqs2 on PATH (conda install -c bioconda mmseqs2), located and invoked
as in scripts/homology_analysis.py.

Reads  results/analysis_v2/homology/test_max_identity.csv,
       results/analysis_v2/escape_repro/{escape_test_subset_preds.npz,
       subset_ap_table.csv}, data/final/final_test.csv, and the cached
       probabilities under data/preds_prob/.
Writes results/analysis_v2/cluster_homologue/ -- creates new files, overwrites
       nothing else.

Usage:
    python scripts/cluster_homologue.py
    python scripts/cluster_homologue.py --min_seq_id 0.4 --coverage 0.5
    python scripts/cluster_homologue.py --n_bootstraps 2000 --n_draws 100 \
        --threads 8 --keep_tsv
"""
import argparse
import datetime
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table
from src.data.preds_cache import ANALYSIS_LABELS, SEEDS, STRATEGIES, load_test_probs
from src.utils import RunLogger
from src.utils.metrics import fast_ap

DATA_DIR = REPO_ROOT / "data" / "final"
HOM_DIR = REPO_ROOT / "results" / "analysis_v2" / "homology"
ESC_DIR = REPO_ROOT / "results" / "analysis_v2" / "escape_repro"
OUT_DIR = REPO_ROOT / "results" / "analysis_v2" / "cluster_homologue"

# The two extremes of the identity stratification. Order matters: the bootstrap
# index sets are drawn from one master RandomState in this order.
BANDS = ["<30%", ">=90%"]
BAND_KEY = {"<30%": "lt30", ">=90%": "ge90"}
SCHEMES = ["per_peptide", "cluster_longest", "cluster_random"]


# ---------------------------------------------------------------------------
# clustering
# ---------------------------------------------------------------------------
def write_fasta(path, ids, seqs):
    with open(path, "w") as fh:
        for i, s in zip(ids, seqs):
            fh.write(f">{i}\n{s}\n")


def easy_cluster(mmseqs, work_dir, ids, seqs, min_seq_id, coverage, threads):
    """
    Cluster a sequence set against itself. Returns {sequence id: cluster rep id}.

    Default --cov-mode 0 (coverage of both query and target). Every input id
    must appear in the cluster table; a missing one is an error rather than a
    silently dropped peptide.
    """
    work_dir = pathlib.Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    fa = work_dir / "in.fasta"
    write_fasta(fa, ids, seqs)
    prefix = work_dir / "clu"
    cmd = [mmseqs, "easy-cluster", str(fa), str(prefix), str(work_dir / "tmp"),
           "--min-seq-id", str(min_seq_id), "-c", str(coverage),
           "--threads", str(threads)]
    print("  $ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise RuntimeError(f"mmseqs easy-cluster failed with code {proc.returncode}")
    tsv_path = pathlib.Path(str(prefix) + "_cluster.tsv")
    tsv = pd.read_csv(tsv_path, sep="\t", header=None, names=["rep", "member"],
                      dtype=str)
    rep_of = dict(zip(tsv["member"], tsv["rep"]))
    missing = [i for i in ids if i not in rep_of]
    if missing:
        raise RuntimeError(f"{len(missing)} sequences absent from {tsv_path.name}")
    return rep_of, tsv_path


# ---------------------------------------------------------------------------
# metric machinery
# ---------------------------------------------------------------------------
def ap_vector(Y, P, rows, cols):
    """Average precision per label column (0-1 scale) on the given rows."""
    return np.array([fast_ap(Y[rows, j], P[rows, j]) for j in cols])


def bootstrap_deltas(Y, P_escape, P_ours, unit_rows, boot_units, cols):
    """
    Paired bootstrap of AP(ours) - AP(ESCAPE).

    unit_rows   : (n_units,) row index evaluated for each resampling unit
                  (the observed point estimate), OR a list of such arrays of
                  length n_boot when the representative is redrawn each
                  iteration.
    boot_units  : (n_boot, n_units) int array of resampled unit indices. The
                  same array is passed for both arms and for every transform,
                  which is what makes the comparison paired.

    Returns (obs_delta_per_label, boot_delta_matrix of shape (n_boot, n_cols)).
    """
    fixed = isinstance(unit_rows, np.ndarray)
    rows0 = unit_rows if fixed else unit_rows[0]
    obs = ap_vector(Y, P_ours, rows0, cols) - ap_vector(Y, P_escape, rows0, cols)
    out = np.empty((len(boot_units), len(cols)))
    for b, u in enumerate(boot_units):
        rr = (unit_rows if fixed else unit_rows[b])[u]
        out[b] = (ap_vector(Y, P_ours, rr, cols)
                  - ap_vector(Y, P_escape, rr, cols))
    return obs, out


def pct_ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mmseqs", default="mmseqs",
                    help="MMseqs2 executable, looked up on PATH by default")
    ap.add_argument("--min_seq_id", type=float, default=0.4,
                    help="easy-cluster --min-seq-id")
    ap.add_argument("--coverage", type=float, default=0.5, help="easy-cluster -c")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min_pos", type=int, default=5,
                    help="A label enters the macro average only with at least "
                         "this many positives in the band-by-covered "
                         "intersection. Same rule as escape_paired_compare.py")
    ap.add_argument("--n_bootstraps", type=int, default=2000)
    ap.add_argument("--n_draws", type=int, default=100,
                    help="Random representative draws per cluster for the "
                         "cluster_random scheme")
    ap.add_argument("--boot_seed", type=int, default=42,
                    help="Seeds the resampling of clusters and peptides")
    ap.add_argument("--draw_seed", type=int, default=2026,
                    help="Seeds the choice of cluster representative")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="Model seeds whose cached probabilities are averaged")
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    ap.add_argument("--expect_band_lt30", type=int, default=3708,
                    help="Size of the <30%% band as reported in the manuscript; "
                         "the re-derived size is checked against it")
    ap.add_argument("--keep_tsv", action="store_true",
                    help="Copy the MMseqs2 cluster tables into the output "
                         "directory instead of discarding them with the "
                         "temporary working directory")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if shutil.which(args.mmseqs) is None:
        raise RuntimeError(f"{args.mmseqs} not found on PATH. "
                           "conda install -c bioconda mmseqs2")

    seeds = list(args.seeds)
    strategies = list(args.strategies)
    res = {"status": "running"}

    # --- test split and bands ------------------------------------------------
    test = read_table(DATA_DIR / "final_test.csv",
                      columns=["Hash", "Sequence"] + LABEL_COLS)
    test["Hash"] = test["Hash"].astype(str)
    assert test["Hash"].is_unique, "duplicate Hash in the test split"
    n_test = len(test)
    print(f"test rows: {n_test}", flush=True)
    res["n_test_rows"] = int(n_test)

    hom_csv = HOM_DIR / "test_max_identity.csv"
    if not hom_csv.exists():
        raise SystemExit(f"Missing {hom_csv}. Run `python scripts/homology_analysis.py` "
                         f"first; it defines the identity bands this script re-uses.")
    hom = pd.read_csv(hom_csv)
    hom["Hash"] = hom["Hash"].astype(str)
    assert set(hom["Hash"]) == set(test["Hash"]), "homology file / test split mismatch"
    test = test.merge(hom[["Hash", "max_identity", "stratum"]], on="Hash",
                      how="left", validate="1:1")

    # Re-derive the bands from max_identity rather than trusting the stored
    # 'stratum' label, and check the <30% size the manuscript reports.
    derived_lt30 = int((test["max_identity"] < 0.30).sum())
    derived_ge90 = int((test["max_identity"] >= 0.90).sum())
    stored_lt30 = int((test["stratum"] == "<30%").sum())
    stored_ge90 = int((test["stratum"] == ">=90%").sum())
    print(f"band <30%  : derived {derived_lt30}  stored-label {stored_lt30}  "
          f"(manuscript {args.expect_band_lt30})")
    print(f"band >=90% : derived {derived_ge90}  stored-label {stored_ge90}")
    res.update({
        "band_lt30_n_test_derived": derived_lt30,
        "band_lt30_n_test_stratum_label": stored_lt30,
        "band_lt30_manuscript_claim": int(args.expect_band_lt30),
        "band_lt30_matches_manuscript": bool(derived_lt30 == args.expect_band_lt30),
        "band_ge90_n_test_derived": derived_ge90,
        "band_ge90_n_test_stratum_label": stored_ge90,
    })

    band_mask = {"<30%": (test["max_identity"] < 0.30).values,
                 ">=90%": (test["max_identity"] >= 0.90).values}

    # --- ESCAPE covered subset, alignment checks ----------------------------
    preds_npz = ESC_DIR / "escape_test_subset_preds.npz"
    if not preds_npz.exists():
        raise SystemExit(
            f"Missing {preds_npz}. Run `python scripts/escape_inference.py "
            f"--mode test_subset` first; it produces the ESCAPE arm."
        )
    z = np.load(preds_npz, allow_pickle=True)
    e_hash = z["hashes"].astype(str)
    e_labels = [str(x) for x in z["labels"]]
    e_prob = z["ensemble"].astype(np.float64)
    e_true = z["y_true"].astype(int)
    print(f"ESCAPE covered peptides: {len(e_hash)}   labels {e_labels}", flush=True)

    pos = {h: i for i, h in enumerate(test["Hash"].values)}
    rows = np.array([pos[h] for h in e_hash])
    assert (test["Hash"].values[rows] == e_hash).all(), "hash alignment failed"
    Y_full = test[LABEL_COLS].values.astype(int)
    col_of = [LABEL_COLS.index(c) for c in e_labels]
    assert np.array_equal(Y_full[np.ix_(rows, col_of)], e_true), \
        "ground truth in the test split disagrees with the labels ESCAPE saw"
    print("ALIGNMENT CHECK 1 (hash join + y_true identity): PASS")
    res["align_escape_hash_join_ok"] = True

    # Positional alignment of the prediction cache against the test table.
    # load_test_probs verifies each cached run's SHA-256 fingerprint on load.
    cache = load_test_probs(strategies=strategies, seeds=seeds)
    ours_full = {}
    for s in strategies:
        arrs = [np.asarray(a, dtype=np.float64) for a in cache[s]]
        assert all(a.shape == (n_test, len(LABEL_COLS)) for a in arrs)
        ours_full[s] = np.mean(np.stack(arrs), axis=0)
    prevalence = Y_full.mean(axis=0)
    ref_strategy = strategies[0]
    ref_ap = np.array([fast_ap(Y_full[:, j], ours_full[ref_strategy][:, j])
                       for j in range(len(LABEL_COLS))])
    print("ALIGNMENT CHECK 2 (positional preds vs table labels, full test set):")
    for j, c in enumerate(LABEL_COLS):
        print(f"    {c:<15s} prevalence {prevalence[j]:.4f}   "
              f"{ref_strategy} AP {ref_ap[j]:.4f}")
    # A positional mismatch would drive AP down to roughly prevalence.
    align2 = bool(np.all(ref_ap > 5 * prevalence) or np.all(ref_ap > 0.3))
    res["align_preds_positional_ok"] = align2
    res["align_preds_reference_strategy"] = ref_strategy
    res["align_preds_reference_full_test_AP"] = {c: float(ref_ap[j])
                                                 for j, c in enumerate(LABEL_COLS)}
    res["align_preds_full_test_prevalence"] = {c: float(prevalence[j])
                                               for j, c in enumerate(LABEL_COLS)}
    if not align2:
        raise RuntimeError("positional alignment of the prediction cache looks wrong")

    # Cross-check against the already-published subset AP table.
    ours_cov = {s: np.column_stack([ours_full[s][rows, c] for c in col_of])
                for s in strategies}
    sub_tab_path = ESC_DIR / "subset_ap_table.csv"
    recheck = {}
    if sub_tab_path.exists():
        sub_tab = pd.read_csv(sub_tab_path).set_index("model")
        for s in strategies + ["ESCAPE"]:
            if s not in sub_tab.index:
                continue
            P = e_prob if s == "ESCAPE" else ours_cov[s]
            got = np.array([fast_ap(e_true[:, j], P[:, j])
                            for j in range(len(e_labels))])
            ref = sub_tab.loc[s, e_labels].values.astype(float)
            recheck[s] = float(np.max(np.abs(got - ref)))
        print("ALIGNMENT CHECK 3 (reproduce subset_ap_table.csv): max |diff| per "
              "model " + ", ".join(f"{k}={v:.2e}" for k, v in recheck.items()))
        if recheck and max(recheck.values()) >= 1e-8:
            raise RuntimeError("subset_ap_table.csv could not be reproduced; the "
                               "prediction cache or the ESCAPE arm has changed")
    else:
        print(f"ALIGNMENT CHECK 3 skipped: {sub_tab_path.name} not present "
              f"(run scripts/escape_paired_compare.py to enable it)")
    res["align_reproduce_subset_ap_table_max_absdiff"] = recheck

    # Per-seed probabilities on the covered subset, for the seed spread.
    ours_cov_seed = {s: [np.column_stack([np.asarray(a, dtype=np.float64)[rows, c]
                                          for c in col_of])
                         for a in cache[s]] for s in strategies}

    covered_hash = set(e_hash)
    row_of_cov = {h: i for i, h in enumerate(e_hash)}   # hash -> row in e_* arrays

    # --- per band ------------------------------------------------------------
    rng_boot_master = np.random.RandomState(args.boot_seed)
    csv_rows = []
    clust_rows = []

    for band in BANDS:
        print("")
        print("=" * 78)
        print(f"BAND {band}")
        print("=" * 78, flush=True)
        bres = {}
        key = BAND_KEY[band]
        sub = test[band_mask[band]]
        ids = sub["Hash"].values
        seqs = sub["Sequence"].values
        n_band = len(sub)
        print(f"  peptides in band (full test split): {n_band}")

        # 1. cluster the whole band against itself ---------------------------
        with tempfile.TemporaryDirectory() as work_dir:
            rep_of, tsv_path = easy_cluster(
                args.mmseqs, pathlib.Path(work_dir) / key, ids, seqs,
                args.min_seq_id, args.coverage, args.threads)
            if args.keep_tsv:
                shutil.copy(tsv_path, OUT_DIR / f"cluster_members_{key}.tsv")
        rep_series = pd.Series([rep_of[i] for i in ids], index=ids)
        sizes = rep_series.value_counts()
        n_clusters = int(len(sizes))
        n_singletons = int((sizes == 1).sum())
        print(f"  clusters (min-seq-id {args.min_seq_id}, -c {args.coverage}): "
              f"{n_clusters}")
        print(f"  singletons: {n_singletons} "
              f"({100 * n_singletons / n_clusters:.1f}% of clusters, "
              f"{100 * n_singletons / n_band:.1f}% of peptides)")
        print(f"  largest cluster: {int(sizes.max())}   "
              f"mean size {sizes.mean():.3f}   median {sizes.median():.1f}")
        size_hist = sizes.value_counts().sort_index()
        print("  cluster-size distribution (size: n_clusters):")
        for sz, cnt in size_hist.items():
            print(f"     {int(sz):>4d}: {int(cnt)}")
        bres.update({
            "n_peptides_band_full_test": int(n_band),
            "n_clusters_band_full_test": n_clusters,
            "n_singleton_clusters_band_full_test": n_singletons,
            "frac_peptides_in_singleton_clusters": float(n_singletons / n_band),
            "max_cluster_size": int(sizes.max()),
            "mean_cluster_size": float(sizes.mean()),
            "median_cluster_size": float(sizes.median()),
            "cluster_size_quantiles": {q: float(sizes.quantile(q))
                                       for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
            "peptides_per_cluster_ratio": float(n_band / n_clusters),
        })
        for sz, cnt in size_hist.items():
            clust_rows.append({"band": band, "cluster_size": int(sz),
                               "n_clusters": int(cnt),
                               "n_peptides": int(sz) * int(cnt),
                               "scope": "band_full_test"})

        # 2. intersect with the ESCAPE-covered set ---------------------------
        cov_mask_band = np.array([h in covered_hash for h in ids])
        ids_cov = ids[cov_mask_band]
        n_cov = int(len(ids_cov))
        print(f"\n  band x ESCAPE-covered intersection: {n_cov} peptides "
              f"({100 * n_cov / n_band:.1f}% of the band, "
              f"{100 * n_cov / len(e_hash):.1f}% of the {len(e_hash)} covered)")
        erows = np.array([row_of_cov[h] for h in ids_cov])   # rows in e_* arrays
        reps_cov = np.array([rep_of[h] for h in ids_cov])
        uniq_reps = pd.unique(reps_cov)
        n_clu_cov = int(len(uniq_reps))
        cov_sizes = pd.Series(reps_cov).value_counts()
        print(f"  clusters represented in that intersection: {n_clu_cov}")
        print(f"  peptides per cluster within the intersection: "
              f"{n_cov / n_clu_cov:.3f}")
        print(f"  singletons within the intersection: {int((cov_sizes == 1).sum())}")
        bres.update({
            "n_peptides_band_x_escape_covered": n_cov,
            "n_clusters_band_x_escape_covered": n_clu_cov,
            "n_singleton_clusters_within_covered": int((cov_sizes == 1).sum()),
            "peptides_per_cluster_within_covered": float(n_cov / n_clu_cov),
            # Effective sample size of each comparison = the number of
            # independent resampling units actually used.
            "effective_sample_size_per_peptide": n_cov,
            "effective_sample_size_cluster_level": n_clu_cov,
            "ess_ratio_cluster_over_per_peptide": float(n_clu_cov / n_cov),
            "design_effect_peptides_per_cluster": float(n_cov / n_clu_cov),
        })
        for sz, cnt in cov_sizes.value_counts().sort_index().items():
            clust_rows.append({"band": band, "cluster_size": int(sz),
                               "n_clusters": int(cnt),
                               "n_peptides": int(sz) * int(cnt),
                               "scope": "band_x_escape_covered"})

        # 3. frozen label set for this band ----------------------------------
        npos = e_true[erows].sum(axis=0)
        cols5 = [j for j in range(len(e_labels)) if npos[j] >= args.min_pos]
        cols4 = [j for j in cols5 if e_labels[j] in ANALYSIS_LABELS]
        print("\n  positives in the intersection: "
              + ", ".join(f"{e_labels[j]}={int(npos[j])}"
                          for j in range(len(e_labels))))
        print(f"  macro label set (>= {args.min_pos} positives), frozen for this band:")
        print(f"    mAP-5 -> {[e_labels[j] for j in cols5]}")
        print(f"    mAP-4 -> {[e_labels[j] for j in cols4]}")
        bres["n_positives_in_covered_intersection"] = {
            e_labels[j]: int(npos[j]) for j in range(len(e_labels))}
        bres["labels_used_mAP5"] = [e_labels[j] for j in cols5]
        bres["labels_used_mAP4"] = [e_labels[j] for j in cols4]

        all_cols = list(range(len(e_labels)))

        # 4. resampling units -------------------------------------------------
        #    (i)   per_peptide     : unit = peptide
        #    (ii)  cluster_longest : unit = cluster, row = longest covered member
        #    (iii) cluster_random  : unit = cluster, row redrawn each iteration
        lens = np.array([len(s) for s in sub["Sequence"].values])
        len_cov = lens[cov_mask_band]
        groups = {}
        for k, r in enumerate(reps_cov):
            groups.setdefault(r, []).append(k)
        clu_keys = list(uniq_reps)
        member_pos = [np.array(groups[r]) for r in clu_keys]

        # Longest covered member, ties broken by Hash so the choice is
        # deterministic and independent of row order.
        longest_pos = np.array([
            m[np.lexsort((ids_cov[m], -len_cov[m]))[0]] for m in member_pos])
        rep_rows_longest = erows[longest_pos]

        flat = np.concatenate(member_pos)
        offs = np.cumsum([0] + [len(m) for m in member_pos])[:-1]
        msz = np.array([len(m) for m in member_pos])

        rng_draw = np.random.RandomState(args.draw_seed)

        def draw_random_positions():
            """One uniformly chosen covered member per cluster."""
            u = rng_draw.random_sample(len(clu_keys))
            pick = offs + np.minimum((u * msz).astype(int), msz - 1)
            return flat[pick]

        # Shared bootstrap index sets: paired across arms AND across transforms.
        boot_pep = rng_boot_master.randint(0, n_cov, size=(args.n_bootstraps, n_cov))
        boot_clu = rng_boot_master.randint(0, n_clu_cov,
                                           size=(args.n_bootstraps, n_clu_cov))

        # n_draws fixed representative draws for the point estimate and spread.
        draws = [draw_random_positions() for _ in range(args.n_draws)]
        # A fresh draw per bootstrap iteration, so the interval carries both the
        # cluster-sampling and the representative-choice variance.
        boot_draw_rows = [erows[draws[b % args.n_draws]]
                          for b in range(args.n_bootstraps)]

        rep_len_longest = len_cov[longest_pos]
        npos_longest = e_true[rep_rows_longest].sum(axis=0)
        npos_draws = np.array([e_true[erows[d]].sum(axis=0) for d in draws])
        print(f"\n  representative sets: {n_clu_cov} peptides "
              f"(vs {n_cov} per-peptide)")
        print("  longest-rep  positives: "
              + ", ".join(f"{e_labels[j]}={int(npos_longest[j])}"
                          for j in range(len(e_labels))))
        print(f"  random-rep   positives (mean over {args.n_draws} draws): "
              + ", ".join(f"{e_labels[j]}={npos_draws[:, j].mean():.1f}"
                          for j in range(len(e_labels))))
        print(f"  longest-rep mean sequence length {rep_len_longest.mean():.1f} "
              f"vs band-covered mean {len_cov.mean():.1f}", flush=True)
        bres["n_positives_longest_rep"] = {e_labels[j]: int(npos_longest[j])
                                           for j in range(len(e_labels))}
        bres["n_positives_random_rep_mean"] = {
            e_labels[j]: float(npos_draws[:, j].mean())
            for j in range(len(e_labels))}
        bres["mean_seq_len_longest_rep"] = float(rep_len_longest.mean())
        bres["mean_seq_len_covered_band"] = float(len_cov.mean())

        # 5. margins ----------------------------------------------------------
        schemes = {
            "per_peptide": (erows, boot_pep, n_cov),
            "cluster_longest": (rep_rows_longest, boot_clu, n_clu_cov),
            "cluster_random": (boot_draw_rows, boot_clu, n_clu_cov),
        }
        for scheme in SCHEMES:
            unit_rows, boot_units, n_units = schemes[scheme]
            print(f"\n  --- {scheme}  (resampling unit n = {n_units}) ---",
                  flush=True)
            for s in strategies:
                obs, boot = bootstrap_deltas(e_true, e_prob, ours_cov[s],
                                             unit_rows, boot_units, all_cols)
                if scheme == "cluster_random":
                    # Point estimate per label = mean over the n_draws seeded
                    # representative draws, not draw 0 alone.
                    obs = np.mean([
                        ap_vector(e_true, ours_cov[s], erows[d], all_cols)
                        - ap_vector(e_true, e_prob, erows[d], all_cols)
                        for d in draws], axis=0)
                    # Per-seed observed mAP-5 margins (point estimates only).
                    seed_obs = {}
                    for si, sd in enumerate(seeds):
                        vals = [np.mean(
                            ap_vector(e_true, ours_cov_seed[s][si], erows[d], cols5)
                            - ap_vector(e_true, e_prob, erows[d], cols5))
                            for d in draws]
                        seed_obs[sd] = float(np.mean(vals) * 100)
                else:
                    seed_obs = {}
                    for si, sd in enumerate(seeds):
                        seed_obs[sd] = float(np.mean(
                            ap_vector(e_true, ours_cov_seed[s][si],
                                      unit_rows, cols5)
                            - ap_vector(e_true, e_prob, unit_rows, cols5)) * 100)
                seed_vals = np.array(list(seed_obs.values()))
                seed_cols = {f"seed{sd}_x100_mAP5": seed_obs[sd] for sd in seeds}

                for mname, cols in (("mAP-5", cols5), ("mAP-4", cols4)):
                    if scheme == "cluster_random":
                        pt_draws = np.array([
                            np.mean(ap_vector(e_true, ours_cov[s], erows[d], cols)
                                    - ap_vector(e_true, e_prob, erows[d], cols))
                            for d in draws]) * 100
                        point = float(pt_draws.mean())
                        draw_sd = float(pt_draws.std(ddof=1))
                    else:
                        point = float(obs[cols].mean() * 100)
                        draw_sd = float("nan")
                    bv = boot[:, cols].mean(axis=1) * 100
                    lo, hi = pct_ci(bv)
                    print(f"    {s:<4s} {mname}: margin {point:+6.2f}  "
                          f"95% CI [{lo:+6.2f}, {hi:+6.2f}]  "
                          f"width {hi - lo:5.2f}"
                          + (f"  (sd over {args.n_draws} draws {draw_sd:.2f})"
                             if np.isfinite(draw_sd) else ""))
                    csv_rows.append({
                        "band": band, "scheme": scheme, "strategy": s,
                        "metric": mname,
                        "labels_used": "|".join(e_labels[j] for j in cols),
                        "n_labels_used": len(cols),
                        "n_resampling_units": n_units,
                        "n_peptides_scored": (n_cov if scheme == "per_peptide"
                                              else n_clu_cov),
                        "margin_x100": point,
                        "ci_lo_x100": lo, "ci_hi_x100": hi,
                        "ci_width_x100": hi - lo,
                        "significant": bool(lo > 0 or hi < 0),
                        "sd_over_representative_draws_x100": draw_sd,
                        "seed_mean_x100_mAP5": float(seed_vals.mean()),
                        "seed_sd_x100_mAP5": float(seed_vals.std(ddof=1))
                        if len(seed_vals) > 1 else float("nan"),
                        **seed_cols,
                    })
                # Per-label margins (point estimate and interval) for the record.
                for j in all_cols:
                    lo, hi = pct_ci(boot[:, j] * 100)
                    csv_rows.append({
                        "band": band, "scheme": scheme, "strategy": s,
                        "metric": f"AP_{e_labels[j]}",
                        "labels_used": e_labels[j], "n_labels_used": 1,
                        "n_resampling_units": n_units,
                        "n_peptides_scored": (n_cov if scheme == "per_peptide"
                                              else n_clu_cov),
                        "margin_x100": float(obs[j] * 100),
                        "ci_lo_x100": lo, "ci_hi_x100": hi,
                        "ci_width_x100": hi - lo,
                        "significant": bool(lo > 0 or hi < 0),
                        "sd_over_representative_draws_x100": float("nan"),
                        "seed_mean_x100_mAP5": float("nan"),
                        "seed_sd_x100_mAP5": float("nan"),
                        **{k: float("nan") for k in seed_cols},
                    })

        res[f"band_{key}"] = bres

    df = pd.DataFrame(csv_rows)
    df.to_csv(OUT_DIR / "cluster_homologue_margins.csv", index=False)
    pd.DataFrame(clust_rows).to_csv(
        OUT_DIR / "cluster_size_distribution.csv", index=False)

    # --- summaries -----------------------------------------------------------
    def pick(band, strategy, metric, scheme):
        r = df[(df.band == band) & (df.strategy == strategy)
               & (df.metric == metric) & (df.scheme == scheme)]
        return r.iloc[0]

    summ = {}
    for band in BANDS:
        key = BAND_KEY[band]
        for s in strategies:
            for mname in ("mAP-5", "mAP-4"):
                for scheme in SCHEMES:
                    r = pick(band, s, mname, scheme)
                    summ[f"{key}__{s}__{mname}__{scheme}"] = {
                        "margin_x100": round(float(r.margin_x100), 4),
                        "ci95": [round(float(r.ci_lo_x100), 4),
                                 round(float(r.ci_hi_x100), 4)],
                        "n_units": int(r.n_resampling_units),
                        "significant": bool(r.significant),
                    }
    res["margins"] = summ

    # How far the cluster-level margin sits from the per-peptide one, mAP-5.
    shrink = {}
    for band in BANDS:
        key = BAND_KEY[band]
        for s in strategies:
            pp = pick(band, s, "mAP-5", "per_peptide").margin_x100
            for scheme in ("cluster_longest", "cluster_random"):
                cl = pick(band, s, "mAP-5", scheme).margin_x100
                shrink[f"{key}__{s}__{scheme}_minus_per_peptide_x100"] = \
                    round(float(cl - pp), 4)
                shrink[f"{key}__{s}__{scheme}_over_per_peptide_ratio"] = \
                    round(float(cl / pp), 4) if pp != 0 else None
    res["cluster_vs_per_peptide"] = shrink

    # The headline contrast: the per-peptide and cluster-level mAP-5 margins.
    head = {}
    for band in BANDS:
        key = BAND_KEY[band]
        for s in [x for x in ("BR", "LP", "PCC") if x in strategies]:
            for scheme in SCHEMES:
                r = pick(band, s, "mAP-5", scheme)
                head[f"{key}_{s}_{scheme}"] = {
                    "n_units": int(r.n_resampling_units),
                    "margin_x100": round(float(r.margin_x100), 2),
                    "ci95": [round(float(r.ci_lo_x100), 2),
                             round(float(r.ci_hi_x100), 2)],
                    "excludes_zero": bool(r.significant),
                }
    res["headline_mAP5"] = head

    # Which per-peptide-significant results stop excluding zero at cluster level.
    lost = []
    for band in BANDS:
        key = BAND_KEY[band]
        for s in strategies:
            for mname in ("mAP-5", "mAP-4"):
                pp = pick(band, s, mname, "per_peptide")
                for scheme in ("cluster_longest", "cluster_random"):
                    cl = pick(band, s, mname, scheme)
                    if bool(pp.significant) and not bool(cl.significant):
                        lost.append(f"{key}__{s}__{mname}__{scheme}")
    res["significance_lost_at_cluster_level"] = lost

    print("")
    print("=" * 78)
    print("HEADLINE: mAP-5 margin over the reproduced ESCAPE ensemble")
    print("=" * 78)
    show = df[(df.metric == "mAP-5")][
        ["band", "scheme", "strategy", "n_resampling_units", "margin_x100",
         "ci_lo_x100", "ci_hi_x100", "significant"]]
    print(show.round(2).to_string(index=False))
    if lost:
        print("\nper-peptide significance not retained at cluster level: "
              + ", ".join(lost))

    # --- provenance ----------------------------------------------------------
    escape_dir = REPO_ROOT / "external" / "escape"
    vendored = sorted(p.name for p in escape_dir.glob("*.py")) \
        if escape_dir.exists() else []
    mmseqs_version = subprocess.run([args.mmseqs, "version"], capture_output=True,
                                    text=True).stdout.strip()
    res["status"] = "complete"
    res["method"] = {
        "clustering": (f"mmseqs easy-cluster --min-seq-id {args.min_seq_id} "
                       f"-c {args.coverage} --threads {args.threads} "
                       f"(default --cov-mode 0); band peptides clustered among "
                       f"themselves"),
        "mmseqs_version": mmseqs_version,
        "bands_from": "results/analysis_v2/homology/test_max_identity.csv",
        "escape_arm": "reproduced ESCAPE ensemble (mean of the two released folds)",
        "our_arm": f"seed-averaged probabilities over seeds {seeds}",
        "macro_rule": (f"labels with >= {args.min_pos} positives in the band x "
                       "covered intersection; label set FROZEN per band so that "
                       "per-peptide and cluster-level margins use identical labels"),
        "bootstrap": (f"{args.n_bootstraps} resamples, percentile 95% CI, PAIRED: "
                      "the same resampled units are used for both arms and for "
                      "every transform within a (band, scheme)"),
        "cluster_random_scheme": (
            f"point estimate = mean over {args.n_draws} seeded random "
            "representative draws (one covered member per cluster, uniform); the "
            f"interval cycles through those same {args.n_draws} draws across the "
            f"{args.n_bootstraps} bootstrap iterations, so it carries both "
            "cluster-sampling and representative-choice variance"),
        "seeds": {"bootstrap": args.boot_seed,
                  "representative_draws": args.draw_seed,
                  "model_seeds": seeds},
        "scale": "all margins x100 (0-100 scale)",
        "device": "cpu (no model is run; cached probabilities only)",
    }
    res["scope"] = {
        "cluster_counts_are_an_upper_bound": (
            "easy-cluster's cascaded prefilter is less sensitive than the -s 7.5 "
            "easy-search that defined the bands, and its assignment is less "
            "aggressive than single-linkage components; a more sensitive search "
            "or single linkage merges more peptides, so these counts bound the "
            "number of independent units from above."),
        "merging_is_not_monotone_in_the_margin": (
            "The count bound does NOT make this correction a lower bound on the "
            "margin. Measured on the revision data: single-linkage grouping "
            "leaves the <30% LP margin essentially unchanged (+11.12 to +11.03) "
            "but RAISES the >=90% margin from +2.27 (ns) to +10.94 "
            "(significant). See the module docstring for the full table."),
        "not_a_resplit": (
            "ESCAPE ships inference checkpoints only and its structural maps "
            "cover part of the test split, so it cannot be retrained on a new "
            "partition; a re-split would measure our method alone. The question "
            "is asked here on the benchmark's own split, ESCAPE arm intact."),
        "vendored_escape_python_files": vendored,
        "training_script_present_in_external_escape":
            any("train" in n.lower() for n in vendored),
        "n_escape_covered_peptides": int(len(e_hash)),
        "n_test": int(n_test),
    }
    res["generated_at"] = datetime.datetime.now().isoformat()
    res["generated_by"] = "scripts/cluster_homologue.py"

    (OUT_DIR / "cluster_homologue_summary.json").write_text(
        json.dumps(res, indent=2, default=str))
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    with RunLogger(
        script_name="cluster_homologue.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv},
    ):
        main()
