"""
End-to-end pipeline timing: a raw peptide sequence in, five probabilities out.

Backs Section 3.1 of the manuscript, the paragraph on computational cost, and
the wall-clock columns of the per-seed transform benchmark. It measures the
feature pipeline stage by stage and then each multilabel transform:

  S1  ESM-2 embedding of all 82,359 sequences (facebook/esm2_t12_35M_UR50D)
  S2  PCA projection 480 -> 128 using the pre-fitted PCA (fold 1)
  S3  the remaining 202 sequence-only descriptors
        S3a modlamp GlobalDescriptor.calculate_all()    ->  9 PhysChem columns
            (10 computed, molecular weight dropped downstream)
        S3b modlamp GlobalDescriptor.count_aa()         -> 20 AAC columns
        S3c modlamp PeptideDescriptor.calculate_moment  ->  1 HydrophobicMoment
        S3d CTD composition / transition / distribution -> 147 columns
        S3e motif + cleavage + residue density          -> 10 columns
        S3f AAindex1 -> 566 means -> scale -> PCA-15    -> 15 columns
  S4  TabPFN context ingestion ("fit") on the 65,870 reference peptides
  S5  inference (the full 16,489-row test fold, and a seeded 1,000-row batch)

Every number this script writes is a wall-clock measurement taken by the script
itself. Nothing is extrapolated. A stage that cannot run is written out as
{"status": "blocked", "reason": ...} and left without a number.

What was measured for the manuscript
------------------------------------
Over all 82,359 sequences, on one GPU for S1/S4/S5 and 48 logical CPU cores for
S3: ESM-2 embedding 90.155 s, the PCA projection 0.149 s (the manuscript quotes
0.2 s), the 202 descriptors 10.263 s on 48 workers and 48.137 s on one core, so
the full 330-column matrix costs 100.568 s, quoted as 100.6 s.

The manuscript's end-to-end figures (246.6 s for LP, 831.6 s for BR) add to that
featurisation subtotal the fit and inference seconds `scripts/evaluate.py`
recorded, and the out-of-fold threshold pass it quotes (323 s for LP, 1,597 s
for BR) is evaluate.py's alone. The assemble stage recombines those from
`results/benchmark_all_seeds.json` and labels them READ, not measured. The S4/S5
seconds this script takes itself are an independent measurement at a different
inference chunk size: the two sets are reported separately and must not be mixed.

Scope, and what is deliberately not timed
-----------------------------------------
* The ranking path only: fit once, infer once. That is what average precision
  needs and what a screening user who ranks candidates pays. A user who needs
  hard calls also pays the out-of-fold pass that freezes the per-label
  thresholds; this script does not measure it (evaluate.py does).
* The ESM PCA and the AAindex PCA are loaded pre-fitted, not refitted, except
  that the AAindex scaler+PCA fit is timed separately and marked one-time.
* One seed per transform; seed-to-seed variation in a timing is not estimated.
* DPC (400 columns) and aggregated BLOSUM62 (20 columns) are computed and then
  discarded by the historical extraction pipeline and are not among the 330
  shipped features, so they are not computed here. The descriptor cost measured
  is that of the 202 columns actually used, which is lower than what the
  historical generation run cost.
* ESCAPE's side of the cost comparison: neither the ESCAPE paper nor its
  repository gives any runtime, GPU-hour or hardware figure for the structure
  prediction its pipeline starts from, so assemble records it as blocked rather
  than estimating it.

Fidelity of the recomputed descriptors
--------------------------------------
The original extraction pipeline lives outside this repository, so S3 recomputes
the descriptors rather than importing it. When these timings were produced the
recomputed columns were checked against the shipped matrix: all 187 non-ESM,
non-AAindex columns matched `data/final/final_test.*` on its first 500 rows to
rtol=1e-4, atol=1e-6 with 0 mismatches, and the 15 recomputed AAindex components
correlated with the shipped `AAIndex_PCA_*` columns at |Pearson r| = 1.0000 on
both fold 1 and the test fold, signs aside. The CTD block uses the ORIGINAL
(mis-specified) group definitions from `scripts/regen_ctd_fixed.py`, not its
corrected ones, because the original definitions produced the matrix being timed.

Conditions of measurement
-------------------------
Load averages are recorded immediately before and after every stage and each
stage is graded clean / mildly contended / heavily contended from them, because
the published run shared its host: the ECC and PCC inference times and the
per-batch featurisation times were taken under heavy CPU contention and are
upper bounds, not clean measurements. The thresholds are calibrated for a
48-logical-core host with an idle 1-minute load average of about 1.3; set
--load_clean_max / --load_contended_max on other hardware.

Reads
-----
  data/final/final_{fold1,fold2,test}.{parquet,csv}  sequences and the matrix
  --esm_pca    default data/esm_pca_model.pkl. The pre-fitted sklearn PCA,
               480 -> 128, that the original extraction pipeline fitted on
               fold 1 (n_samples_ = 32,948). Not shipped here; see docs/DATA.md.
               Absent -> S2 is reported blocked.
  --aaindex1   default data/aaindex1. The AAindex1 flat file from GenomeNet,
               <https://www.genome.jp/ftp/db/community/aaindex/aaindex1>. The
               release behind the published numbers was 553,966 bytes, 566
               H-records, SHA-256 560f102dbee8ca9837186c4b2b93e253ea6efc58c
               88617234cef4e54bd61f676. The digest of whatever file is used is
               recorded in the output and a mismatch warns rather than fails.
               Absent -> S3f is blocked and S3 stops at 187 columns.
  --benchmark_json  default results/benchmark_all_seeds.json, from evaluate.py.
               Optional; absent, the end-to-end block is blocked, never guessed.

Writes
------
  results/pipeline_timing/stages/<tag>.json   one file per stage invocation
  results/pipeline_timing/result.json         assembled, with provenance
  results/pipeline_timing/result.csv          the stage table

--stage esm needs `transformers`, --stage desc needs `modlamp`; both are
optional extras, imported lazily inside the stage that needs them.

Usage:
    python scripts/pipeline_timing.py --stage esm      --device cuda:0
    python scripts/pipeline_timing.py --stage desc     --workers 48
    python scripts/pipeline_timing.py --stage desc     --workers 1
    python scripts/pipeline_timing.py --stage tabpfn   --device cuda:0 --transform BR
    python scripts/pipeline_timing.py --stage assemble

    # everything in order, then assemble. --transforms defaults to all five,
    # which is several GPU-hours; narrow it with e.g. --transforms BR LP.
    python scripts/pipeline_timing.py --stage all --device cuda:0 --workers 48

    # the marginal cost of 1,000 new peptides (same seeded rows throughout)
    python scripts/pipeline_timing.py --stage esm  --device cuda:0 --subset test1000
    python scripts/pipeline_timing.py --stage desc --workers 48 --subset test1000

    # the two extra arms: a cached transformer context, and no ESM block
    python scripts/pipeline_timing.py --stage tabpfn --device cuda:0 \\
        --transform BR --fit_mode fit_with_cache --no-full
    python scripts/pipeline_timing.py --stage tabpfn --device cuda:0 \\
        --transform BR --no_esm
"""
import argparse
import datetime
import hashlib
import importlib
import json
import os
import pathlib
import pickle
import platform
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import LABEL_COLS, read_table
from src.utils import RunLogger

DATA_DIR = REPO_ROOT / "data" / "final"
OUT_DIR = REPO_ROOT / "results" / "pipeline_timing"
STAGE_DIR = OUT_DIR / "stages"

DEFAULT_SEED = 42
ESM_BATCH = 32              # as in the original layer-2 feature generator
N_CONTEXT = 65_870          # fold1 + fold2
N_TEST = 16_489
MARGINAL_N = 1_000
DEFAULT_ESM_CHECKPOINT = "facebook/esm2_t12_35M_UR50D"
DEFAULT_ESM_PCA = REPO_ROOT / "data" / "esm_pca_model.pkl"
DEFAULT_AAINDEX1 = REPO_ROOT / "data" / "aaindex1"
# The AAindex1 release used for the published numbers. A different release is
# allowed; the digest actually used is always recorded in the output.
AAINDEX1_SHA256_PUBLISHED = (
    "560f102dbee8ca9837186c4b2b93e253ea6efc58c88617234cef4e54bd61f676"
)
TRANSFORMS = ["BR", "LP", "CC", "ECC", "PCC"]


# ---- optional extras --------------------------------------------------------
def _lazy_import(module_name: str, pip_spec: str, needed_for: str):
    """Import an optional extra, or exit naming the exact install line."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise SystemExit(
            f"\nThis stage needs `{module_name}`, an optional extra of this "
            f"repository ({needed_for}).\nInstall it with:\n\n"
            f"    pip install {pip_spec}\n\n"
            f"Nothing else in the benchmark needs it; the computed matrices "
            f"ship in data/final/.\n(import error: {exc})"
        ) from exc


def _modlamp():
    return _lazy_import("modlamp.descriptors", "modlamp==4.3.3",
                        "the 30 modlamp-derived descriptor columns")


# ---- load probes ------------------------------------------------------------
def gpu_probe():
    """nvidia-smi snapshot of every visible GPU, or an error record."""
    try:
        q = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
             "temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        return [dict(zip(["index", "name", "util_pct", "mem_used_MiB",
                          "mem_total_MiB", "temp_C"],
                         [t.strip() for t in line.split(",")]))
                for line in q.splitlines()]
    except Exception as e:                                   # pragma: no cover
        return {"error": repr(e)}


def cpu_probe():
    """Load averages and core count. The load is the condition of measurement."""
    try:
        la = pathlib.Path("/proc/loadavg").read_text().split()
        return {"loadavg_1m": float(la[0]), "loadavg_5m": float(la[1]),
                "loadavg_15m": float(la[2]), "runnable_over_total": la[3],
                "n_cpu": os.cpu_count()}
    except Exception:                                        # pragma: no cover
        try:
            la1, la5, la15 = os.getloadavg()
        except (OSError, AttributeError):
            la1 = la5 = la15 = None
        return {"loadavg_1m": la1, "loadavg_5m": la5, "loadavg_15m": la15,
                "runnable_over_total": None, "n_cpu": os.cpu_count()}


class Stage:
    """Context manager: wall-clock plus GPU/CPU load before and after."""

    def __init__(self, name, store):
        self.name, self.store = name, store

    def __enter__(self):
        self.gpu0, self.cpu0 = gpu_probe(), cpu_probe()
        self.t0 = time.perf_counter()
        print(f"[{self.name}] start", flush=True)
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        self.store[self.name] = {
            "seconds": round(dt, 4),
            "load_before": {"gpu": self.gpu0, "cpu": self.cpu0},
            "load_after": {"gpu": gpu_probe(), "cpu": cpu_probe()},
        }
        print(f"[{self.name}] {dt:.3f} s", flush=True)
        return False


def save(tag, obj):
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    p = STAGE_DIR / f"{tag}.json"
    p.write_text(json.dumps(obj, indent=2, default=str))
    print(f"wrote {p}", flush=True)
    return p


def is_cuda(device) -> bool:
    return str(device).startswith("cuda")


def cuda_sync(device):
    if is_cuda(device):
        import torch
        torch.cuda.synchronize(device)


def require_device(device, stage):
    if not device:
        raise SystemExit(
            f"--stage {stage} runs on an accelerator and --device is required. "
            f"Give the card explicitly, e.g. --device cuda:0 (or --device cpu, "
            f"which is correct but very slow for S4/S5). There is deliberately "
            f"no default: the published numbers were taken with one named card "
            f"while another GPU on the same host carried an unrelated job."
        )
    return device


# ---- sequences --------------------------------------------------------------
def marginal_index(n_test=N_TEST, seed=DEFAULT_SEED, k=MARGINAL_N):
    """The seeded 1,000 test rows used by every marginal-cost stage.

    Featurisation and inference both draw the subset this way, so the two
    halves of the per-1,000 figure refer to one identical set of peptides.
    """
    return np.random.RandomState(seed).choice(n_test, k, replace=False)


def load_sequences():
    """All 82,359 sequences in a fixed order: test, fold1, fold2."""
    out, meta = [], {}
    for tag, fn in [("test", "final_test.csv"),
                    ("fold1", "final_fold1.csv"),
                    ("fold2", "final_fold2.csv")]:
        df = read_table(DATA_DIR / fn, columns=["Hash", "Sequence"])
        meta[tag] = len(df)
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    meta["total"] = len(df)
    return df["Sequence"].tolist(), meta


def clean(seq):
    """Cleaning rule used by the original feature generators."""
    return seq.upper().replace("X", "").replace("B", "").replace(
        "Z", "").replace("J", "").replace("*", "")


def _select(seqs, args):
    """Restrict the corpus to the seeded new-peptide batch, or to a head slice.

    The batch is drawn with the same seed and size the TabPFN stage uses, so
    the featurisation and inference halves of the per-batch figure refer to one
    identical set of peptides even when --seed or --n_marginal is changed.
    """
    if args.subset == "test1000":
        idx = marginal_index(seed=args.seed, k=args.n_marginal)
        return [seqs[i] for i in idx], "test1000"
    if args.limit:
        return seqs[:args.limit], f"head{args.limit}"
    return seqs, "all"


# ---- S1 / S2 ----------------------------------------------------------------
def stage_esm(args):
    """S1 ESM-2 embedding, and S2 the PCA projection in the same pass."""
    device = require_device(args.device, "esm")
    if args.hf_offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    transformers = _lazy_import("transformers", "transformers==5.20.2",
                                "the ESM-2 embedding stage")
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    res, store = {}, {}

    with Stage("S0_read_sequences", store):
        seqs, meta = load_sequences()
    seqs, subset_tag = _select(seqs, args)
    res["subset"] = subset_tag
    res["n_sequences"] = len(seqs)
    res["sequence_counts"] = meta
    res["length_stats"] = {
        "min": int(min(map(len, seqs))), "max": int(max(map(len, seqs))),
        "mean": round(float(np.mean([len(s) for s in seqs])), 3),
        "median": float(np.median([len(s) for s in seqs])),
    }

    with Stage("S1a_esm_model_load", store):
        tok = transformers.AutoTokenizer.from_pretrained(args.esm_checkpoint)
        model = transformers.EsmModel.from_pretrained(
            args.esm_checkpoint).to(device).eval()
        cuda_sync(device)

    res["esm_checkpoint"] = str(args.esm_checkpoint)
    res["esm_precision"] = str(next(model.parameters()).dtype)
    res["esm_device"] = str(next(model.parameters()).device)
    res["esm_hidden_size"] = int(model.config.hidden_size)
    res["esm_n_layers"] = int(model.config.num_hidden_layers)
    res["esm_batch_size"] = args.esm_batch
    res["esm_n_params"] = int(sum(p.numel() for p in model.parameters()))

    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)
    embs = []
    with Stage("S1b_esm_embed", store):
        # Dynamic per-batch padding, sequences NOT length-sorted, mean pool over
        # the attention mask -- exactly what the original generator did. The
        # pooler head is never used, only last_hidden_state.
        with torch.no_grad():
            for i in range(0, len(seqs), args.esm_batch):
                batch = seqs[i:i + args.esm_batch]
                inp = tok(batch, return_tensors="pt",
                          padding=True, truncation=True).to(device)
                out = model(**inp)
                mask = inp.attention_mask.unsqueeze(-1)
                pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
                embs.append(pooled.cpu().numpy())
        cuda_sync(device)
    E = np.concatenate(embs, axis=0)
    res["embedding_shape"] = list(E.shape)
    if is_cuda(device):
        res["esm_peak_gpu_MiB"] = round(
            torch.cuda.max_memory_allocated(device) / 2**20, 1)

    if args.save_embeddings:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        np.save(args.save_embeddings, E.astype(np.float32))
        res["embeddings_saved_to"] = str(
            pathlib.Path(args.save_embeddings).relative_to(REPO_ROOT)
            if str(args.save_embeddings).startswith(str(REPO_ROOT))
            else pathlib.Path(args.save_embeddings).name)

    res.update(_time_pca(E, args, store))
    res["stages"] = store
    return res


def _time_pca(E, args, store):
    """S2: load the pre-fitted PCA and project. Blocked if the pickle is absent.

    The load is inside the timed region because that is how it was measured for
    the published number; it is a 480x128 object and costs essentially nothing.
    """
    pca_path = pathlib.Path(args.esm_pca)
    if not pca_path.exists():
        return {"S2_pca": {
            "status": "blocked",
            "reason": (f"pre-fitted ESM PCA not found at "
                       f"{_rel(pca_path)}. It is the 480 -> 128 PCA the "
                       f"original extraction pipeline fitted on fold 1 and is "
                       f"not shipped in this repository; see docs/DATA.md. "
                       f"Pass --esm_pca to point at it.")}}
    res = {}
    with Stage("S2_pca_480_to_128", store):
        with open(pca_path, "rb") as f:
            pca = pickle.load(f)
        Z = pca.transform(E)
    res["pca_n_components"] = int(pca.n_components_)
    res["pca_n_features_in"] = int(pca.n_features_in_)
    res["pca_n_samples_fitted"] = int(pca.n_samples_)
    res["pca_output_shape"] = list(Z.shape)
    return res


def stage_pca(args):
    """S2 alone, re-timed from a cached embedding matrix.

    `--stage esm` already measures S2 in the same pass that produced the
    published number; this stage exists only to re-measure the projection
    without paying for the embedding again.
    """
    emb_path = pathlib.Path(args.embeddings) if args.embeddings else (
        OUT_DIR / "esm_embeddings.npy")
    res, store = {}, {}
    if not emb_path.exists():
        return {"status": "blocked",
                "reason": (f"no cached embedding matrix at {_rel(emb_path)}. "
                           f"Run `--stage esm --save_embeddings "
                           f"{_rel(emb_path)}` first, or pass --embeddings."),
                "stages": store}
    with Stage("S0_load_embeddings", store):
        E = np.load(emb_path)
    res["embedding_shape"] = list(E.shape)
    res["embeddings_from"] = _rel(emb_path)
    res.update(_time_pca(E, args, store))
    res["stages"] = store
    return res


# ---- S3: CTD + motif --------------------------------------------------------
# The CTD block is computed with the ORIGINAL amino-acid group definitions, not
# the corrected ones. scripts/regen_ctd_fixed.py documents three defects in the
# original partitions (Volume duplicating Polarizability, a missing cysteine in
# SecondaryStruct group 2, overlapping SolventAccessibility groups), and ships
# both sets. The original set is what produced data/final/, which is the matrix
# whose production cost is being timed, so it is the one used here.
from scripts.regen_ctd_fixed import ORIGINAL as CTD_PROPERTIES  # noqa: E402
from scripts.regen_ctd_fixed import calculate_ctd               # noqa: E402

BASIC_PAIRS = ["RR", "KK", "RK", "KR"]


def motif_single(sequence):
    """The 5 motif, 1 cleavage and 4 residue-density columns."""
    f = {}
    f["motif_R_X_R"] = 1 if re.search(r"R.R", sequence) else 0
    f["motif_RW_repeat"] = 1 if re.search(r"RW|WR", sequence) else 0
    f["motif_RGD"] = 1 if "RGD" in sequence else 0
    f["motif_C_X3_C"] = 1 if re.search(r"C...C", sequence) else 0
    f["motif_RKKR"] = 1 if "RKKR" in sequence else 0
    f["cleavage_basic_pair_count"] = sum(sequence.count(p) for p in BASIC_PAIRS)
    for aa, name in [("R", "Arg"), ("W", "Trp"), ("C", "Cys"), ("P", "Pro")]:
        f[f"dens_{name}"] = sequence.count(aa) / len(sequence)
    return f


def _ctd_chunk(seqs):
    # Empty sequences are filtered out before this point, so calculate_ctd
    # never returns its None sentinel here.
    return [calculate_ctd(s, CTD_PROPERTIES) for s in seqs]


def _motif_chunk(seqs):
    return [motif_single(s) for s in seqs]


# ---- S3: AAindex ------------------------------------------------------------
AA_LIST = "ARNDCQEGHILKMFPSTWYV"


def parse_aaindex1(path):
    """Parse the AAindex1 flat file into {accession: {residue: value}}."""
    indices = {}
    with open(path, "r") as f:
        lines = f.readlines()
    current_id = None
    for i, line in enumerate(lines):
        if line.startswith("H "):
            current_id = line.split()[1]
        elif line.startswith("I "):
            vals = lines[i + 1].split() + lines[i + 2].split()
            clean_vals = []
            for v in vals:
                try:
                    clean_vals.append(float(v))
                except ValueError:
                    clean_vals.append(np.nan)
            if len(clean_vals) == 20:
                indices[current_id] = dict(zip(AA_LIST, clean_vals))
    return indices


def aaindex_matrix(index_data):
    """(20, n_properties) matrix, NaNs replaced by the property's column mean."""
    props = list(index_data.keys())
    M = np.zeros((20, len(props)))
    for j, p in enumerate(props):
        d = index_data[p]
        for i, aa in enumerate(AA_LIST):
            M[i, j] = d.get(aa, np.nan)
    col_means = np.nanmean(M, axis=0)
    bad = np.where(np.isnan(M))
    M[bad] = np.take(col_means, bad[1])
    return props, M, col_means


def _aaindex_chunk(args):
    seqs, M, col_means = args
    aa_to_idx = {aa: i for i, aa in enumerate(AA_LIST)}
    out = np.zeros((len(seqs), M.shape[1]))
    for i, seq in enumerate(seqs):
        vi = [aa_to_idx[a] for a in seq.upper() if a in aa_to_idx]
        out[i, :] = M[vi, :].mean(axis=0) if vi else col_means
    return out


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ---- S3: modlamp arms -------------------------------------------------------
def _mod_global(seqs):
    md = _modlamp()
    g = md.GlobalDescriptor(list(seqs)); g.calculate_all()
    return np.asarray(g.descriptor)


def _mod_aac(seqs):
    md = _modlamp()
    g = md.GlobalDescriptor(list(seqs)); g.count_aa()
    return np.asarray(g.descriptor)


def _mod_moment(seqs):
    md = _modlamp()
    p = md.PeptideDescriptor(list(seqs), "eisenberg"); p.calculate_moment()
    return np.asarray(p.descriptor)


# ---- S3: driver -------------------------------------------------------------
def stage_desc(args, workers=None):
    """S3: the 202 sequence-only descriptor columns."""
    import multiprocessing as mp
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    workers = args.workers if workers is None else workers
    _modlamp()                      # fail now, not inside a worker
    np.random.seed(args.seed)
    res, store = {}, {}

    with Stage("S0_read_sequences", store):
        raw, meta = load_sequences()
    raw, subset_tag = _select(raw, args)
    res["subset"] = subset_tag
    with Stage("S3_0_clean", store):
        seqs = [clean(s) for s in raw]
        seqs = [s for s in seqs if len(s) >= 1]
    res["n_sequences_in"] = len(raw)
    res["n_sequences_clean"] = len(seqs)
    res["sequence_counts"] = meta
    res["workers"] = workers

    def chunks(xs, k):
        n = max(1, len(xs) // k + (1 if len(xs) % k else 0))
        return [xs[i:i + n] for i in range(0, len(xs), n)]

    aaindex1 = pathlib.Path(args.aaindex1)
    pool = mp.Pool(workers) if workers > 1 else None
    try:
        # S3a modlamp global descriptors (10 computed, MW dropped downstream)
        with Stage("S3a_modlamp_global", store):
            G = (np.concatenate(pool.map(_mod_global, chunks(seqs, workers)), axis=0)
                 if pool else _mod_global(seqs))
        res["modlamp_global_shape"] = list(G.shape)

        # S3b amino-acid composition
        with Stage("S3b_modlamp_aac", store):
            A = (np.concatenate(pool.map(_mod_aac, chunks(seqs, workers)), axis=0)
                 if pool else _mod_aac(seqs))
        res["aac_shape"] = list(A.shape)

        # S3c hydrophobic moment
        with Stage("S3c_modlamp_moment", store):
            Mo = (np.concatenate(pool.map(_mod_moment, chunks(seqs, workers)), axis=0)
                  if pool else _mod_moment(seqs))
        res["moment_shape"] = list(Mo.shape)

        # S3d CTD
        with Stage("S3d_ctd", store):
            parts = (pool.map(_ctd_chunk, chunks(seqs, workers)) if pool
                     else [_ctd_chunk(seqs)])
            ctd_df = pd.DataFrame([d for part in parts for d in part]).fillna(0)
        res["ctd_shape"] = list(ctd_df.shape)

        # S3e motif / cleavage / density
        with Stage("S3e_motif_cleavage_density", store):
            parts = (pool.map(_motif_chunk, chunks(seqs, workers)) if pool
                     else [_motif_chunk(seqs)])
            mo_df = pd.DataFrame([d for part in parts for d in part])
        res["motif_shape"] = list(mo_df.shape)

        # S3f AAindex1 -> 566 per-sequence means -> StandardScaler -> PCA-15
        if not aaindex1.exists():
            res["S3f_aaindex"] = {
                "status": "blocked",
                "reason": (f"AAindex1 flat file not present at {_rel(aaindex1)}. "
                           f"Download it from "
                           f"https://www.genome.jp/ftp/db/community/aaindex/aaindex1 "
                           f"or pass --aaindex1. Without it S3 stops at 187 of "
                           f"the 202 columns and the subtotal is a lower bound.")}
        else:
            res["aaindex1_sha256"] = _sha256(aaindex1)
            res["aaindex1_sha256_matches_published"] = (
                res["aaindex1_sha256"] == AAINDEX1_SHA256_PUBLISHED)
            if not res["aaindex1_sha256_matches_published"]:
                print("WARNING: the AAindex1 file differs from the release used "
                      "for the published numbers; the 15 AAIndex_PCA_* columns "
                      "may not reproduce data/final/.", flush=True)
            with Stage("S3f_1_aaindex_parse_db", store):
                props, M, col_means = aaindex_matrix(parse_aaindex1(aaindex1))
            res["aaindex_n_properties"] = len(props)
            with Stage("S3f_2_aaindex_featurize", store):
                X_aa = (np.concatenate(
                    pool.map(_aaindex_chunk,
                             [(c, M, col_means) for c in chunks(seqs, workers)]),
                    axis=0) if pool else _aaindex_chunk((seqs, M, col_means)))
            res["aaindex_raw_shape"] = list(X_aa.shape)
            # The scaler and PCA are fitted on fold 1 only, which occupies rows
            # [n_test : n_test + n_fold1] of the fixed test/fold1/fold2 order.
            # On a subset there is no fold structure, so everything is used.
            n_fit = meta.get("fold1", 32948)
            fit_slice = slice(meta.get("test", N_TEST),
                              meta.get("test", N_TEST) + n_fit)
            if args.subset or args.limit:
                fit_slice = slice(0, len(X_aa))
            with Stage("S3f_3_aaindex_scale_pca_fit", store):
                sc = StandardScaler()
                pca = PCA(n_components=15, random_state=args.seed)
                sub = X_aa[fit_slice] if len(X_aa) > fit_slice.stop else X_aa
                pca.fit(sc.fit_transform(sub))
            with Stage("S3f_4_aaindex_transform_all", store):
                Z_aa = pca.transform(sc.transform(X_aa))
            res["aaindex_pca_shape"] = list(Z_aa.shape)
    finally:
        if pool:
            pool.close()
            pool.join()

    res["n_descriptor_columns_measured"] = (
        (G.shape[1] - 1) + A.shape[1] + Mo.shape[1]
        + ctd_df.shape[1] + mo_df.shape[1]
        + (15 if aaindex1.exists() else 0))
    res["stages"] = store
    return res


# ---- S4 / S5 ----------------------------------------------------------------
def load_matrices(no_esm=False):
    from src.data import load_dataset
    Xa, Ya, fa = load_dataset(str(DATA_DIR / "final_fold1.csv"))
    Xb, Yb, fb = load_dataset(str(DATA_DIR / "final_fold2.csv"))
    Xt, Yt, ft = load_dataset(str(DATA_DIR / "final_test.csv"))
    assert fa == fb == ft, "feature columns differ between the three splits"
    X = np.vstack([Xa, Xb]); Y = np.vstack([Ya, Yb])
    feat = list(fa)
    if no_esm:
        keep = [i for i, c in enumerate(feat) if not c.startswith("ESM")]
        X, Xt = X[:, keep], Xt[:, keep]
        feat = [feat[i] for i in keep]
    return X, Y, Xt, Yt, feat


def patch_fit_mode(fit_mode):
    """Thread a TabPFN fit_mode through the strategy classes WITHOUT editing them.

    src/models/base.py::_get_tabpfn does not set fit_mode, so TabPFN uses its
    library default "fit_preprocessors", under which .fit() only fits and caches
    the preprocessors and the transformer forward pass over the 65,870-row
    context is re-run on EVERY predict_proba call. "fit_with_cache" instead
    builds the transformer key-value cache once during fit(), which is the
    configuration a screening user who scores many batches wants -- at a much
    larger resident GPU footprint. Each strategy module does
    `from src.models.base import _get_tabpfn`, so the name has to be rebound in
    every module's own namespace. Every published accuracy number used the
    default mode; this only ever changes a timing.
    """
    import src.models.base as base
    import src.models.binary_relevance as m_br
    import src.models.classifier_chain as m_cc
    import src.models.ensemble_cc as m_ecc
    import src.models.label_powerset as m_lp
    import src.models.probabilistic_cc as m_pcc
    orig = base._get_tabpfn

    def wrapped(*a, **kw):
        clf = orig(*a, **kw)
        clf.fit_mode = fit_mode
        return clf

    for mod in (base, m_br, m_cc, m_ecc, m_lp, m_pcc):
        if hasattr(mod, "_get_tabpfn"):
            mod._get_tabpfn = wrapped
    return fit_mode


def make_model(name, device, seed):
    """The published configuration per transform: 16 estimators, 8x8 for ECC."""
    from src.models import (BinaryRelevance, ClassifierChain,
                            EnsembleClassifierChain, LabelPowerset,
                            ProbabilisticClassifierChain)
    if name == "BR":
        return BinaryRelevance(device=device, n_estimators=16, seed=seed)
    if name == "CC":
        return ClassifierChain(device=device, n_estimators=16, seed=seed)
    if name == "ECC":
        return EnsembleClassifierChain(device=device, n_chains=8,
                                       n_estimators=8, seed=seed)
    if name == "LP":
        return LabelPowerset(device=device, n_estimators=16, seed=seed)
    if name == "PCC":
        return ProbabilisticClassifierChain(device=device, n_estimators=16,
                                            seed=seed)
    raise ValueError(name)


def stage_tabpfn(args, transform=None):
    """S4 context ingestion and S5 inference for one transform."""
    transform = transform or args.transform
    device = require_device(args.device, "tabpfn")
    import torch
    from src.utils import set_global_seeds
    from src.utils.metrics import fast_ap

    set_global_seeds(args.seed)
    res, store = {}, {}
    res["tabpfn_fit_mode"] = patch_fit_mode(args.fit_mode)

    if is_cuda(device):
        # Bind the CUDA context to the named card before any memory probe.
        torch.cuda.set_device(device)
        _warm = torch.zeros(1, device=device); del _warm
        torch.cuda.synchronize(device)
        props = torch.cuda.get_device_properties(device)
        res["gpu_name"] = props.name
        res["gpu_total_MiB"] = round(props.total_memory / 2**20, 1)
    with Stage("S4_0_load_feature_matrices", store):
        X, Y, Xt, Yt, feat = load_matrices(no_esm=args.no_esm)
    res.update(transform=transform, device=str(device), no_esm=args.no_esm,
               chunk_size=args.chunk_size,
               n_context=int(X.shape[0]), n_features=int(X.shape[1]),
               n_test=int(Xt.shape[0]), seed=args.seed,
               tabpfn_version=getattr(__import__("tabpfn"), "__version__", None))
    assert X.shape[0] == N_CONTEXT, f"context is {X.shape[0]}, expected {N_CONTEXT}"

    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(transform, device, args.seed)
    try:
        with Stage("S4_context_ingestion_fit", store):
            model.fit(X, Y)
            cuda_sync(device)
    except torch.cuda.OutOfMemoryError as e:
        # A real measurement outcome, not an error to hide: record and stop.
        res["status"] = "blocked"
        res["reason"] = (f"CUDA OOM during fit with fit_mode={args.fit_mode!r}, "
                         f"context {X.shape[0]}x{X.shape[1]}: {e}")
        res["stages"] = store
        return res
    if is_cuda(device):
        res["fit_peak_gpu_MiB"] = round(
            torch.cuda.max_memory_allocated(device) / 2**20, 1)

    # Marginal cost: a batch of new peptides, context already in place.
    if args.n_marginal > len(Xt):
        raise SystemExit(f"--n_marginal {args.n_marginal} exceeds the "
                         f"{len(Xt)} held-out rows available to draw from")
    idx = marginal_index(n_test=len(Xt), seed=args.seed, k=args.n_marginal)
    Xm = np.ascontiguousarray(Xt[idx])
    marg = []
    for r in range(args.marginal_reps):
        if is_cuda(device):
            torch.cuda.reset_peak_memory_stats(device)
        with Stage(f"S5_marginal_{args.n_marginal}_rep{r}", store):
            _ = model.predict_proba(Xm)
            cuda_sync(device)
        marg.append(store[f"S5_marginal_{args.n_marginal}_rep{r}"]["seconds"])
        if is_cuda(device):
            res["marginal_peak_gpu_MiB"] = round(
                torch.cuda.max_memory_allocated(device) / 2**20, 1)
    res["n_marginal"] = args.n_marginal
    res["marginal_seconds_reps"] = marg
    res["marginal_seconds_median"] = float(np.median(marg)) if marg else None

    if args.full:
        if is_cuda(device):
            torch.cuda.reset_peak_memory_stats(device)
        with Stage("S5_inference_full_test", store):
            P = np.concatenate(
                [model.predict_proba(Xt[s:s + args.chunk_size])
                 for s in range(0, len(Xt), args.chunk_size)], axis=0)
            cuda_sync(device)
        if is_cuda(device):
            res["full_test_peak_gpu_MiB"] = round(
                torch.cuda.max_memory_allocated(device) / 2**20, 1)
        res["pred_shape"] = list(P.shape)
        # Accuracy cross-check: not a timing, but it is how we know the pipeline
        # being timed is the published one.
        aps = [float(fast_ap(Yt[:, j], P[:, j])) for j in range(Yt.shape[1])]
        res["AP_per_label"] = dict(zip(LABEL_COLS, aps))
        res["mAP5"] = float(np.mean(aps))

    res["stages"] = store
    return res


# ---- assemble ---------------------------------------------------------------
# Sub-stages of S3 that a screening user pays ONCE, not per batch: parsing the
# AAindex1 database, and fitting the AAindex scaler + PCA. Everything else in S3
# is per-sequence work and so is marginal.
S3_ONE_TIME = {"S3f_1_aaindex_parse_db", "S3f_3_aaindex_scale_pca_fit"}

SUB = [("S3a_modlamp_global", "modlamp global descriptors (9 cols)"),
       ("S3b_modlamp_aac", "modlamp AAC (20 cols)"),
       ("S3c_modlamp_moment", "hydrophobic moment (1 col)"),
       ("S3d_ctd", "CTD composition/transition/distribution (147 cols)"),
       ("S3e_motif_cleavage_density", "motif + cleavage + density (10 cols)"),
       ("S3f_1_aaindex_parse_db", "AAindex1 database parse (one-time)"),
       ("S3f_2_aaindex_featurize", "AAindex per-sequence means (566 props)"),
       ("S3f_3_aaindex_scale_pca_fit", "AAindex scaler+PCA-15 fit (fold 1, one-time)"),
       ("S3f_4_aaindex_transform_all", "AAindex scale+PCA transform")]


def _rel(p):
    p = pathlib.Path(p)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return p.name


def load_stage(tag):
    """Load a stage JSON, preferring a '<tag>_quiet' re-measurement if present."""
    for t in (f"{tag}_quiet", tag):
        p = STAGE_DIR / f"{t}.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


def desc_runs(suffix):
    """The parallel and single-core descriptor runs for one subset."""
    par, one = None, None
    for p in sorted(STAGE_DIR.glob(f"desc_w*_{suffix}.json")):
        d = load_stage(p.stem)
        if d is None:
            continue
        w = int(d.get("workers", 1))
        if w <= 1:
            one = d
        elif par is None or w > int(par.get("workers", 1)):
            par = d
    return par, one


def sec(d, key):
    return d["stages"][key]["seconds"] if d and key in d.get("stages", {}) else None


def load1m(d, key):
    """(loadavg_1m before, loadavg_1m after) for a stage, or (None, None)."""
    if not d or key not in d.get("stages", {}):
        return None, None
    st = d["stages"][key]
    return (st["load_before"]["cpu"]["loadavg_1m"],
            st["load_after"]["cpu"]["loadavg_1m"])


def quality(d, key, clean_max, contended_max):
    """Grade a stage by the 1-minute load average recorded around it."""
    a, b = load1m(d, key)
    if a is None or b is None:
        return None
    m = max(a, b)
    if m < clean_max:
        return "clean"
    if m < contended_max:
        return (f"mildly contended (1-min load {a:.1f} -> {b:.1f}; "
                "a few percent high at most)")
    return (f"HEAVILY CONTENDED (1-min load {a:.1f} -> {b:.1f}); "
            "an upper bound, NOT a clean measurement")


def benchmark_timings(path):
    """Mean OOF / fit / inference seconds, and mAP-5, per transform.

    READ from scripts/evaluate.py's own artefact, not measured here. These are
    the seconds the manuscript's end-to-end and out-of-fold threshold-pass
    figures are built from, taken at evaluate.py's inference chunk size, which
    differs from this script's --chunk_size. Returns None if absent.
    """
    path = pathlib.Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    meta = payload.get("run_metadata", {})
    out = {}
    for strat, per_seed in payload.get("results", {}).items():
        seeds = sorted(per_seed)
        keys = ("oof_time_s", "train_time_s", "infer_time_s", "macro_ap")
        cols = {k: [per_seed[s].get(k) for s in seeds] for k in keys}
        if any(v is None for vals in cols.values() for v in vals):
            continue
        # A wall-clock of 0.0 is a placeholder, not a measurement:
        # scripts/collate_benchmark.py writes zeros when it regenerates the
        # benchmark from cached probabilities without re-timing anything.
        # Averaging those in would publish a fabricated end-to-end figure.
        if any(float(v) <= 0.0 for k in ("oof_time_s", "train_time_s",
                                         "infer_time_s") for v in cols[k]):
            continue
        out[strat] = {
            "seeds": [int(s) for s in seeds],
            "oof_s_mean": float(np.mean(cols["oof_time_s"])),
            "fit_s_mean": float(np.mean(cols["train_time_s"])),
            "infer_s_mean": float(np.mean(cols["infer_time_s"])),
            "mAP5_mean": float(np.mean(cols["macro_ap"])),
            "mAP5_std": float(np.std(cols["macro_ap"])),
        }
    return {"_source": _rel(path),
            "_chunk_size": meta.get("chunk_size"),
            "_oof_splits": meta.get("oof_splits"),
            "per_transform": out} if out else None


def assemble(args):
    """Build result.json and result.csv from the per-stage measurements."""
    out = {"_provenance": {
        "generated_at": datetime.datetime.now().isoformat(),
        "generated_by": "scripts/pipeline_timing.py --stage assemble",
        "all_timings": ("wall-clock, measured by this script's own stages; "
                        "nothing extrapolated"),
        "read_not_measured": ("entries whose key carries a _READ suffix, or "
                              "whose block names its source file, were read "
                              "from an artefact written by another script"),
        "blocked_convention": ("a stage that could not run is written as "
                               "{'status': 'blocked', 'reason': ...} and is "
                               "left without a number"),
        "measurement_quality": (
            f"stages are graded from the 1-minute load average recorded "
            f"immediately before and after them: clean below "
            f"{args.load_clean_max}, mildly contended below "
            f"{args.load_contended_max}, heavily contended above. Calibrated "
            f"for a 48-logical-core host with an idle load of about 1.3."),
        "seed": args.seed,
    }}
    recs = []

    def add(stage, step, resource, kind, n, sec_par, sec_one, d=None, key=None):
        """One row of the stage table, with the load it was measured under."""
        a, b = load1m(d, key) if d else (None, None)
        recs.append({"stage": stage, "step": step, "resource": resource,
                     "one_time_or_marginal": kind, "n_items": n,
                     "seconds_parallel": sec_par, "seconds_single_core": sec_one,
                     "load_1m_before": a, "load_1m_after": b,
                     "measurement_quality": (
                         quality(d, key, args.load_clean_max,
                                 args.load_contended_max) if d else None)})

    esm = load_stage("esm_full")
    pca_only = load_stage("pca_full")
    desc_par, desc_one = desc_runs("full")
    n_corpus = ((esm or {}).get("n_sequences")
                or (desc_par or desc_one or {}).get("n_sequences_in"))
    out["n_sequences"] = n_corpus

    # -- S1 / S2, all sequences ----------------------------------------------
    if esm:
        for k in ("esm_checkpoint", "esm_precision", "esm_batch_size",
                  "esm_hidden_size", "esm_n_params", "esm_peak_gpu_MiB",
                  "length_stats", "sequence_counts"):
            if k in esm:
                out[k] = esm[k]
        out["s0_read_sequences_s"] = sec(esm, "S0_read_sequences")
        out["s1_esm_model_load_s_ONE_TIME"] = sec(esm, "S1a_esm_model_load")
        out["s1_esm_embed_s"] = sec(esm, "S1b_esm_embed")
        add("S1", "ESM-2 embedding", "GPU", "per-corpus", n_corpus,
            sec(esm, "S1b_esm_embed"), sec(esm, "S1b_esm_embed"),
            esm, "S1b_esm_embed")

    s2_src = esm if sec(esm, "S2_pca_480_to_128") is not None else pca_only
    out["s2_pca_480_to_128_s"] = sec(s2_src, "S2_pca_480_to_128")
    if out["s2_pca_480_to_128_s"] is None:
        out["s2_pca_480_to_128"] = (esm or {}).get("S2_pca", {
            "status": "blocked",
            "reason": "no ESM or PCA stage run found under "
                      f"{_rel(STAGE_DIR)}"})
    else:
        add("S2", "PCA projection 480 -> 128", "CPU", "per-corpus", n_corpus,
            out["s2_pca_480_to_128_s"], out["s2_pca_480_to_128_s"],
            s2_src, "S2_pca_480_to_128")

    # -- S3, parallel and single core ----------------------------------------
    tot_par = tot_one = None
    if desc_par or desc_one:
        acc_par = acc_one = 0.0
        for k, label in SUB:
            a, b = sec(desc_par, k), sec(desc_one, k)
            out[f"s3_{k}_parallel_s"] = a
            out[f"s3_{k}_single_core_s"] = b
            acc_par += a or 0
            acc_one += b or 0
            add("S3", label, "CPU", "per-corpus", n_corpus, a, b,
                desc_par or desc_one, k)
        tot_par = round(acc_par, 3) if desc_par else None
        tot_one = round(acc_one, 3) if desc_one else None
        out["s3_descriptors_202_parallel_s"] = tot_par
        out["s3_descriptors_202_single_core_s"] = tot_one
        src = desc_par or desc_one
        out["s3_n_descriptor_columns"] = src.get("n_descriptor_columns_measured")
        out["s3_workers_parallel"] = (desc_par or {}).get("workers")
        out["s3_aaindex1_sha256"] = src.get("aaindex1_sha256")
        if "S3f_aaindex" in src:
            # S3f could not run: the subtotal is a lower bound, not 202 columns.
            out["s3f_aaindex"] = src["S3f_aaindex"]
        add("S3", "-- descriptor block subtotal --", "CPU", "per-corpus",
            n_corpus, tot_par, tot_one)

    # The 330-column subtotal is only a subtotal if S1, S2 and S3 all ran: a
    # blocked sub-stage leaves it undefined rather than silently short.
    #
    # Checking that tot_* is a number is NOT enough. When S3f (AAindex) is
    # blocked, S3 still returns a time -- the time for 187 columns, not 202 --
    # and adding it to S1 and S2 would publish a "330-column" figure that is
    # short by 15 columns. So require the measured descriptor count to be the
    # full 202 and no sub-stage to be flagged blocked.
    n_desc = out.get("s3_n_descriptor_columns")
    s3_complete = (n_desc == 202) and ("s3f_aaindex" not in out)
    feat_par = feat_one = None
    if (out.get("s1_esm_embed_s") is not None
            and out.get("s2_pca_480_to_128_s") is not None
            and s3_complete
            and (tot_par is not None or tot_one is not None)):
        base = out["s1_esm_embed_s"] + out["s2_pca_480_to_128_s"]
        feat_par = round(base + tot_par, 3) if tot_par is not None else None
        feat_one = round(base + tot_one, 3) if tot_one is not None else None
        out["featurisation_total_330_parallel_s"] = feat_par
        out["featurisation_total_330_single_core_s"] = feat_one
        add("S1-S3", "== FEATURISATION SUBTOTAL, all 330 columns ==",
            "GPU+CPU", "per-corpus", n_corpus, feat_par, feat_one)
    else:
        out["featurisation_total_330"] = {
            "status": "blocked",
            "reason": ("S1, S2 and S3 did not all produce a measurement in "
                       "this results directory, so there is no 330-column "
                       "subtotal to state")}

    # -- S4 / S5, per transform, measured here -------------------------------
    out["transforms"] = {}
    for t in TRANSFORMS:
        d = load_stage(f"tabpfn_{t}_full")
        if not d or d.get("status") == "blocked":
            out["transforms"][t] = {
                "status": "blocked",
                "reason": (d or {}).get("reason", "run not present under "
                                                  f"{_rel(STAGE_DIR)}")}
            add("S4", f"context ingestion / fit ({t})", "GPU",
                "one-time (cacheable)", N_CONTEXT, None, None)
            continue
        e = {
            "n_context": d["n_context"], "n_features": d["n_features"],
            "n_test": d["n_test"], "chunk_size": d["chunk_size"],
            # An artefact written before the key existed used the TabPFN
            # library default, which is what the published numbers used.
            "tabpfn_fit_mode": d.get("tabpfn_fit_mode") or "fit_preprocessors",
            "tabpfn_version": d.get("tabpfn_version"),
            "s4_context_ingestion_fit_s": sec(d, "S4_context_ingestion_fit"),
            "fit_peak_gpu_MiB": d.get("fit_peak_gpu_MiB"),
            "s5_inference_full_test_s": sec(d, "S5_inference_full_test"),
            "full_test_peak_gpu_MiB": d.get("full_test_peak_gpu_MiB"),
            "s5_marginal_seconds_reps": d.get("marginal_seconds_reps"),
            "s5_marginal_seconds_median": d.get("marginal_seconds_median"),
            "marginal_peak_gpu_MiB": d.get("marginal_peak_gpu_MiB"),
            "n_marginal": d.get("n_marginal"),
            "mAP5_full_test": d.get("mAP5"),
            "AP_per_label_full_test": d.get("AP_per_label"),
        }
        nm = d.get("n_marginal") or MARGINAL_N
        add("S4", f"context ingestion / fit ({t}, {e['n_context']:,} reference "
                  f"peptides)", "GPU", "one-time (cacheable)", e["n_context"],
            e["s4_context_ingestion_fit_s"], e["s4_context_ingestion_fit_s"],
            d, "S4_context_ingestion_fit")
        add("S5", f"inference ({t}, full test fold, chunk_size "
                  f"{e['chunk_size']})", "GPU", "per-batch", e["n_test"],
            e["s5_inference_full_test_s"], e["s5_inference_full_test_s"],
            d, "S5_inference_full_test")
        add("S5", f"inference ({t}, {nm:,} new peptides, median of reps)",
            "GPU", "per-batch", nm, e["s5_marginal_seconds_median"],
            e["s5_marginal_seconds_median"], d, f"S5_marginal_{nm}_rep0")
        if feat_par is not None and e["s5_inference_full_test_s"] is not None:
            tp = (feat_par + e["s4_context_ingestion_fit_s"]
                  + e["s5_inference_full_test_s"])
            e["end_to_end_this_session_parallel_s"] = round(tp, 3)
            if feat_one is not None:
                e["end_to_end_this_session_single_core_s"] = round(
                    feat_one + e["s4_context_ingestion_fit_s"]
                    + e["s5_inference_full_test_s"], 3)
            add("TOTAL", f"== {t}: sequences in -> test-fold predictions out, "
                         f"measured end to end in this results directory ==",
                "GPU+CPU", "S1+S2+S3+S4+S5", n_corpus, round(tp, 3),
                e.get("end_to_end_this_session_single_core_s"))
        out["transforms"][t] = e

    # -- the cached-context arm and the no-ESM arm ---------------------------
    for tag, key in [("tabpfn_BR_fit_with_cache_marginalonly", "BR_fit_with_cache"),
                     ("tabpfn_BR_noesm_full", "BR_no_esm")]:
        d = load_stage(tag)
        if not d or d.get("status") == "blocked":
            out[key] = {"status": "blocked",
                        "reason": (d or {}).get(
                            "reason", "arm not run; see the Usage block")}
            continue
        out[key] = {
            "n_features": d["n_features"],
            "tabpfn_fit_mode": d.get("tabpfn_fit_mode"),
            "s4_context_ingestion_fit_s": sec(d, "S4_context_ingestion_fit"),
            "fit_peak_gpu_MiB": d.get("fit_peak_gpu_MiB"),
            "s5_marginal_seconds_reps": d.get("marginal_seconds_reps"),
            "s5_marginal_seconds_median": d.get("marginal_seconds_median"),
            "marginal_peak_gpu_MiB": d.get("marginal_peak_gpu_MiB"),
            "s5_inference_full_test_s": sec(d, "S5_inference_full_test"),
            "mAP5_full_test": d.get("mAP5"),
            "AP_per_label_full_test": d.get("AP_per_label"),
        }
        nm = d.get("n_marginal") or MARGINAL_N
        label = ("BR, fit_mode=fit_with_cache" if key == "BR_fit_with_cache"
                 else f"BR, {d['n_features']} features, no ESM block")
        add("S4", f"context ingestion / fit ({label})", "GPU",
            "one-time (cacheable)", d["n_context"],
            out[key]["s4_context_ingestion_fit_s"],
            out[key]["s4_context_ingestion_fit_s"], d,
            "S4_context_ingestion_fit")
        add("S5", f"inference ({label}, {nm:,} new peptides)", "GPU",
            "per-batch", nm, out[key]["s5_marginal_seconds_median"],
            out[key]["s5_marginal_seconds_median"], d,
            f"S5_marginal_{nm}_rep0")
        if out[key]["s5_inference_full_test_s"] is not None:
            add("S5", f"inference ({label}, full test fold)", "GPU",
                "per-batch", d["n_test"],
                out[key]["s5_inference_full_test_s"],
                out[key]["s5_inference_full_test_s"], d,
                "S5_inference_full_test")
            if tot_par is not None and key == "BR_no_esm":
                # No ESM block: featurisation is the descriptor block alone.
                tp = (tot_par + out[key]["s4_context_ingestion_fit_s"]
                      + out[key]["s5_inference_full_test_s"])
                out[key]["end_to_end_parallel_s"] = round(tp, 3)
                add("TOTAL", "== BR without the ESM block: sequences in -> "
                             "test-fold predictions out ==", "GPU+CPU",
                    "S3+S4+S5", n_corpus, round(tp, 3),
                    (round(tot_one + out[key]["s4_context_ingestion_fit_s"]
                           + out[key]["s5_inference_full_test_s"], 3)
                     if tot_one is not None else None))

    # -- featurisation of a new peptide batch: the marginal half -------------
    e1k = load_stage("esm_test1000")
    d1k_par, d1k_one = desc_runs("test1000")

    def desc_marginal(d):
        if not d:
            return None
        return round(sum(sec(d, k) or 0 for k, _ in SUB
                         if k not in S3_ONE_TIME), 4)

    m = {
        "esm_embed_s": sec(e1k, "S1b_esm_embed"),
        "esm_model_load_s_ONE_TIME": sec(e1k, "S1a_esm_model_load"),
        "pca_s": sec(e1k, "S2_pca_480_to_128"),
        "descriptors_parallel_s": desc_marginal(d1k_par),
        "descriptors_single_core_s": desc_marginal(d1k_one),
        "note": ("the AAindex1 database parse and the AAindex scaler+PCA fit "
                 "are EXCLUDED: a screening user loads the fitted objects, so "
                 "those are one-time costs, not per-batch ones"),
        "measurement_quality": quality(e1k, "S1b_esm_embed",
                                       args.load_clean_max,
                                       args.load_contended_max),
    }
    out["marginal_featurisation"] = m

    # -- the headline: cost of screening a batch of new peptides -------------
    fe = (m["esm_embed_s"] or 0) + (m["pca_s"] or 0)
    d48, d1 = m["descriptors_parallel_s"], m["descriptors_single_core_s"]
    head = {"_definition": (
        "wall-clock to take a batch of NEW peptide sequences to five calibrated "
        "probabilities each, with the reference context ALREADY ingested: "
        "featurisation + inference. Excludes every one-time cost -- the S4 fit, "
        "the ESM model load, the AAindex database parse and the AAindex PCA fit.")}

    def _head(inf_s, feat_par_s, feat_one_s, **extra):
        """A featurisation + inference pair. A missing half stays None."""
        def _tot(f):
            return None if (f is None or inf_s is None) else round(f + inf_s, 3)
        e = {"featurisation_s_parallel": (None if feat_par_s is None
                                          else round(feat_par_s, 3)),
             "featurisation_s_single_core": (None if feat_one_s is None
                                             else round(feat_one_s, 3)),
             "inference_s": None if inf_s is None else round(inf_s, 3),
             "total_s_parallel": _tot(feat_par_s),
             "total_s_single_core": _tot(feat_one_s)}
        e.update(extra)
        return e

    has_esm_marginal = m["esm_embed_s"] is not None and m["pca_s"] is not None
    f_par = fe + d48 if (has_esm_marginal and d48 is not None) else None
    f_one = fe + d1 if (has_esm_marginal and d1 is not None) else None
    if not has_esm_marginal:
        head["_featurisation_blocked"] = (
            "no marginal ESM/PCA measurement in this results directory; run "
            "`--stage esm --subset test1000`. Only the no-ESM arm, which does "
            "not need it, can be completed.")
    for t, e in out["transforms"].items():
        if e.get("status") == "blocked" or e.get("s5_marginal_seconds_median") is None:
            continue
        head[t] = _head(e["s5_marginal_seconds_median"], f_par, f_one,
                        tabpfn_fit_mode=e.get("tabpfn_fit_mode"))
    c = out.get("BR_fit_with_cache")
    if c and c.get("status") != "blocked":
        head["BR_fit_with_cache"] = _head(
            c["s5_marginal_seconds_median"], f_par, f_one,
            tabpfn_fit_mode="fit_with_cache",
            one_time_fit_s=c["s4_context_ingestion_fit_s"],
            one_time_fit_peak_gpu_MiB=c["fit_peak_gpu_MiB"])
    n = out.get("BR_no_esm")
    if n and n.get("status") != "blocked":
        # No ESM block: S1 and S2 drop out of featurisation entirely.
        head["BR_no_esm"] = _head(n["s5_marginal_seconds_median"], d48, d1,
                                  tabpfn_fit_mode=n.get("tabpfn_fit_mode"))
    out["headline_per_new_batch"] = head

    # -- end-to-end as the manuscript states it (read, not measured here) ----
    bt = benchmark_timings(args.benchmark_json)
    if bt is None:
        out["end_to_end_with_benchmark_timings_READ"] = {
            "status": "blocked",
            "reason": (f"no per-seed benchmark timings at "
                       f"{_rel(args.benchmark_json)}. Run "
                       f"`python scripts/evaluate.py` first, or pass "
                       f"--benchmark_json.")}
    else:
        blk = {
            "_definition": (
                "the featurisation subtotal measured here plus the fit and "
                "inference seconds scripts/evaluate.py recorded, averaged over "
                "its seeds. This is the combination the manuscript quotes as "
                "the end-to-end cost. The out-of-fold threshold pass is also "
                "evaluate.py's and is NOT measured by this script."),
            "_caveat": (
                "evaluate.py's fit and inference seconds come from a separate "
                "run at its own inference chunk size, so they are NOT "
                "interchangeable with the s4/s5 seconds this script measures "
                "under 'transforms'. Do not mix the two."),
            "_fit_infer_source": bt["_source"],
            "_fit_infer_chunk_size": bt["_chunk_size"],
            "_oof_splits": bt["_oof_splits"],
            "_featurisation_s": feat_par,
        }
        for t, v in bt["per_transform"].items():
            blk[t] = {
                "seeds": v["seeds"],
                "fit_s_mean_READ": round(v["fit_s_mean"], 3),
                "infer_s_mean_READ": round(v["infer_s_mean"], 3),
                "oof_threshold_pass_s_mean_READ": round(v["oof_s_mean"], 3),
                "end_to_end_s": (round(feat_par + v["fit_s_mean"]
                                       + v["infer_s_mean"], 1)
                                 if feat_par is not None else None),
                # The manuscript's end-to-end figure is built on the PARALLEL
                # featurisation subtotal. A single-core-only run (--workers 1)
                # populates feat_one but not feat_par, so the figure is left
                # undefined rather than quietly rebased on a different
                # measurement. Say why, instead of emitting a bare null that
                # reads like a missing input file.
                **({} if feat_par is not None else {
                    "end_to_end_s_status": "blocked",
                    "end_to_end_s_reason": (
                        "no parallel featurisation subtotal; re-run the "
                        "descriptor stage with --workers > 1. The single-core "
                        f"subtotal is {feat_one} s and is NOT the basis of the "
                        "manuscript's figure." if feat_one is not None else
                        "no featurisation subtotal was measured at all"),
                }),
            }
            # Accuracy cross-check: not a timing, but it is how we know the
            # pipeline that was timed is the published one.
            e = out["transforms"].get(t, {})
            if e.get("mAP5_full_test") is not None:
                blk[t]["mAP5_crosscheck"] = {
                    "mAP5_this_timing_run": round(e["mAP5_full_test"], 5),
                    "mAP5_benchmark_mean_READ": round(v["mAP5_mean"], 5),
                    "mAP5_benchmark_std_READ": round(v["mAP5_std"], 5),
                }
            if feat_par is not None:
                add("TOTAL", f"== {t}: end-to-end as the manuscript quotes it "
                             f"(featurisation measured here + fit/infer read "
                             f"from {bt['_source']}) ==", "GPU+CPU",
                    "S1+S2+S3 measured + fit/infer read", n_corpus,
                    blk[t]["end_to_end_s"], None)
                add("OOF", f"out-of-fold threshold pass ({t}; READ from "
                           f"{bt['_source']}, not measured here)", "GPU",
                    "one-time, binary calls only", N_CONTEXT,
                    blk[t]["oof_threshold_pass_s_mean_READ"], None)
        out["end_to_end_with_benchmark_timings_READ"] = blk

    # -- the no-ESM accuracy trade-off, measured on the full test fold -------
    brf = load_stage("tabpfn_BR_full")
    n = out.get("BR_no_esm", {})
    if brf and brf.get("mAP5") is not None and n.get("mAP5_full_test") is not None:
        out["no_esm_tradeoff_full_test_fold"] = {
            "note": ("measured here on the FULL test fold, BR, one seed. Quote "
                     "this for the accuracy cost of dropping the ESM block, in "
                     "preference to the leave-one-group-out arm of "
                     "scripts/feature_group_attribution.py: that arm scores a "
                     "stratified subsample which keeps every Antiparasitic "
                     "positive, so its prevalence is inflated and its mAP-5 is "
                     "optimistic, chiefly through the Antiparasitic term."),
            "mAP5_with_esm_330_features": brf["mAP5"],
            "mAP5_without_esm_202_features": n["mAP5_full_test"],
            "drop_mAP5": round(brf["mAP5"] - n["mAP5_full_test"], 6),
            "AP_per_label_with_esm": brf.get("AP_per_label"),
            "AP_per_label_without_esm": n.get("AP_per_label_full_test"),
            "time_saved_in_featurisation_s": round(
                (out.get("s1_esm_embed_s") or 0)
                + (out.get("s2_pca_480_to_128_s") or 0), 3),
        }

    # -- hardware and settings, probed, not hardcoded ------------------------
    hw = {
        "cpu_cores_logical": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "descriptor_workers_parallel": out.get("s3_workers_parallel"),
        "descriptor_workers_single": 1 if desc_one else None,
        "esm_checkpoint": out.get("esm_checkpoint"),
        "esm_batch_size": out.get("esm_batch_size"),
        "esm_precision": out.get("esm_precision"),
        "esm_padding": ("dynamic per batch; sequences NOT length-sorted, as in "
                        "the original generator"),
        "esm_peak_gpu_MiB": out.get("esm_peak_gpu_MiB"),
        "gpu_probe": gpu_probe(),
        "load_at_assembly": cpu_probe(),
    }
    if brf:
        hw["gpu_name"] = brf.get("gpu_name")
        hw["gpu_total_MiB_torch"] = brf.get("gpu_total_MiB")
        hw["tabpfn_version"] = brf.get("tabpfn_version")
        hw["tabpfn_chunk_size"] = brf.get("chunk_size")
        hw["tabpfn_n_estimators"] = "16 (BR/LP/CC/PCC); 8 chains x 8 (ECC)"
        hw["fit_peak_gpu_MiB_BR"] = brf.get("fit_peak_gpu_MiB")
        hw["full_test_peak_gpu_MiB_BR"] = brf.get("full_test_peak_gpu_MiB")
    c = out.get("BR_fit_with_cache", {})
    if c.get("fit_peak_gpu_MiB"):
        hw["fit_with_cache_peak_gpu_MiB_BR"] = c["fit_peak_gpu_MiB"]
        hw["fit_with_cache_memory_warning"] = (
            "the cached-context arm holds the whole transformer key-value "
            "cache resident; any claim about its marginal cost has to carry "
            "this footprint with it, and it does not fit on a small card.")
    out["hardware_and_settings"] = hw

    # -- ESCAPE's side of the comparison: no number exists -------------------
    out["escape_structure_prediction_cost"] = {
        "status": "blocked",
        "reason": ("no runtime, wall-clock, GPU-hour or hardware figure for "
                   "the structure-prediction step is stated by the ESCAPE "
                   "paper (arXiv:2511.04814), its repository "
                   "(github.com/BCV-Uniandes/ESCAPE), or anything under "
                   "external/escape/ or data/escape_repro/ here. The paper's "
                   "only compute statement covers training its own baseline "
                   "(one NVIDIA A100, batch size 64, 100 epochs). Structures "
                   "come from UniProt/PDB where available (2,086 peptides, "
                   "2.5% of ESCAPE) and otherwise from RoseTTAFold and "
                   "AlphaFold3, with no per-predictor counts and no cost. NO "
                   "NUMBER IS GIVEN HERE BECAUSE NONE WAS FOUND IN A SOURCE."),
        "what_can_honestly_be_said": (
            "the qualitative asymmetry only: ESCAPE's published pipeline "
            "starts from precomputed distance matrices its authors "
            "distribute, so applying it to NEW peptides means running "
            "RoseTTAFold or AlphaFold3 at a cost neither source quantifies, "
            "while the pipeline timed here starts from the sequence string."),
    }

    # -- the marginal featurisation rows -------------------------------------
    n_batch = (e1k or d1k_par or d1k_one or {}).get("n_sequences") or \
        (d1k_par or d1k_one or {}).get("n_sequences_in")
    if m["esm_embed_s"] is not None:
        add("S1", "ESM-2 embedding (new peptide batch)", "GPU", "per-batch",
            n_batch, m["esm_embed_s"], m["esm_embed_s"], e1k, "S1b_esm_embed")
    if m["pca_s"] is not None:
        add("S2", "PCA projection 480 -> 128 (new peptide batch)", "CPU",
            "per-batch", n_batch, m["pca_s"], m["pca_s"], e1k,
            "S2_pca_480_to_128")
    if d48 is not None or d1 is not None:
        add("S3", "descriptor block (new peptide batch, one-time sub-stages "
                  "excluded)", "CPU", "per-batch", n_batch, d48, d1)

    # -- write ---------------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "result.json").write_text(json.dumps(out, indent=2, default=str))
    df = pd.DataFrame(recs)
    df.to_csv(OUT_DIR / "result.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(df.to_string(index=False))
    print(f"\nwrote {OUT_DIR / 'result.json'} and {OUT_DIR / 'result.csv'}")
    return out


# ---- __main__ ---------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True,
                   choices=["esm", "pca", "desc", "tabpfn", "assemble", "all"])
    p.add_argument("--device", default=None,
                   help="Accelerator for S1 and S4/S5, e.g. cuda:0 or cpu. "
                        "Required for --stage esm/tabpfn/all; there is no "
                        "default card.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Seeds torch, numpy, every TabPFN classifier, the "
                        "AAindex PCA and the draw of the marginal batch.")
    # S1 / S2
    p.add_argument("--esm_checkpoint", default=DEFAULT_ESM_CHECKPOINT,
                   help="Hugging Face id or local path of the ESM-2 checkpoint.")
    p.add_argument("--esm_batch", type=int, default=ESM_BATCH)
    p.add_argument("--hf_offline", action="store_true",
                   help="Set HF_HUB_OFFLINE=1, as the published run did: the "
                        "checkpoint was read from a local cache, not downloaded.")
    p.add_argument("--esm_pca", default=str(DEFAULT_ESM_PCA),
                   help="Pre-fitted 480 -> 128 PCA pickle (fitted on fold 1 by "
                        "the original extraction pipeline; see docs/DATA.md). "
                        f"Default {_rel(DEFAULT_ESM_PCA)}.")
    p.add_argument("--save_embeddings", default=None,
                   help="Write the ESM embedding matrix here so --stage pca "
                        "can re-time the projection alone.")
    p.add_argument("--embeddings", default=None,
                   help="Cached embedding matrix for --stage pca.")
    # S3
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                   help="Descriptor worker processes. The published parallel "
                        "number used 48; the single-core comparison uses 1.")
    p.add_argument("--aaindex1", default=str(DEFAULT_AAINDEX1),
                   help="AAindex1 flat file from GenomeNet. Default "
                        f"{_rel(DEFAULT_AAINDEX1)}. Absent -> S3f is blocked.")
    # S4 / S5
    p.add_argument("--transform", default="BR", choices=TRANSFORMS)
    p.add_argument("--transforms", nargs="+", default=TRANSFORMS,
                   choices=TRANSFORMS,
                   help="Transforms to time under --stage all.")
    p.add_argument("--chunk_size", type=int, default=20000,
                   help="Inference chunk. 20000 exceeds the test fold, so the "
                        "whole fold goes through as one chunk.")
    p.add_argument("--no_esm", action="store_true",
                   help="Drop the 128 ESM columns, leaving the 202 descriptors.")
    p.add_argument("--full", action=argparse.BooleanOptionalAction, default=True,
                   help="Also time inference over the full test fold and "
                        "report its mAP-5 as an accuracy cross-check.")
    p.add_argument("--marginal_reps", type=int, default=3)
    p.add_argument("--n_marginal", type=int, default=MARGINAL_N,
                   help="Size of the seeded new-peptide batch.")
    p.add_argument("--fit_mode", default="fit_preprocessors",
                   choices=["fit_preprocessors", "low_memory", "fit_with_cache"],
                   help="TabPFN fit mode. The published numbers used the "
                        "library default, fit_preprocessors.")
    # subsets
    p.add_argument("--limit", type=int, default=None,
                   help="Time only the first N sequences (smoke test).")
    p.add_argument("--subset", default=None, choices=["test1000"],
                   help="Time the seeded new-peptide batch instead of the corpus.")
    p.add_argument("--tag", default=None, help="Override the output stage name.")
    # assemble
    p.add_argument("--benchmark_json",
                   default=str(REPO_ROOT / "results" / "benchmark_all_seeds.json"),
                   help="Per-seed OOF/fit/inference seconds and mAP-5 from "
                        "scripts/evaluate.py. Supplies the end-to-end and "
                        "out-of-fold figures the manuscript quotes, which this "
                        "script does not measure itself.")
    p.add_argument("--load_clean_max", type=float, default=6.0,
                   help="1-minute load average below which a stage is graded "
                        "clean. Calibrated for a 48-logical-core host.")
    p.add_argument("--load_contended_max", type=float, default=12.0,
                   help="Above this a stage is graded heavily contended and "
                        "its time is an upper bound, not a measurement.")
    return p.parse_args()


def _tag_for(args, stage, transform=None, workers=None):
    if args.tag:
        return args.tag
    sub = args.subset or (f"limit{args.limit}" if args.limit else "full")
    if stage == "esm":
        return f"esm_{sub}"
    if stage == "pca":
        return f"pca_{sub}"
    if stage == "desc":
        return f"desc_w{args.workers if workers is None else workers}_{sub}"
    t = transform or args.transform
    return (f"tabpfn_{t}" + ("_noesm" if args.no_esm else "")
            + ("" if args.fit_mode == "fit_preprocessors" else f"_{args.fit_mode}")
            + ("_full" if args.full else "_marginalonly"))


def run_stage(args, stage, transform=None, workers=None):
    t0 = time.time()
    if stage == "esm":
        res = stage_esm(args)
    elif stage == "pca":
        res = stage_pca(args)
    elif stage == "desc":
        res = stage_desc(args, workers=workers)
    elif stage == "tabpfn":
        res = stage_tabpfn(args, transform=transform)
    else:
        raise ValueError(stage)
    tag = _tag_for(args, stage, transform=transform, workers=workers)
    res["_meta"] = {
        "tag": tag,
        "generated_by": "scripts/pipeline_timing.py",
        "argv": sys.argv[1:],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_total_seconds": round(time.time() - t0, 3),
        "python": platform.python_version(),
        "seed": args.seed,
    }
    save(tag, res)
    return res


def main():
    args = parse_args()
    if args.stage == "all":
        require_device(args.device, "all")
        if args.tag:
            raise SystemExit("--tag names one stage output and cannot be used "
                             "with --stage all, which writes several")
        run_stage(args, "esm")
        run_stage(args, "desc", workers=args.workers)
        if args.workers > 1:
            # The single-core pass is the comparison the descriptor block needs.
            run_stage(args, "desc", workers=1)
        for t in args.transforms:
            run_stage(args, "tabpfn", transform=t)
        assemble(args)
    elif args.stage == "assemble":
        assemble(args)
    else:
        run_stage(args, args.stage)


if __name__ == "__main__":
    with RunLogger(
        script_name="pipeline_timing.py",
        log_dir=REPO_ROOT / "logs",
        sample_interval_s=30.0,
        extra_meta={"argv": sys.argv[1:]},
    ):
        main()
