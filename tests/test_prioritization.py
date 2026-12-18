"""
Unit tests for the next-assay prioritisation utilities
(src/utils/prioritization.py) and for the permuted-control invariant that
scripts/pu_next_assay.py depends on.

The permuted control was corrected during revision. These tests pin down both
the mechanism of the original defect and the invariant the correction restores,
so neither can regress silently.
"""
import pathlib
import sys

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pu_next_assay import L, candidates_for, degenerate_mask
from src.utils.prioritization import (
    combo_matrix,
    condition_joint,
    condition_joint_multi,
    rank_of_target,
)


def _random_joint(n, n_labels, seed=0):
    """Row-normalised posterior over all 2^L label combinations."""
    rng = np.random.RandomState(seed)
    return rng.dirichlet(np.ones(2 ** n_labels), size=n)


# ── conditioning ──────────────────────────────────────────────────────────────

def test_conditioning_forces_revealed_label_to_one():
    """
    This is the mechanism behind the defect the revision corrected: a label that
    has been conditioned on comes back with a posterior of 1.0, so if it is left
    in the candidate list it is ranked first by construction.

    The marginalisation is a renormalise-then-matrix-multiply, so the result is
    1.0 to within a couple of units in the last place rather than bit-exactly
    1.0 (measured worst case over this grid: < 1e-15). That is far above any
    genuine probability, so the ranking consequence is unaffected.
    """
    joint = _random_joint(16, L, seed=1)
    for j in range(L):
        marg = condition_joint_multi(joint, {j: 1}, L)
        assert marg[:, j] == pytest.approx(1.0, abs=1e-15)


def test_condition_joint_matches_condition_joint_multi():
    joint = _random_joint(8, L, seed=2)
    for j in range(L):
        a = condition_joint(joint, j, L, revealed_value=1)
        b = condition_joint_multi(joint, {j: 1}, L)
        assert np.allclose(a, b)


def test_conditioning_on_two_labels_forces_both():
    joint = _random_joint(8, L, seed=3)
    marg = condition_joint_multi(joint, {0: 1, 2: 1}, L)
    assert marg[:, 0] == pytest.approx(1.0, abs=1e-15)
    assert marg[:, 2] == pytest.approx(1.0, abs=1e-15)


def test_empty_conditioning_returns_unconditional_marginals():
    joint = _random_joint(8, L, seed=4)
    combos = combo_matrix(L).astype(np.float64)
    assert np.allclose(condition_joint_multi(joint, {}, L), joint @ combos)


def test_degenerate_row_falls_back_to_uniform_not_nan():
    """A row with no mass on any consistent combination must not produce NaN."""
    joint = np.zeros((2, 2 ** L))
    joint[0, 0] = 1.0           # all-zero profile only; inconsistent with y_1 = 1
    joint[1] = 1.0 / (2 ** L)
    marg = condition_joint_multi(joint, {1: 1}, L)
    assert np.isfinite(marg).all()
    assert marg[:, 1] == pytest.approx(1.0, abs=1e-15)


# ── the permuted-control invariant ────────────────────────────────────────────

def test_candidates_exclude_every_conditioned_label():
    """The correction: an arm never ranks a label it conditioned on."""
    observed = np.array([[0], [1], [2], [3]], dtype=np.int64)
    cands = candidates_for(observed, len(observed))
    for row, obs in zip(cands, observed):
        assert set(obs.tolist()).isdisjoint(set(row.tolist()))


def test_true_and_permuted_arms_get_equal_sized_candidate_sets():
    """
    Equal candidate-set size is what makes the control comparable: the chance
    level is then identical and the arms differ only in WHICH label was revealed.
    """
    for m in (1, 2):
        true_obs = np.array([[0, 1][:m]] * 5, dtype=np.int64)
        donor_obs = np.array([[2, 3][:m]] * 5, dtype=np.int64)
        assert (candidates_for(true_obs, 5).shape
                == candidates_for(donor_obs, 5).shape
                == (5, L - m))


def test_candidates_for_reproduces_the_true_arm_candidate_list():
    """
    Applied to the true revealed set, candidates_for must agree with the list
    build_scenarios() produces. scripts/pu_next_assay.py asserts this at run time.
    """
    observed = np.array([[1], [0], [3]], dtype=np.int64)
    expected = np.array([[j for j in range(L) if j not in set(o.tolist())]
                         for o in observed], dtype=np.int64)
    assert np.array_equal(candidates_for(observed, len(observed)), expected)


def test_degenerate_mask_flags_a_target_inside_its_own_conditioning_set():
    observed = np.array([[0], [1], [2]], dtype=np.int64)
    targets = np.array([0, 3, 3])
    assert degenerate_mask(observed, targets).tolist() == [True, False, False]


def test_leaving_a_conditioned_label_in_the_candidate_set_ranks_it_first():
    """
    The defect, demonstrated end to end. Conditioning on a donor label and then
    ranking the TRUE arm's candidate set leaves the donor label in the list at a
    posterior of 1.0, where it takes rank 1 and the real target cannot.
    """
    joint = _random_joint(32, L, seed=5)
    donor, target = 0, 3
    true_observed = [1]                       # what the peptide itself revealed
    true_candidates = [j for j in range(L) if j not in true_observed]

    marg = condition_joint_multi(joint, {donor: 1}, L)
    scores_broken = marg[:, true_candidates]
    tpos = np.full(len(joint), true_candidates.index(target))
    assert np.all(rank_of_target(scores_broken, tpos) > 1)

    fixed_candidates = [j for j in range(L) if j != donor]
    scores_fixed = marg[:, fixed_candidates]
    tpos_fixed = np.full(len(joint), fixed_candidates.index(target))
    assert np.any(rank_of_target(scores_fixed, tpos_fixed) == 1)


# ── ranking ───────────────────────────────────────────────────────────────────

def test_rank_of_target_is_one_based_and_counts_strictly_better_scores():
    scores = np.array([[0.1, 0.9, 0.5], [0.9, 0.1, 0.5]])
    assert rank_of_target(scores, np.array([0, 0])).tolist() == [3, 1]


def test_rank_of_target_awards_rank_one_on_a_tie():
    """
    Documented behaviour, relied on by the tie bookkeeping in
    scripts/pu_next_assay.py, which also reports a conservative variant.
    """
    scores = np.array([[0.5, 0.5, 0.2]])
    assert rank_of_target(scores, np.array([0])).tolist() == [1]
