"""Unit tests for bed_math.py."""

from __future__ import annotations

import numpy as np
import pytest

from bed_math import (
    apply_oracle_noise,
    bayes_update,
    compute_eig_class_marginalized,
    compute_eig_hypothesis,
    marginalize_class_posteriors,
    normalize_class_priors,
)
from models import VERDICT_CLASSES, Hypothesis


def _make_standard_hypotheses() -> list[Hypothesis]:
    """Build the standard K=8 (2, 3, 2, 1) class-stratified hypothesis set."""
    return [
        Hypothesis(id="S1", verdict_class="Supported", description="S1"),
        Hypothesis(id="S2", verdict_class="Supported", description="S2"),
        Hypothesis(id="R1", verdict_class="Refuted", description="R1"),
        Hypothesis(id="R2", verdict_class="Refuted", description="R2"),
        Hypothesis(id="R3", verdict_class="Refuted", description="R3"),
        Hypothesis(id="C1", verdict_class="Conflicting Evidence/Cherrypicking", description="C1"),
        Hypothesis(id="C2", verdict_class="Conflicting Evidence/Cherrypicking", description="C2"),
        Hypothesis(id="N1", verdict_class="Not Enough Evidence", description="N1"),
    ]


def test_normalize_class_priors_sums_to_one_and_splits_evenly() -> None:
    hyps = _make_standard_hypotheses()
    priors = normalize_class_priors(hyps)

    assert priors.shape == (8,)
    assert np.isclose(priors.sum(), 1.0, atol=1e-12)

    # Check individual hypothesis priors: 0.25 / K_c
    expected = np.array(
        [0.125, 0.125, 0.25 / 3, 0.25 / 3, 0.25 / 3, 0.125, 0.125, 0.25],
        dtype=np.float64,
    )
    assert np.allclose(priors, expected, atol=1e-12)

    # Check marginalized class priors are exactly 0.25 each
    class_priors = marginalize_class_posteriors(priors, [h.verdict_class for h in hyps])
    for cls in VERDICT_CLASSES:
        assert np.isclose(class_priors[cls], 0.25, atol=1e-12)
    assert np.isclose(sum(class_priors.values()), 1.0, atol=1e-12)


def test_uniform_likelihood_rows_produce_zero_eig() -> None:
    hyps = _make_standard_hypotheses()
    priors = normalize_class_priors(hyps)
    classes = [h.verdict_class for h in hyps]

    uniform_lik = np.full((len(hyps), 4), 0.25, dtype=np.float64)
    assert np.isclose(compute_eig_hypothesis(priors, uniform_lik), 0.0, atol=1e-12)
    assert np.isclose(
        compute_eig_class_marginalized(priors, classes, uniform_lik), 0.0, atol=1e-12
    )

    # Identical non-uniform rows across all hypotheses should also yield EIG == 0.0
    identical_peaked = np.tile(np.array([0.7, 0.1, 0.1, 0.1]), (len(hyps), 1))
    assert np.isclose(compute_eig_hypothesis(priors, identical_peaked), 0.0, atol=1e-12)
    assert np.isclose(
        compute_eig_class_marginalized(priors, classes, identical_peaked), 0.0, atol=1e-12
    )


def test_perfectly_separating_deterministic_rows_produce_two_bits_eig() -> None:
    # 4 equiprobable hypotheses (1 per verdict class), each deterministically producing a unique outcome.
    classes = list(VERDICT_CLASSES)
    priors = normalize_class_priors(classes)
    identity_lik = np.eye(4, dtype=np.float64)

    eig_hyp = compute_eig_hypothesis(priors, identity_lik)
    eig_cls = compute_eig_class_marginalized(priors, classes, identity_lik)

    assert np.isclose(eig_hyp, 2.0, atol=1e-12)
    assert np.isclose(eig_cls, 2.0, atol=1e-12)

    # Also verify with K=8 stratified hypotheses where every hypothesis in class c deterministically outputs bucket c.
    hyps = _make_standard_hypotheses()
    priors_8 = normalize_class_priors(hyps)
    classes_8 = [h.verdict_class for h in hyps]
    class_to_col = {cls: i for i, cls in enumerate(VERDICT_CLASSES)}
    lik_8 = np.zeros((8, 4), dtype=np.float64)
    for row_idx, cls in enumerate(classes_8):
        lik_8[row_idx, class_to_col[cls]] = 1.0

    assert np.isclose(compute_eig_hypothesis(priors_8, lik_8), 2.0, atol=1e-12)
    assert np.isclose(
        compute_eig_class_marginalized(priors_8, classes_8, lik_8), 2.0, atol=1e-12
    )


def test_within_class_split_has_positive_hypothesis_eig_and_zero_class_eig() -> None:
    """A question that only distinguishes hypotheses within each class gives I(C; Y|x) == 0."""
    classes = ["Supported", "Supported", "Refuted", "Refuted"]
    priors = normalize_class_priors(classes)  # [0.25, 0.25, 0.25, 0.25]

    # Within BOTH Supported and Refuted, half predict A and half predict B.
    # Therefore p(y | Supported) == [0.5, 0.5, 0, 0] == p(y | Refuted) => I(C; Y|x) == 0.
    # Meanwhile each individual hypothesis is deterministic => I(Theta; Y|x) == 1.0 bit.
    lik = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    eig_hyp = compute_eig_hypothesis(priors, lik)
    eig_cls = compute_eig_class_marginalized(priors, classes, lik)

    assert np.isclose(eig_hyp, 1.0, atol=1e-12)
    assert np.isclose(eig_cls, 0.0, atol=1e-12)
    assert eig_cls <= eig_hyp


def test_bayes_update_matches_hand_calculated_posteriors() -> None:
    # Hand calculation:
    # priors = [0.2, 0.3, 0.5]
    # likelihood_col = [0.8, 0.4, 0.1]
    # unnormalized = [0.16, 0.12, 0.05] -> sum = 0.33
    # posterior = [16/33, 12/33, 5/33]
    priors = np.array([0.2, 0.3, 0.5], dtype=np.float64)
    likelihood_col = np.array([0.8, 0.4, 0.1], dtype=np.float64)

    posterior = bayes_update(priors, likelihood_col)
    expected = np.array([16.0 / 33.0, 12.0 / 33.0, 5.0 / 33.0], dtype=np.float64)

    assert np.allclose(posterior, expected, atol=1e-12)
    assert np.isclose(posterior.sum(), 1.0, atol=1e-12)


def test_bayes_update_zero_evidence_falls_back_to_prior() -> None:
    priors = np.array([0.25, 0.75], dtype=np.float64)
    zero_lik = np.array([0.0, 0.0], dtype=np.float64)

    posterior = bayes_update(priors, zero_lik)
    assert np.allclose(posterior, priors, atol=1e-12)


def test_apply_oracle_noise_prevents_single_miss_collapse() -> None:
    # Deterministic 4-class identity likelihood: [S->A, R->B, C->C, N->D]
    priors = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    ideal = np.eye(4, dtype=np.float64)

    noisy = apply_oracle_noise(ideal, p_miss=0.12, epsilon=0.04)
    assert np.allclose(noisy.sum(axis=1), 1.0, atol=1e-12)
    # Non-NEI rows get 0.12 + 0.01 = 0.13 on D; NEI gets 0.84 + 0.12 + 0.01 = 0.97 on D.
    assert np.allclose(noisy[:, 3], [0.13, 0.13, 0.13, 0.97], atol=1e-12)

    # One retrieval miss (bucket D) should NOT cross 0.85 confidence threshold.
    post_after_one_miss = bayes_update(priors, noisy[:, 3])
    assert post_after_one_miss[3] < 0.85
    assert post_after_one_miss[1] > 0.05

    # Two consecutive misses SHOULD cross 0.85 for Not Enough Evidence.
    post_after_two_misses = bayes_update(post_after_one_miss, noisy[:, 3])
    assert post_after_two_misses[3] > 0.85
