"""Mathematical primitives for Class-Stratified Bayesian Experimental Design (BED)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from models import VERDICT_CLASSES, Hypothesis

_EPS = 1e-15


def _extract_class_labels(hypotheses_or_classes: Sequence[Hypothesis | str]) -> list[str]:
    labels: list[str] = []
    for item in hypotheses_or_classes:
        if isinstance(item, Hypothesis):
            labels.append(item.verdict_class)
        else:
            labels.append(str(item))
    return labels


def _validate_priors(priors: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(priors, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("priors must be a non-empty 1D array.")
    if np.any(arr < -_EPS):
        raise ValueError("priors cannot contain negative values.")
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("priors must sum to a positive value.")
    return arr / total


def _validate_likelihood_matrix(
    likelihood_matrix: Sequence[Sequence[float]] | np.ndarray,
    num_hypotheses: int,
) -> np.ndarray:
    mat = np.asarray(likelihood_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != num_hypotheses:
        raise ValueError(
            f"likelihood_matrix must have shape ({num_hypotheses}, num_outcomes), got {mat.shape}."
        )
    if np.any(mat < -_EPS):
        raise ValueError("likelihood_matrix cannot contain negative values.")
    mat = np.clip(mat, 0.0, None)
    row_sums = mat.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("Each row of likelihood_matrix must sum to a positive value.")
    return mat / row_sums


def entropy_bits(probs: Sequence[float] | np.ndarray) -> float:
    """Compute Shannon entropy H(p) = -sum_i p_i log2(p_i) in bits."""
    p = np.asarray(probs, dtype=np.float64)
    p = p[p > _EPS]
    if p.size == 0:
        return 0.0
    total = float(p.sum())
    if total <= 0.0:
        return 0.0
    p = p / total
    return float(-np.sum(p * np.log2(p)))


def normalize_class_priors(hypotheses: Sequence[Hypothesis | str]) -> np.ndarray:
    """Assign equal prior mass to each verdict class and split evenly within each class.

    For the standard 4 AVeriTeC classes, each class receives exactly 0.25 probability mass,
    divided uniformly among the hypotheses belonging to that class.
    """
    if not hypotheses:
        raise ValueError("hypotheses must be non-empty.")

    labels = _extract_class_labels(hypotheses)
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    # Equal prior across all present classes (0.25 each when all 4 classes are present).
    class_mass = 1.0 / len(counts)
    priors = np.array([class_mass / counts[label] for label in labels], dtype=np.float64)
    # Normalize to eliminate floating-point drift.
    return priors / priors.sum()


def compute_eig_hypothesis(
    priors: Sequence[float] | np.ndarray,
    likelihood_matrix: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    """Compute hypothesis-level Expected Information Gain I(Theta; Y | x) in bits.

    EIG = H[p(y | x)] - sum_theta p(theta) * H[p(y | theta, x)]
    """
    p_theta = _validate_priors(priors)
    lik = _validate_likelihood_matrix(likelihood_matrix, p_theta.size)

    marginal_y = p_theta @ lik
    h_marginal = entropy_bits(marginal_y)

    cond_entropies = np.array([entropy_bits(row) for row in lik], dtype=np.float64)
    expected_cond_h = float(np.dot(p_theta, cond_entropies))

    eig = h_marginal - expected_cond_h
    return max(0.0, float(eig))


def compute_eig_class_marginalized(
    priors: Sequence[float] | np.ndarray,
    classes: Sequence[str],
    likelihood_matrix: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    """Compute class-marginalized Expected Information Gain I(C; Y | x) in bits.

    First marginalizes hypothesis likelihoods within each verdict class c:
        p(y | c, x) = (sum_{theta in c} p(theta) * p(y | theta, x)) / p(c)
    Then computes:
        I(C; Y | x) = H[p(y | x)] - sum_c p(c) * H[p(y | c, x)]
    """
    p_theta = _validate_priors(priors)
    if len(classes) != p_theta.size:
        raise ValueError("classes must have the same length as priors.")
    lik = _validate_likelihood_matrix(likelihood_matrix, p_theta.size)

    marginal_y = p_theta @ lik
    h_marginal = entropy_bits(marginal_y)

    unique_classes = list(dict.fromkeys(classes))
    expected_cond_h = 0.0
    for cls_name in unique_classes:
        mask = np.array([c == cls_name for c in classes], dtype=bool)
        p_c = float(p_theta[mask].sum())
        if p_c <= _EPS:
            continue
        # Class-marginalized likelihood p(y | c, x)
        p_y_given_c = (p_theta[mask] @ lik[mask]) / p_c
        expected_cond_h += p_c * entropy_bits(p_y_given_c)

    eig = h_marginal - expected_cond_h
    return max(0.0, float(eig))


def bayes_update(
    priors: Sequence[float] | np.ndarray,
    likelihood_col: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute posterior p(theta | y) proportional to p(theta) * p(y | theta, x)."""
    p_theta = _validate_priors(priors)
    lik = np.asarray(likelihood_col, dtype=np.float64)
    if lik.ndim != 1 or lik.size != p_theta.size:
        raise ValueError(
            f"likelihood_col must have length {p_theta.size}, got {lik.shape}."
        )
    if np.any(lik < -_EPS):
        raise ValueError("likelihood_col cannot contain negative values.")
    lik = np.clip(lik, 0.0, None)

    unnormalized = p_theta * lik
    evidence = float(unnormalized.sum())
    if evidence <= _EPS:
        # Fallback cleanly to prior if all likelihoods underflow to zero.
        return p_theta.copy()
    return unnormalized / evidence


def apply_oracle_noise(
    likelihood_matrix: Sequence[Sequence[float]] | np.ndarray,
    p_miss: float = 0.0,
    epsilon: float = 0.0,
    miss_col: int = 3,
) -> np.ndarray:
    """Apply a noisy-oracle observation channel to an idealized likelihood matrix.

    Models two real-world oracle error sources:
    - With probability `p_miss`, retrieval misses and the oracle emits bucket D (`miss_col`).
    - With probability `epsilon`, the answer mapper confuses buckets uniformly (`epsilon / K`).
    - Otherwise (`1 - p_miss - epsilon`), the oracle emits the idealized likelihood row.

    Every output row remains a valid probability distribution summing to 1.0.
    """
    mat = np.asarray(likelihood_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"likelihood_matrix must be a non-empty 2D array, got {mat.shape}.")
    if p_miss < 0.0 or epsilon < 0.0 or (p_miss + epsilon) > 1.0:
        raise ValueError(
            f"Require p_miss >= 0, epsilon >= 0, and p_miss + epsilon <= 1 (got {p_miss}, {epsilon})."
        )
    if not (0 <= miss_col < mat.shape[1]):
        raise ValueError(f"miss_col {miss_col} out of range for {mat.shape[1]} outcomes.")

    clean = _validate_likelihood_matrix(mat, mat.shape[0])
    if p_miss == 0.0 and epsilon == 0.0:
        return clean

    num_outcomes = clean.shape[1]
    noisy = (1.0 - p_miss - epsilon) * clean + (epsilon / num_outcomes)
    noisy[:, miss_col] += p_miss
    return noisy / noisy.sum(axis=1, keepdims=True)


def marginalize_class_posteriors(
    posteriors: Sequence[float] | np.ndarray,
    classes: Sequence[str],
) -> dict[str, float]:
    """Sum hypothesis posteriors into verdict class posteriors."""
    p_theta = _validate_priors(posteriors)
    if len(classes) != p_theta.size:
        raise ValueError("classes must have the same length as posteriors.")

    # Preserve canonical AVeriTeC order first, then any custom class labels.
    ordered_classes: list[str] = [c for c in VERDICT_CLASSES if c in classes]
    for c in classes:
        if c not in ordered_classes:
            ordered_classes.append(c)

    result: dict[str, float] = {c: 0.0 for c in ordered_classes}
    for prob, cls_name in zip(p_theta.tolist(), classes):
        result[cls_name] += float(prob)
    return result
