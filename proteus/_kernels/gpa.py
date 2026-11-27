"""Numerical functions extracted without changing their implementation."""
import numpy as np


def fit_gpa(configurations, weights, max_iterations, tolerance):
    configurations = np.asarray(configurations, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights /= weights.sum()
    centers = [
        np.sum(weights[:, None] * configuration, axis=0)
        for configuration in configurations
    ]
    centered = [
        configuration - center
        for configuration, center in zip(configurations, centers)
    ]
    scales = [
        np.sqrt(np.sum(weights * np.sum(configuration**2, axis=1)))
        for configuration in centered
    ]
    if min(scales) <= tolerance:
        return None
    normalized = [
        configuration / scale
        for configuration, scale in zip(centered, scales)
    ]
    consensus = normalized[0].copy()
    for _ in range(max_iterations):
        aligned = []
        for configuration in normalized:
            U, _, Vt = np.linalg.svd(
                configuration.T @ (weights[:, None] * consensus),
                full_matrices=False,
            )
            aligned.append(configuration @ (U @ Vt))
        updated = np.mean(aligned, axis=0)
        updated -= np.sum(weights[:, None] * updated, axis=0)
        consensus_scale = np.sqrt(
            np.sum(weights * np.sum(updated**2, axis=1))
        )
        if consensus_scale <= tolerance:
            return None
        updated /= consensus_scale
        change = np.linalg.norm(updated - consensus)
        consensus = updated
        if change < tolerance:
            break
    rotations = []
    aligned = []
    for configuration in normalized:
        U, _, Vt = np.linalg.svd(
            configuration.T @ (weights[:, None] * consensus),
            full_matrices=False,
        )
        rotation = U @ Vt
        rotations.append(rotation)
        aligned.append(configuration @ rotation)
    consensus_unit = consensus / np.maximum(
        np.linalg.norm(consensus, axis=1, keepdims=True), tolerance
    )
    gpa_fit_cosine = np.mean([
        np.sum(weights * np.sum(
            configuration
            / np.maximum(
                np.linalg.norm(configuration, axis=1, keepdims=True), tolerance
            )
            * consensus_unit,
            axis=1,
        ))
        for configuration in aligned
    ])
    gpa_disparity = np.mean([
        np.sum(weights * np.sum((configuration - consensus) ** 2, axis=1))
        for configuration in aligned
    ])
    return list(zip(centers, scales, rotations)), {
        "gpa_fit_cosine": float(gpa_fit_cosine),
        "gpa_disparity": float(gpa_disparity),
    }

def map_space(values, source_transform, target_transform, tolerance):
    source_center, source_scale, source_rotation = source_transform
    target_center, target_scale, target_rotation = target_transform
    common = (values - source_center) / source_scale @ source_rotation
    mapped = common @ target_rotation.T * target_scale + target_center
    return mapped / np.maximum(
        np.linalg.norm(mapped, axis=1, keepdims=True), tolerance
    )

def retrieval_metrics(predictions, targets, candidates, truth_ids, batch_size):
    ranks = []
    for start in range(0, len(predictions), batch_size):
        stop = min(start + batch_size, len(predictions))
        scores = predictions[start:stop] @ candidates.T
        truth_scores = scores[np.arange(stop - start), truth_ids[start:stop]]
        ties = np.isclose(scores, truth_scores[:, None], rtol=1e-7, atol=1e-8)
        greater = np.sum((scores > truth_scores[:, None]) & ~ties, axis=1)
        ranks.extend(1.0 + greater + (np.sum(ties, axis=1) - 1.0) / 2.0)
    ranks = np.asarray(ranks)
    return {
        "cosine": float(np.mean(np.sum(predictions * targets, axis=1))),
        "l2": float(np.mean(np.linalg.norm(predictions - targets, axis=1))),
        "mean_rank": float(ranks.mean()),
        "mrr": float(np.mean(1.0 / ranks)),
        "hit_at_1": float(np.mean(ranks <= 1)),
        "hit_at_5": float(np.mean(ranks <= 5)),
        "hit_at_10": float(np.mean(ranks <= 10)),
    }
