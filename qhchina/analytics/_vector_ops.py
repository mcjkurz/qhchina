"""
Internal vector math utilities used by analytics models.

This module is intentionally plotting-free so it can be safely imported by
training/inference code without pulling visualization dependencies.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity

__all__ = [
    "cosine_similarity",
    "cosine_distance",
    "most_similar",
    "align_vectors",
]


def cosine_similarity(
    v1: np.ndarray | list[float],
    v2: np.ndarray | list[float],
) -> float | np.ndarray:
    """
    Compute cosine similarity between vectors.

    If v1 and v2 are single vectors, computes similarity between them.
    If either is a matrix of vectors, uses sklearn's implementation.
    Returns 0.0 if either vector has zero norm.

    Example:
        >>> from qhchina.analytics.vectors import cosine_similarity
        >>> mountain = [0.9, 0.1, 0.3]   # toy word vectors
        >>> peak = [0.8, 0.2, 0.4]
        >>> tea = [0.1, 0.9, 0.2]
        >>> round(cosine_similarity(mountain, peak), 3)
        0.984
        >>> round(cosine_similarity(mountain, tea), 3)
        0.271

        Two matrices give all pairwise similarities (rows of the first
        against rows of the second):

        >>> cosine_similarity([mountain, tea], [peak, tea]).round(3)
        array([[0.984, 0.271],
               [0.4  , 1.   ]])
    """
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)

    if v1.ndim == 1 and v2.ndim == 1:
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    return sklearn_cosine_similarity(v1, v2)


def cosine_distance(
    v1: np.ndarray | list[float],
    v2: np.ndarray | list[float],
) -> float | np.ndarray:
    """
    Compute cosine distance between vectors (1 - cosine_similarity).

    Example:
        >>> from qhchina.analytics.vectors import cosine_distance
        >>> mountain = [0.9, 0.1, 0.3]   # toy word vectors
        >>> tea = [0.1, 0.9, 0.2]
        >>> round(cosine_distance(mountain, tea), 3)
        0.729
    """
    return 1.0 - cosine_similarity(v1, v2)


def most_similar(
    target_vector: np.ndarray,
    vectors: list[np.ndarray] | np.ndarray,
    labels: list[str] | None = None,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "cosine",
    top_n: int | None = None,
) -> list[tuple[str | int, float]]:
    """
    Find vectors most similar to target_vector using selected metric.

    Args:
        target_vector: The vector to compare against.
        vectors: Candidate vectors, as a list of vectors or a 2D array (one per row).
        labels: Names for the candidate vectors. If None, results use row indices.
        metric: 'cosine' (default) or a function ``f(a, b) -> float`` where
            higher values mean more similar.
        top_n: Number of results to return. If None, returns all candidates.

    Returns:
        List of (label or index, similarity) tuples, most similar first.

    Raises:
        ValueError: If metric is not 'cosine' or a callable, or if the number of
            labels does not match the number of vectors.

    Example:
        >>> import numpy as np
        >>> from qhchina.analytics.vectors import most_similar
        >>> words = ["山", "峰", "岭", "茶", "水"]
        >>> vectors = np.array([      # toy word vectors
        ...     [0.9, 0.1, 0.3],
        ...     [0.8, 0.2, 0.4],
        ...     [0.85, 0.05, 0.45],
        ...     [0.1, 0.9, 0.2],
        ...     [0.3, 0.4, 0.9],
        ... ])
        >>> for word, score in most_similar(vectors[0], vectors[1:], labels=words[1:], top_n=3):
        ...     print(word, round(score, 3))
        岭 0.985
        峰 0.984
        水 0.591

        Any function of two vectors can serve as the metric; higher means more similar:

        >>> closeness = lambda a, b: -np.linalg.norm(a - b)   # negative Euclidean distance
        >>> most_similar(vectors[0], vectors[1:], labels=words[1:], metric=closeness, top_n=1)[0][0]
        '岭'
    """
    if not isinstance(vectors, np.ndarray):
        vectors = np.array(vectors)

    if callable(metric):
        similarity_func = metric
    elif metric == "cosine":
        similarity_func = None
    else:
        raise ValueError("metric must be 'cosine' or a callable function")

    if similarity_func is None:
        target_2d = np.asarray(target_vector).reshape(1, -1)
        similarities = sklearn_cosine_similarity(target_2d, vectors).ravel().tolist()
    else:
        similarities = [similarity_func(target_vector, vec) for vec in vectors]

    if labels:
        if len(labels) != len(vectors):
            raise ValueError("Number of labels must match number of vectors")
        pairs = list(zip(labels, similarities))
    else:
        pairs = list(enumerate(similarities))

    sorted_pairs = sorted(pairs, key=lambda x: x[1], reverse=True)
    if top_n is not None:
        return sorted_pairs[:top_n]
    return sorted_pairs


def align_vectors(
    source_vectors: np.ndarray,
    target_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align source vectors with target vectors using Procrustes analysis.

    Returns a tuple of (aligned_vectors, transformation_matrix).

    Example:
        Vectors from two separately trained models live in different coordinate
        systems. Here the later space is the earlier one rotated by 60 degrees:

        >>> import numpy as np
        >>> from qhchina.analytics.vectors import align_vectors
        >>> earlier = np.array([[0.9, 0.1, 0.3], [0.1, 0.9, 0.2], [0.3, 0.4, 0.9], [0.5, 0.5, 0.1]])
        >>> c, s = np.cos(np.pi / 3), np.sin(np.pi / 3)
        >>> rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        >>> later = earlier @ rotation
        >>> aligned, transform = align_vectors(later, earlier)
        >>> np.allclose(aligned, earlier)
        True
        >>> transform.shape
        (3, 3)
    """
    source_centered = source_vectors - np.mean(source_vectors, axis=0)
    target_centered = target_vectors - np.mean(target_vectors, axis=0)

    covariance = np.dot(target_centered.T, source_centered)
    u, _, vt = np.linalg.svd(covariance)
    rotation = np.dot(u, vt)
    aligned_vectors = np.dot(source_vectors, rotation.T)
    return aligned_vectors, rotation
