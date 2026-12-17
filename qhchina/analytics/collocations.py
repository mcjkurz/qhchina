import logging
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy import sparse

from ..helpers.stats import apply_p_value_correction, VALID_CORRECTIONS
from ..helpers.texts import iter_batches, build_vocab_from_iter
from .cython_ext.statistics import batch_fisher_exact

logger = logging.getLogger("qhchina.analytics.collocations")


__all__ = [
    'find_collocates',
    'cooc_matrix',
    'plot_collocates',
    'kwic',
    'ngram_frequencies',
    'compare_collocates',
    'FilterOptions',
    'CoocMatrix',
]

try:
    from .cython_ext.collocations import (
        calculate_cooc_matrix,
        calculate_window_counts_batch,
        calculate_sentence_counts_batch,
    )
    CYTHON_AVAILABLE = True
except ImportError:
    CYTHON_AVAILABLE = False
    calculate_cooc_matrix = None
    calculate_window_counts_batch = None
    calculate_sentence_counts_batch = None
    logger.warning("Cython extensions not available; using slower Python fallback.")


_VALID_RETURN_TYPES = {"dataframe", "list"}


def _resolve_return_type(return_type: str) -> str:
    """Validate and normalize return type."""
    if not isinstance(return_type, str):
        raise ValueError("return_type must be 'dataframe' or 'list'")
    if return_type not in _VALID_RETURN_TYPES:
        raise ValueError(
            f"Invalid return_type '{return_type}'. "
            f"Valid options are: {_VALID_RETURN_TYPES}"
        )
    return return_type


class CoocMatrix:
    """
    Co-occurrence matrix with numpy-like indexing by word or index.
    
    Indexing:
    
    - ``matrix[w]`` or ``matrix[i]`` → 1D row vector, shape ``(V,)``
    - ``matrix[w1, w2]`` or ``matrix[i, j]`` → scalar ``int``
    - ``matrix[[w1, w2]]`` → 2D row submatrix, shape ``(N, V)``
    - ``matrix[w, :]`` → 1D row vector, shape ``(V,)``
    - ``matrix[:, w]`` → 1D column vector, shape ``(V,)``
    - ``matrix[:, [w1, w2]]`` → 2D column submatrix, shape ``(V, N)``
    
    Internally stores data as a scipy sparse CSR matrix for memory efficiency.
    
    Attributes:
        vocab (list[str]): List of vocabulary words in index order.
        word_to_index (dict[str, int]): Mapping from words to matrix indices.
        index_to_word (dict[int, str]): Mapping from matrix indices to words.
        shape (tuple[int, int]): Shape of the matrix (vocab_size, vocab_size).
        nnz (int): Number of non-zero entries.
    
    Example:
        >>> matrix = cooc_matrix(documents, horizon=5)
        >>> matrix["fox", "dog"]
        42
        >>> matrix["fox"]                          # 1D row vector
        array([0, 0, 10, 8, 42, ...])
        >>> matrix[["fox", "dog"]]                 # 2D submatrix
        array([[0, 0, 10, ...], [0, 3, 0, ...]])
        >>> df = matrix.to_dataframe()
        >>> arr = matrix.to_dense()
    """
    
    def __init__(
        self, 
        matrix: sparse.csr_matrix, 
        vocab_list: list[str], 
        word_to_index: dict[str, int]
    ):
        """
        Initialize CoocMatrix.
        
        Args:
            matrix: scipy CSR sparse matrix containing co-occurrence counts.
            vocab_list: List of vocabulary words in index order.
            word_to_index: Dictionary mapping words to their matrix indices.
        """
        self._matrix = matrix
        self._vocab = vocab_list
        self._w2i = word_to_index
        self._i2w = {i: w for w, i in word_to_index.items()}
    
    def _resolve_index(self, key) -> int:
        """Convert a word string or int to a matrix index."""
        if isinstance(key, str):
            if key not in self._w2i:
                raise KeyError(f"Word '{key}' not in vocabulary")
            return self._w2i[key]
        elif isinstance(key, (int, np.integer)):
            if key < 0 or key >= len(self._vocab):
                raise IndexError(f"Index {key} out of range [0, {len(self._vocab)})")
            return int(key)
        else:
            raise TypeError(f"Index must be str or int, got {type(key).__name__}")
    
    def _resolve_indices(self, keys: list) -> list[int]:
        """Convert a list of word strings or ints to matrix indices."""
        return [self._resolve_index(k) for k in keys]
    
    def __getitem__(self, key):
        """
        Numpy-like indexing for co-occurrence lookups.
        
        - ``matrix["fox"]`` → 1D row vector, shape ``(V,)``
        - ``matrix["fox", "dog"]`` → scalar (int for counts, float for PPMI)
        - ``matrix[["fox", "dog"]]`` → 2D row submatrix, shape ``(N, V)``
        - ``matrix["fox", :]`` → 1D row vector, shape ``(V,)``
        - ``matrix[:, "dog"]`` → 1D column vector, shape ``(V,)``
        - ``matrix[:, ["fox", "dog"]]`` → 2D column submatrix, shape ``(V, N)``
        
        Returns:
            int for single cell, np.ndarray for vector/submatrix lookups.
        """
        if not isinstance(key, tuple):
            if isinstance(key, list):
                indices = self._resolve_indices(key)
                return self._matrix[indices].toarray()
            idx = self._resolve_index(key)
            return self._matrix.getrow(idx).toarray().ravel()
        
        if len(key) != 2:
            raise IndexError("Index must be a single key or a pair (row, col)")
        
        row_key, col_key = key
        row_is_slice = isinstance(row_key, slice) and row_key == slice(None)
        col_is_slice = isinstance(col_key, slice) and col_key == slice(None)
        
        if row_is_slice and isinstance(col_key, list):
            indices = self._resolve_indices(col_key)
            return self._matrix[:, indices].toarray()
        if row_is_slice:
            idx = self._resolve_index(col_key)
            return self._matrix.getcol(idx).toarray().ravel()
        if col_is_slice:
            if isinstance(row_key, list):
                indices = self._resolve_indices(row_key)
                return self._matrix[indices].toarray()
            idx = self._resolve_index(row_key)
            return self._matrix.getrow(idx).toarray().ravel()
        
        val = self._matrix[self._resolve_index(row_key), self._resolve_index(col_key)]
        return val.item() if hasattr(val, 'item') else val
    
    def get(self, row_key, col_key, default: int | float = 0):
        """
        Get a co-occurrence count with a default value for missing pairs.
        
        Args:
            row_key: Row word or index.
            col_key: Column word or index.
            default: Value to return if the pair is not found or out of vocabulary.
        
        Returns:
            Co-occurrence count, or default if not found.

        Example:
            The class example above uses a placeholder corpus, so this one is
            self-contained: four short invented sentences, with the vocabulary limited
            to five words (note that the vocabulary is stored in sorted order):

            >>> from qhchina.analytics import cooc_matrix
            >>> docs = [
            ...     ["画师", "在", "古寺", "喝", "茶"],
            ...     ["渡船", "沿", "河", "运", "茶"],
            ...     ["画师", "坐", "渡船", "过", "河"],
            ...     ["古寺", "钟声", "传", "过", "河"],
            ... ]
            >>> matrix = cooc_matrix(docs, horizon=2, vocab=["画师", "古寺", "茶", "河", "渡船"])
            >>> matrix.vocab
            ['古寺', '河', '渡船', '画师', '茶']

            >>> matrix.get("河", "渡船")
            2
            >>> matrix.get("画师", "钟声")              # 钟声 is not in the vocabulary
            0
            >>> matrix.get("画师", "青崖", default=None) is None
            True
        """
        try:
            return self[row_key, col_key]
        except (KeyError, IndexError):
            return default
    
    def to_dense(self) -> np.ndarray:
        """
        Convert to a dense NumPy array.
        
        Warning: This may use significant memory for large vocabularies.
        
        Returns:
            2D numpy array of shape (vocab_size, vocab_size).

        Example:
            The class example above uses a placeholder corpus, so this one is
            self-contained: four short invented sentences, with the vocabulary limited
            to five words (note that the vocabulary is stored in sorted order):

            >>> from qhchina.analytics import cooc_matrix
            >>> docs = [
            ...     ["画师", "在", "古寺", "喝", "茶"],
            ...     ["渡船", "沿", "河", "运", "茶"],
            ...     ["画师", "坐", "渡船", "过", "河"],
            ...     ["古寺", "钟声", "传", "过", "河"],
            ... ]
            >>> matrix = cooc_matrix(docs, horizon=2, vocab=["画师", "古寺", "茶", "河", "渡船"])
            >>> matrix.vocab
            ['古寺', '河', '渡船', '画师', '茶']

            >>> matrix.to_dense()
            array([[0, 0, 0, 1, 1],
                   [0, 0, 2, 0, 1],
                   [0, 2, 0, 1, 0],
                   [1, 0, 1, 0, 0],
                   [1, 1, 0, 0, 0]])
        """
        return self._matrix.toarray()
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert to a pandas DataFrame with word labels.
        
        Warning: This may use significant memory for large vocabularies.
        
        Returns:
            DataFrame with vocabulary words as both index and columns.

        Example:
            The class example above uses a placeholder corpus, so this one is
            self-contained: four short invented sentences, with the vocabulary limited
            to five words (note that the vocabulary is stored in sorted order):

            >>> from qhchina.analytics import cooc_matrix
            >>> docs = [
            ...     ["画师", "在", "古寺", "喝", "茶"],
            ...     ["渡船", "沿", "河", "运", "茶"],
            ...     ["画师", "坐", "渡船", "过", "河"],
            ...     ["古寺", "钟声", "传", "过", "河"],
            ... ]
            >>> matrix = cooc_matrix(docs, horizon=2, vocab=["画师", "古寺", "茶", "河", "渡船"])
            >>> matrix.vocab
            ['古寺', '河', '渡船', '画师', '茶']

            >>> matrix.to_dataframe()
                古寺  河  渡船  画师  茶
            古寺   0  0   0   1  1
            河    0  0   2   0  1
            渡船   0  2   0   1  0
            画师   1  0   1   0  0
            茶    1  1   0   0  0
        """
        return pd.DataFrame(
            self._matrix.toarray(),
            index=self._vocab,
            columns=self._vocab
        )
    
    @property
    def sparse(self) -> sparse.csr_matrix:
        """Access the underlying scipy sparse CSR matrix."""
        return self._matrix
    
    @property
    def vocab(self) -> list[str]:
        """List of vocabulary words in index order. Returns the internal list directly."""
        return self._vocab
    
    @property
    def word_to_index(self) -> dict[str, int]:
        """Dictionary mapping words to their matrix indices. Returns the internal dict directly."""
        return self._w2i
    
    @property
    def index_to_word(self) -> dict[int, str]:
        """Dictionary mapping matrix indices to words. Returns the internal dict directly."""
        return self._i2w
    
    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix (vocab_size, vocab_size)."""
        return self._matrix.shape
    
    @property
    def nnz(self) -> int:
        """Number of non-zero entries in the matrix."""
        return self._matrix.nnz
    
    def sum(self, axis: int | None = None) -> int | np.ndarray:
        """
        Sum co-occurrence counts along an axis.
        
        Args:
            axis: Axis along which to sum.
            
                - None: Total sum of all entries (scalar int).
                - 0: Column sums, shape ``(V,)``.
                - 1: Row sums, shape ``(V,)``.
        
        Returns:
            int for total sum, or 1-D numpy array of shape ``(V,)``.

        Example:
            The class example above uses a placeholder corpus, so this one is
            self-contained: four short invented sentences, with the vocabulary limited
            to five words (note that the vocabulary is stored in sorted order):

            >>> from qhchina.analytics import cooc_matrix
            >>> docs = [
            ...     ["画师", "在", "古寺", "喝", "茶"],
            ...     ["渡船", "沿", "河", "运", "茶"],
            ...     ["画师", "坐", "渡船", "过", "河"],
            ...     ["古寺", "钟声", "传", "过", "河"],
            ... ]
            >>> matrix = cooc_matrix(docs, horizon=2, vocab=["画师", "古寺", "茶", "河", "渡船"])
            >>> matrix.vocab
            ['古寺', '河', '渡船', '画师', '茶']

            >>> matrix.sum()
            12
            >>> dict(zip(matrix.vocab, matrix.sum(axis=1).tolist()))
            {'古寺': 2, '河': 3, '渡船': 3, '画师': 2, '茶': 2}
        """
        if axis is None:
            return int(self._matrix.sum())
        if axis not in (0, 1):
            raise ValueError(f"axis must be None, 0, or 1, got {axis}")
        return np.asarray(self._matrix.sum(axis=axis)).ravel()
    
    def to_ppmi(self, alpha: float = 0.75) -> 'CoocMatrix':
        """
        Convert raw counts to Positive Pointwise Mutual Information.
        
        Returns a new CoocMatrix where each entry is:
        
        $$\\text{PPMI}(w, c) = \\max\\bigl(0,\\; \\log_2 \\frac{P(w,c)}{P(w)\\,P_\\alpha(c)}\\bigr)$$
        
        Context distribution smoothing raises context (column) frequencies
        to the power of ``alpha`` before computing PMI, which down-weights
        frequent contexts (Levy et al., 2015).
        
        Args:
            alpha: Context distribution smoothing exponent. 1.0 means no
                smoothing (standard PMI). 0.75 is the recommended default.
        
        Returns:
            New CoocMatrix with PPMI float64 values (sparse).

        Example:
            The class example above uses a placeholder corpus, so this one is
            self-contained: four short invented sentences, with the vocabulary limited
            to five words (note that the vocabulary is stored in sorted order):

            >>> from qhchina.analytics import cooc_matrix
            >>> docs = [
            ...     ["画师", "在", "古寺", "喝", "茶"],
            ...     ["渡船", "沿", "河", "运", "茶"],
            ...     ["画师", "坐", "渡船", "过", "河"],
            ...     ["古寺", "钟声", "传", "过", "河"],
            ... ]
            >>> matrix = cooc_matrix(docs, horizon=2, vocab=["画师", "古寺", "茶", "河", "渡船"])
            >>> matrix.vocab
            ['古寺', '河', '渡船', '画师', '茶']

            >>> ppmi = matrix.to_ppmi()
            >>> ppmi
            CoocMatrix(vocab_size=5, nnz=10, density=40.00%)
            >>> ppmi.to_dataframe().round(2)
                  古寺     河    渡船    画师     茶
            古寺  0.00  0.00  0.00  1.51  1.51
            河   0.00  0.00  1.49  0.00  0.93
            渡船  0.00  1.49  0.00  0.93  0.00
            画师  1.51  0.00  1.07  0.00  0.00
            茶   1.51  1.07  0.00  0.00  0.00

            Rarer pairs score higher than their raw counts suggest: 古寺-茶 co-occurs once
            but outranks 河-渡船, which co-occurs twice. With ``alpha=1.0`` (no context
            smoothing) the matrix is symmetric again:

            >>> round(ppmi["古寺", "茶"], 2), round(ppmi["河", "渡船"], 2)
            (1.51, 1.49)
            >>> round(matrix.to_ppmi(alpha=1.0)["渡船", "画师"], 2)
            1.0
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        
        csr = self._matrix.astype(np.float64).copy()
        
        row_sums = np.asarray(csr.sum(axis=1)).ravel()
        col_sums = np.asarray(csr.sum(axis=0)).ravel()
        
        if alpha != 1.0:
            col_sums = col_sums ** alpha
        
        N = col_sums.sum()
        
        if N == 0:
            return CoocMatrix(csr, list(self._vocab), dict(self._w2i))
        
        rows, cols = csr.nonzero()
        expected = row_sums[rows] * col_sums[cols] / N
        
        with np.errstate(divide='ignore', invalid='ignore'):
            pmi = np.where(expected > 0, np.log2(csr.data / expected), 0.0)
        
        csr.data = np.maximum(0.0, pmi)
        csr.eliminate_zeros()
        
        return CoocMatrix(csr, list(self._vocab), dict(self._w2i))
    
    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self._vocab)
    
    def __contains__(self, word: str) -> bool:
        """Check if a word is in the vocabulary."""
        return word in self._w2i
    
    def __repr__(self) -> str:
        return (
            f"CoocMatrix(vocab_size={len(self._vocab)}, "
            f"nnz={self._matrix.nnz}, "
            f"density={self._matrix.nnz / (len(self._vocab)**2):.2%})"
        )
    
    def __str__(self) -> str:
        return self.__repr__()

class FilterOptions(TypedDict, total=False):
    """Type definition for filter options in collocation analysis."""
    max_p: float
    max_adjusted_p: float
    stopwords: list[str]
    min_word_length: int
    min_exp_local: float
    max_exp_local: float
    min_obs_local: int
    max_obs_local: int
    min_ratio_local: float
    max_ratio_local: float
    min_obs_global: int
    max_obs_global: int


def _pool_mapping(target_words, pool_label):
    """Return {target: pool_label} for pooling, or None when pooling is off."""
    if pool_label is None:
        return None
    return {t: pool_label for t in target_words}


def _pool_targets_in_vocab(word2idx, present_targets, pool_label):
    """
    Merge several targets into one by pointing them at a shared vocab index.

    Mutates *word2idx* so every present target maps to the same index; the
    Cython counters then treat them as a single node token with no extra
    per-token cost. Returns ``([pool_label], target_indices)``.
    """
    pooled_idx = word2idx[present_targets[0]]
    for w in present_targets:
        word2idx[w] = pooled_idx
    return [pool_label], np.array([pooled_idx], dtype=np.int32)


def _g2_term(O, E):
    """Elementwise ``O * ln(O / E)`` with the convention ``0 * ln 0 = 0``."""
    valid = (O > 0) & (E > 0)
    return np.where(valid, O * np.log(np.where(valid, O, 1.0) / np.where(valid, E, 1.0)), 0.0)


def _log_likelihood(t):
    """Signed (one-sided) full log-likelihood G² over all four cells."""
    E12 = t["R1"] * t["C2"] / t["N"]
    E21 = t["R2"] * t["C1"] / t["N"]
    E22 = t["R2"] * t["C2"] / t["N"]
    g2 = 2.0 * (
        _g2_term(t["O11"], t["E11"]) + _g2_term(t["O12"], E12)
        + _g2_term(t["O21"], E21) + _g2_term(t["O22"], E22)
    )
    return np.sign(t["O11"] - t["E11"]) * np.maximum(g2, 0.0)


def _dice(t):
    """Dice = 2·f(A,B) / (f(A) + f(B)); F1 = f(A) equals R1 except in window mode."""
    return 2.0 * t["O11"] / (t["F1"] + t["C1"])


def _dice_evert(t):
    """Dice on Evert's contingency table, 2·O11 / (R1 + C1); differs from _dice only in window mode."""
    return 2.0 * t["O11"] / (t["R1"] + t["C1"])


# Association measures in Evert (2008) notation. Each takes a dict of float64
# contingency-table arrays (O11, O12, O21, O22, E11, R1, R2, C1, C2, N) plus the
# target frequency F1, and returns one value per target-collocate pair.
_ASSOCIATION_MEASURES = {
    "mi": lambda t: np.log2(t["O11"] / t["E11"]),
    "mi3": lambda t: np.log2(t["O11"] ** 3 / t["E11"]),
    "local_mi": lambda t: t["O11"] * np.log2(t["O11"] / t["E11"]),
    "t_score": lambda t: (t["O11"] - t["E11"]) / np.sqrt(t["O11"]),
    "z_score": lambda t: (t["O11"] - t["E11"]) / np.sqrt(t["E11"]),
    "simple_ll": lambda t: np.sign(t["O11"] - t["E11"]) * 2.0 * (
        t["O11"] * np.log(t["O11"] / t["E11"]) - (t["O11"] - t["E11"])
    ),
    "log_likelihood": _log_likelihood,
    "dice": _dice,
    "log_dice": lambda t: 14.0 + np.log2(_dice(t)),
    "dice_evert": _dice_evert,
    "log_dice_evert": lambda t: 14.0 + np.log2(_dice_evert(t)),
    "log_odds_ratio": lambda t: np.log(
        (t["O11"] + 0.5) * (t["O22"] + 0.5) / ((t["O12"] + 0.5) * (t["O21"] + 0.5))
    ),
    "delta_p": lambda t: t["O11"] / t["R1"] - np.where(
        t["R2"] > 0, t["O21"] / np.where(t["R2"] > 0, t["R2"], 1.0), 0.0
    ),
}

# Variants that duplicate 'dice'/'log_dice' in sentence mode; requested by name only.
_EXCLUDED_FROM_ALL = {"dice_evert", "log_dice_evert"}

_MEASURE_ALIASES = {
    "pmi": "mi",
    "logdice": "log_dice",
    "ll": "log_likelihood",
    "g2": "log_likelihood",
    "simplell": "simple_ll",
    "t": "t_score",
    "tscore": "t_score",
    "z": "z_score",
    "zscore": "z_score",
    "localmi": "local_mi",
    "odds_ratio": "log_odds_ratio",
    "deltap": "delta_p",
    "logdice_evert": "log_dice_evert",
}


def _normalize_measure_name(name: str) -> str:
    """Map a user-supplied measure name (e.g. 'logDice', 't-score') to its canonical key."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    return _MEASURE_ALIASES.get(key, key)


def _resolve_measures(measures: str | list[str] | None) -> list[str]:
    """Validate and normalize the ``measures`` argument into a list of canonical keys."""
    if measures is None:
        return []
    if isinstance(measures, str):
        measures = [measures]
    if not isinstance(measures, (list, tuple, set)):
        raise ValueError("measures must be a string, a list of strings, or None")
    resolved = []
    for name in measures:
        if not isinstance(name, str):
            raise ValueError(f"Measure names must be strings, got {type(name).__name__}")
        if name.strip().lower() == "all":
            candidates = [m for m in _ASSOCIATION_MEASURES if m not in _EXCLUDED_FROM_ALL]
        else:
            candidates = [_normalize_measure_name(name)]
        for key in candidates:
            if key not in _ASSOCIATION_MEASURES:
                raise ValueError(
                    f"Unknown measure '{name}'. Valid measures are: "
                    f"{sorted(_ASSOCIATION_MEASURES)} (or 'all')"
                )
            if key not in resolved:
                resolved.append(key)
    return resolved


def _assemble_results_batch(targets, candidates, a, b, c, d, node_freq, alternative='greater', measures=None):
    """
    Build collocation result dicts with batch Fisher p-values.

    All inputs except *alternative* and *measures* are parallel sequences of the same length.

    Args:
        targets: list[str] — target word per pair.
        candidates: list[str] — collocate word per pair.
        a, b, c, d: array-like int — contingency-table cells.
        node_freq: array-like int — target frequency f(A) per pair: token count
            in window mode, sentence count in sentence mode. Used by Dice.
        alternative: str — Fisher alternative hypothesis.
        measures: list[str] | None — canonical keys of ``_ASSOCIATION_MEASURES``
            to add as extra fields.

    Returns:
        list[dict]: One dict per pair with keys target, collocate,
        exp_local, obs_local, ratio_local, obs_global, p_value, followed by
        one key per requested measure.
    """
    a_arr = np.ascontiguousarray(a, dtype=np.int64)
    b_arr = np.ascontiguousarray(b, dtype=np.int64)
    c_arr = np.ascontiguousarray(c, dtype=np.int64)
    d_arr = np.ascontiguousarray(d, dtype=np.int64)

    pvals = batch_fisher_exact(a_arr, b_arr, c_arr, d_arr, alternative)

    N_arr = (a_arr + b_arr + c_arr + d_arr).astype(np.float64)
    R1 = (a_arr + b_arr).astype(np.float64)
    C1 = (a_arr + c_arr).astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.where(N_arr > 0, R1 * C1 / N_arr, 0.0)
        ratio = np.where(expected > 0, a_arr / expected, 0.0)

        measure_values = {}
        if measures:
            O12 = b_arr.astype(np.float64)
            O21 = c_arr.astype(np.float64)
            O22 = d_arr.astype(np.float64)
            cells = {
                "O11": a_arr.astype(np.float64), "O12": O12, "O21": O21, "O22": O22,
                "E11": expected, "R1": R1, "R2": O21 + O22,
                "C1": C1, "C2": O12 + O22, "N": N_arr,
                "F1": np.asarray(node_freq, dtype=np.float64),
            }
            for name in measures:
                measure_values[name] = _ASSOCIATION_MEASURES[name](cells)

    results = []
    for i in range(len(targets)):
        row = {
            "target": targets[i],
            "collocate": candidates[i],
            "exp_local": expected[i],
            "obs_local": int(a_arr[i]),
            "ratio_local": ratio[i],
            "obs_global": int(C1[i]),
            "p_value": pvals[i],
        }
        for name, values in measure_values.items():
            row[name] = float(values[i])
        results.append(row)
    return results


def _build_results_from_counts(target_words, target_counts, candidate_counts, global_counts, total, alternative='greater', method='window', measures=None):
    """
    Build collocation result dicts from Python-accumulated counts.

    Shared by both Python window and sentence backends.

    Args:
        target_words: Target words to process.
        target_counts: {target: context count containing target}.
        candidate_counts: {target: Counter of candidate co-occurrences}.
        global_counts: {token: global count}.
        total: Total tokens (window) or sentences (sentence method).
        alternative: Alternative hypothesis for Fisher's exact test.
        method: 'window' or 'sentence' (affects *d* cell calculation).
        measures: Canonical association-measure keys to add to each result.

    Returns:
        list[dict]: Collocation statistics per target-collocate pair.
    """
    targets_list, candidates_list = [], []
    a_list, b_list, c_list, d_list, f_list = [], [], [], [], []

    for target in target_words:
        for candidate, a in candidate_counts[target].items():
            if candidate == target:
                continue
            b = target_counts[target] - a
            c = global_counts[candidate] - a
            if method == 'window':
                # Evert (2008) surface setup: sample space excludes node tokens.
                d = (total - global_counts[target]) - (a + b + c)
            else:  # sentence
                d = total - a - b - c
            targets_list.append(target)
            candidates_list.append(candidate)
            a_list.append(a)
            b_list.append(b)
            c_list.append(c)
            d_list.append(d)
            f_list.append(global_counts[target])

    if not targets_list:
        return []
    return _assemble_results_batch(targets_list, candidates_list,
                                   a_list, b_list, c_list, d_list, f_list,
                                   alternative, measures)


def _calculate_collocations_window_cython(
    sentences, target_words, horizon=5, alternative='greater',
    batch_words=100_000, max_sentence_length=256, pool_label=None,
    measures=None,
):
    """
    Cython-accelerated window-based collocation counting (two-pass, streaming).
    
    Pass 1 builds vocabulary; pass 2 streams batches through Cython nogil
    counting and accumulates into pre-allocated numpy arrays.

    Implements Evert (2008) surface-contingency setup: for each target word, sample
    space excludes positions whose token is the target itself.
    
    Args:
        sentences: Restartable iterable of tokenized sentences.
        target_words: Target words to find collocates for.
        horizon: int (symmetric) or tuple (left, right) window size.
        alternative: Alternative hypothesis for Fisher's exact test.
        batch_words: Target token count per batch.
        max_sentence_length: Truncate longer sentences. None disables.
        pool_label: If set, all *target_words* are merged into one pooled target
            reported under this label. None keeps targets separate.
        measures: Canonical association-measure keys to add to each result.
    
    Returns:
        list[dict]: Collocation statistics per target-collocate pair.
    """
    # Normalize horizon
    if isinstance(horizon, int):
        left_horizon, right_horizon = horizon, horizon
    else:
        # Swap: user's "right of target" = algorithm's "left from candidate"
        left_horizon, right_horizon = horizon[1], horizon[0]
    
    # Pass 1: build vocabulary
    word_counts, _, _ = build_vocab_from_iter(sentences, max_sentence_length)
    word2idx = {w: i for i, w in enumerate(word_counts)}
    idx2word = {i: w for w, i in word2idx.items()}
    vocab_size = len(word2idx)
    
    # Resolve target indices
    target_words_filtered = [w for w in target_words if w in word2idx]
    if not target_words_filtered:
        return []
    if pool_label is not None:
        target_words_filtered, target_indices = _pool_targets_in_vocab(
            word2idx, target_words_filtered, pool_label
        )
    else:
        target_indices = np.array([word2idx[w] for w in target_words_filtered], dtype=np.int32)
    n_targets = len(target_indices)
    
    # Pre-allocate accumulators
    T_count_total = np.zeros(n_targets, dtype=np.int64)
    candidate_counts_total = np.zeros((n_targets, vocab_size), dtype=np.int64)
    token_counter_total = np.zeros(vocab_size, dtype=np.int64)
    total_tokens = 0
    
    # Pass 2: batch counting
    for batch in iter_batches(sentences, batch_words, max_sentence_length):
        batch_T, batch_cand, batch_tok, batch_total = calculate_window_counts_batch(
            batch, word2idx, target_indices, left_horizon, right_horizon, vocab_size
        )
        T_count_total += batch_T
        candidate_counts_total += batch_cand
        token_counter_total += batch_tok
        total_tokens += batch_total
    
    # Build results from accumulated counts
    targets_list, candidates_list = [], []
    a_list, b_list, c_list, d_list, f_list = [], [], [], [], []
    for t_idx, target in enumerate(target_words_filtered):
        target_word_idx = target_indices[t_idx]
        nonzero = np.nonzero(candidate_counts_total[t_idx])[0]
        for candidate_idx in nonzero:
            if candidate_idx == target_word_idx:
                continue
            a = candidate_counts_total[t_idx, candidate_idx]
            b = T_count_total[t_idx] - a
            c = token_counter_total[candidate_idx] - a
            d = (total_tokens - token_counter_total[target_word_idx]) - (a + b + c)
            targets_list.append(target)
            candidates_list.append(idx2word[int(candidate_idx)])
            a_list.append(a)
            b_list.append(b)
            c_list.append(c)
            d_list.append(d)
            f_list.append(token_counter_total[target_word_idx])

    if not targets_list:
        return []
    return _assemble_results_batch(targets_list, candidates_list,
                                   a_list, b_list, c_list, d_list, f_list,
                                   alternative, measures)


def _calculate_collocations_window_python(
    sentences, target_words, horizon=5, alternative='greater',
    batch_words=100_000, max_sentence_length=256, pool_label=None,
    measures=None,
):
    """
    Pure Python window-based collocation counting (streaming, single-pass).
    
    Streams batches via :func:`~qhchina.helpers.texts.iter_batches` and accumulates
    into sparse Python dicts. Fallback when Cython is not available.

    Implements Evert (2008) surface-contingency setup: for each target word, sample
    space excludes positions whose token is the target itself.
    
    Args:
        sentences: Iterable of tokenized sentences.
        target_words: Target words to find collocates for.
        horizon: int (symmetric) or tuple (left, right) window size.
        alternative: Alternative hypothesis for Fisher's exact test.
        batch_words: Target token count per batch.
        max_sentence_length: Truncate longer sentences. None disables.
        pool_label: If set, all *target_words* are merged into one pooled target
            reported under this label. None keeps targets separate.
        measures: Canonical association-measure keys to add to each result.
    
    Returns:
        list[dict]: Collocation statistics per target-collocate pair.
    """
    if isinstance(horizon, int):
        left_horizon, right_horizon = horizon, horizon
    else:
        left_horizon, right_horizon = horizon[1], horizon[0]
    
    canon = _pool_mapping(target_words, pool_label)
    if canon is not None:
        target_words = [pool_label]
    total_tokens = 0
    target_set = set(target_words)
    T_count = {target: 0 for target in target_words}
    candidate_in_context = {target: Counter() for target in target_words}
    token_counter = Counter()

    for batch in iter_batches(sentences, batch_words, max_sentence_length):
        for sentence in batch:
            if canon is not None:
                sentence = [canon.get(t, t) for t in sentence]
            for i, token in enumerate(sentence):
                total_tokens += 1
                token_counter[token] += 1

                start = max(0, i - left_horizon)
                end = min(len(sentence), i + right_horizon + 1)

                seen_targets = set()
                for j in range(start, end):
                    if j != i:
                        word = sentence[j]
                        if word in target_set and word not in seen_targets:
                            seen_targets.add(word)
                            if token != word:
                                # Exclude node-token positions for each target.
                                T_count[word] += 1
                                candidate_in_context[word][token] += 1

    return _build_results_from_counts(
        target_words, T_count, candidate_in_context, token_counter, total_tokens, alternative, method='window',
        measures=measures,
    )


def _calculate_collocations_sentence_cython(
    sentences, target_words, alternative='greater',
    batch_words=100_000, max_sentence_length=256, pool_label=None,
    measures=None,
):
    """
    Cython-accelerated sentence-based collocation counting (two-pass, streaming).
    
    Pass 1 builds vocabulary; pass 2 streams batches through Cython nogil
    counting and accumulates into pre-allocated numpy arrays.
    
    Args:
        sentences: Restartable iterable of tokenized sentences.
        target_words: Target words to find collocates for.
        alternative: Alternative hypothesis for Fisher's exact test.
        batch_words: Target token count per batch.
        max_sentence_length: Truncate longer sentences. None disables.
        pool_label: If set, all *target_words* are merged into one pooled target
            reported under this label. None keeps targets separate.
        measures: Canonical association-measure keys to add to each result.
    
    Returns:
        list[dict]: Collocation statistics per target-collocate pair.
    """
    # Pass 1: build vocabulary
    word_counts, _, _ = build_vocab_from_iter(sentences, max_sentence_length)
    word2idx = {w: i for i, w in enumerate(word_counts)}
    idx2word = {i: w for w, i in word2idx.items()}
    vocab_size = len(word2idx)
    
    # Resolve target indices
    target_words_filtered = [w for w in target_words if w in word2idx]
    if not target_words_filtered:
        return []
    if pool_label is not None:
        target_words_filtered, target_indices = _pool_targets_in_vocab(
            word2idx, target_words_filtered, pool_label
        )
    else:
        target_indices = np.array([word2idx[w] for w in target_words_filtered], dtype=np.int32)
    n_targets = len(target_indices)
    
    # Pre-allocate accumulators
    candidate_sentences_total = np.zeros((n_targets, vocab_size), dtype=np.int64)
    sentences_with_token_total = np.zeros(vocab_size, dtype=np.int64)
    total_sentences = 0
    
    # Pass 2: batch counting
    for batch in iter_batches(sentences, batch_words, max_sentence_length):
        batch_cand, batch_swt, batch_n = calculate_sentence_counts_batch(
            batch, word2idx, target_indices, vocab_size
        )
        candidate_sentences_total += batch_cand
        sentences_with_token_total += batch_swt
        total_sentences += batch_n
    
    # Build results from accumulated counts
    targets_list, candidates_list = [], []
    a_list, b_list, c_list, d_list, f_list = [], [], [], [], []
    for t_idx, target in enumerate(target_words_filtered):
        target_word_idx = target_indices[t_idx]
        nonzero = np.nonzero(candidate_sentences_total[t_idx])[0]
        for candidate_idx in nonzero:
            if candidate_idx == target_word_idx:
                continue
            a = candidate_sentences_total[t_idx, candidate_idx]
            b = sentences_with_token_total[target_word_idx] - a
            c = sentences_with_token_total[candidate_idx] - a
            d = total_sentences - a - b - c
            targets_list.append(target)
            candidates_list.append(idx2word[int(candidate_idx)])
            a_list.append(a)
            b_list.append(b)
            c_list.append(c)
            d_list.append(d)
            f_list.append(sentences_with_token_total[target_word_idx])

    if not targets_list:
        return []
    return _assemble_results_batch(targets_list, candidates_list,
                                   a_list, b_list, c_list, d_list, f_list,
                                   alternative, measures)


def _calculate_collocations_sentence_python(
    sentences, target_words, alternative='greater',
    batch_words=100_000, max_sentence_length=256, pool_label=None,
    measures=None,
):
    """
    Pure Python sentence-based collocation counting (streaming, single-pass).
    
    Streams batches via :func:`~qhchina.helpers.texts.iter_batches` and accumulates
    into sparse Python dicts. Fallback when Cython is not available.
    
    Args:
        sentences: Iterable of tokenized sentences.
        target_words: Target words to find collocates for.
        alternative: Alternative hypothesis for Fisher's exact test.
        batch_words: Target token count per batch.
        max_sentence_length: Truncate longer sentences. None disables.
        pool_label: If set, all *target_words* are merged into one pooled target
            reported under this label. None keeps targets separate.
        measures: Canonical association-measure keys to add to each result.
    
    Returns:
        list[dict]: Collocation statistics per target-collocate pair.
    """
    canon = _pool_mapping(target_words, pool_label)
    if canon is not None:
        target_words = [pool_label]
    total_sentences = 0
    candidate_in_sentences = {target: Counter() for target in target_words}
    sentences_with_token = defaultdict(int)

    for batch in iter_batches(sentences, batch_words, max_sentence_length):
        for sentence in batch:
            total_sentences += 1
            if canon is not None:
                sentence = [canon.get(t, t) for t in sentence]
            unique_tokens = set(sentence)
            for token in unique_tokens:
                sentences_with_token[token] += 1
            for target in target_words:
                if target in unique_tokens:
                    candidate_in_sentences[target].update(unique_tokens)

    return _build_results_from_counts(
        target_words, sentences_with_token, candidate_in_sentences, sentences_with_token, total_sentences, alternative, method='sentence',
        measures=measures,
    )

def find_collocates(
    sentences: Iterable[list[str]],
    target_words: str | list[str],
    *,
    method: str = 'window',
    horizon: int | tuple | None = None,
    pooled: bool = False,
    measures: str | list[str] | None = None,
    filters: FilterOptions | None = None,
    correction: str | None = None,
    alternative: str = 'greater',
    sort_by: str = 'obs_local',
    ascending: bool = False,
    return_type: str = "dataframe",
    max_sentence_length: int | None = 256,
    batch_words: int = 100_000,
) -> list[dict] | pd.DataFrame:
    """
    Find collocates for target words in a corpus of sentences.

    For each target word, every word that co-occurs with it is scored against a
    2×2 contingency table (Evert 2008) and tested with Fisher's exact test. Optional
    association measures (logDice, MI, t-score, log-likelihood, ...) can be added
    as extra columns.

    Processes data in streaming batches to keep memory low even for very large
    corpora. The data is iterated twice (vocabulary building, then counting),
    so a restartable iterable is required. Lists, file-backed iterators, and
    restartable generator classes all work; single-use generators do not.

    All arguments after ``target_words`` are keyword-only.

    Args:
        sentences (Iterable[list[str]]): Restartable iterable of tokenized
            sentences (each sentence a list of string tokens).
        target_words (str | list[str]): Target word(s) to find collocates for.
            By default each target is analysed separately (see ``pooled``).
        method (str): What counts as co-occurrence. 'window' (default) uses a
            sliding window of ``horizon`` words around each target; following
            Evert (2008), positions holding the target itself are excluded from
            the sample space. 'sentence' uses whole sentences as context units.
        horizon (int | tuple | None): Window size, only for ``method='window'``
            (must be None for 'sentence'). An int gives a symmetric window
            (5 = five words on each side). A tuple ``(left, right)`` gives an
            asymmetric one: (0, 5) looks only to the right of the target, (5, 0)
            only to the left, (2, 3) two words left and three right. None means 5.
        pooled (bool): If True and more than one target word is given, all targets are
            merged into a single pooled target before counting, as if every occurrence of
            any target were the same word. Each context (window position or sentence)
            is counted once even if several targets occur in it, and the other targets
            never appear as collocates. In window mode, all target tokens are also
            excluded from the sample space (Evert 2008). Results contain a single
            ``target`` value, 'pooled'. This is not the same as summing the per-target
            results, which would double-count shared contexts. With a single target it
            has no effect. Default is False (targets analysed separately).
        measures (str | list[str] | None): Association measures to add as extra
            columns after ``p_value``: a list of names, a single name, or 'all'.
            Names are case-insensitive and hyphens are accepted ('logDice',
            't-score', 'MI' all work). Available: 'mi', 'mi3', 'local_mi',
            't_score', 'z_score', 'simple_ll', 'log_likelihood', 'dice',
            'log_dice', 'log_odds_ratio', 'delta_p', 'dice_evert',
            'log_dice_evert'. See *Association measures* below for what each one
            means. Default None (no extra columns).
        filters (FilterOptions | None): Dictionary of result filters, e.g.
            ``{"min_obs_local": 5, "stopwords": [...]}``. Filters only remove rows;
            see *Filters* below for all keys and the order in which they apply.
            Default None.
        correction (str | None): Multiple testing correction; when set, an
            ``adjusted_p_value`` column is added. 'bonferroni' (conservative,
            controls family-wise error rate) or 'fdr_bh' (Benjamini-Hochberg,
            controls false discovery rate). The correction is computed only on
            rows that passed the filters (except ``max_adjusted_p``), so the same
            collocate can get a different ``adjusted_p_value`` under different
            filters, while ``p_value`` and the counts stay the same. Default None.
        alternative (str): Alternative hypothesis for Fisher's exact test.
            'greater' (default) tests whether the pair co-occurs more often than
            expected, 'less' whether it co-occurs less often, and 'two-sided'
            whether it differs in either direction.
        sort_by (str): Field to sort results by. Default is 'obs_local'. Any
            association measure is also accepted; if it was not requested in
            ``measures``, it is computed and added automatically.
        ascending (bool): Sort direction. Default is False (descending).
        return_type (str): 'dataframe' (default) returns a pandas DataFrame;
            'list' returns a ``list[dict]``.
        max_sentence_length (int | None): Longer sentences are truncated to
            avoid memory bloat from outliers. None disables truncation.
            Default is 256.
        batch_words (int): Target number of tokens per processing batch. Larger values
            use more memory but reduce per-batch overhead. Default is 100,000.

    Returns:
        list[dict] | pd.DataFrame: Collocation results with the following fields:

            - **target** (str): The target word.
            - **collocate** (str): The co-occurring word.
            - **exp_local** (float): Expected local co-occurrence count under
              independence, computed from the method-specific contingency table.
            - **obs_local** (int): Observed local co-occurrence count.
              In ``method='window'``, counts target-centered window positions where
              the collocate appears. In ``method='sentence'``, counts sentences that
              contain both words.
            - **ratio_local** (float): Ratio of observed to expected (obs_local / exp_local).
              Values > 1 indicate attraction, < 1 indicate repulsion.
            - **obs_global** (int): Global collocate frequency. In
              ``method='window'``, token frequency; in ``method='sentence'``,
              sentence frequency.
            - **p_value** (float): P-value from Fisher's exact test.
            - One float field per requested measure (e.g. **log_dice**,
              **t_score**), present only if ``measures`` is set or ``sort_by``
              names a measure.
            - **adjusted_p_value** (float, optional): Present only if ``correction`` is set.

    Association measures:
        Measures add extra columns to the results; request them with ``measures``
        (or ``measures='all'``). All are computed from the same 2×2 contingency
        table as ``p_value``, written in Evert's (2008) notation:

        - **O11**: how often the target and the collocate occur together
          (``obs_local``).
        - **E11**: how often they would occur together by chance (``exp_local``).
        - **R1**: the size of the target's context: the number of window
          positions around the target, or of sentences containing it.
        - **C1**: how often the collocate occurs overall (``obs_global``).
        - **N**: the sample size: all token positions except those holding the
          target (window mode), or all sentences (sentence mode).

        **Effect size**: how strongly the two words attract each other.

        - ``mi`` (pointwise mutual information): ``log2(O11 / E11)``. How many
          times more often the pair occurs than expected, on a log scale. Favours
          rare pairs: a collocate seen once or twice can score very high.
        - ``mi3``: ``log2(O11³ / E11)``. MI with more weight on the observed
          count, which reduces the bias toward rare pairs. A heuristic: its values
          have no fixed interpretation.
        - ``local_mi``: ``O11 · log2(O11 / E11)``. MI weighted by frequency;
          favours pairs that are both frequent and strongly associated.
        - ``log_odds_ratio``: ``ln((O11+½)(O22+½) / ((O12+½)(O21+½)))``. Adding
          ½ to each count keeps it finite when a count is 0.
        - ``delta_p``: ``O11/R1 − O21/(N−R1)``. How much more likely the
          collocate is inside the target's contexts than outside them.
          Directional: swapping target and collocate gives a different value.

        **Significance**: how confident we can be that the association is not chance.

        - ``t_score``: ``(O11 − E11) / √O11``. Favours frequent collocates, so
          function words often rank high. Good for common patterns, poor at
          rare but tight ones.
        - ``z_score``: ``(O11 − E11) / √E11``. Sits between MI and t-score; like
          MI, it inflates rare pairs.
        - ``log_likelihood``: the log-likelihood ratio G² over all four cells of
          the table (Dunning 1993). Follows a χ² distribution with one degree of
          freedom: 3.84 ≈ p < .05 and 10.83 ≈ p < .001 (two-sided).
        - ``simple_ll``: ``2 · (O11 · ln(O11 / E11) − (O11 − E11))``. A
          simplified log-likelihood that closely tracks ``log_likelihood``.

        **Dice family**: how exclusively the two words belong to each other.

        - ``dice``: ``2 · f(A,B) / (f(A) + f(B))`` (Smadja et al. 1996), where
          f(A,B) is ``obs_local``, f(A) the target's frequency and f(B)
          ``obs_global``. High only when the pair makes up a large share of both
          words' occurrences. Ranges from 0 to 1 (but see window mode below).
        - ``log_dice``: ``14 + log2(dice)`` (Rychlý 2008), the measure used by
          Sketch Engine. At most 14; each point lower halves the Dice value. Does
          not depend on corpus size, so scores can be compared across corpora.
        - ``dice_evert``, ``log_dice_evert``: Dice and logDice computed from
          Evert's table, ``2 · O11 / (R1 + C1)`` (Evert 2008, Fig. 58.9). Not
          included in ``'all'``; request them by name.

        **Dice in window mode.** In ``method='sentence'`` all counts are sentence
        counts, and ``dice`` equals ``dice_evert``. In ``method='window'``,
        ``dice`` uses the target's token frequency for f(A), the usual
        definition, so its values do not depend on ``horizon``. It can slightly
        exceed 1 (``log_dice`` above 14) when the collocate occurs several times
        around a single target occurrence. ``dice_evert`` uses R1 instead, about
        2 · horizon · f(A) window positions, so its values are lower and shrink as
        ``horizon`` grows, but always stay between 0 and 1.

        **Positive and negative values.** ``mi``, ``local_mi``, ``t_score``,
        ``z_score``, ``delta_p`` and (up to the +½ adjustment)
        ``log_odds_ratio`` are 0 when the pair occurs exactly as often as
        expected, positive when it occurs more often (attraction) and negative
        when less often (repulsion). ``log_likelihood`` and ``simple_ll`` are
        reported with the same sign; take the absolute value for the usual
        two-sided statistic. ``mi3`` is not 0 at independence and can stay
        positive for repelled pairs, so use it only to rank attracted
        collocates. ``dice`` and ``log_dice`` are never negative and cannot show
        repulsion. See Evert (2008), *Corpora and Collocations*, for details.

    Filters:
        Pass a dictionary to ``filters``, e.g.
        ``{"min_obs_local": 5, "stopwords": [...]}``. Filters only remove rows
        from the finished results. All counts, p-values and measures are
        computed on the full corpus first, so filtering never changes the values
        of the collocates that remain. The one exception is ``adjusted_p_value``
        (see ``correction``).

        - ``stopwords`` (list[str]): words to hide from the results. They are
          not removed from the corpus: they still take up window positions and
          count toward totals. To exclude words from the counting itself, remove
          them from ``sentences`` beforehand.
        - ``min_word_length`` (int): minimum length of a collocate, in
          characters.
        - ``min_obs_local``, ``max_obs_local`` (int): bounds on ``obs_local``,
          the number of times target and collocate occur together: window
          positions in ``method='window'``, sentences in ``method='sentence'``.
        - ``min_obs_global``, ``max_obs_global`` (int): bounds on
          ``obs_global``, the collocate's frequency: tokens in
          ``method='window'``, sentences containing it in ``method='sentence'``.
          These filter results; they are not a vocabulary cutoff.
        - ``min_exp_local``, ``max_exp_local`` (float): bounds on
          ``exp_local``, the expected co-occurrence count.
        - ``min_ratio_local``, ``max_ratio_local`` (float): bounds on
          ``ratio_local`` (``obs_local / exp_local``).
        - ``max_p`` (float): maximum raw ``p_value``.
        - ``max_adjusted_p`` (float): maximum ``adjusted_p_value``. Requires
          ``correction``.

        Filters are applied in this order:

        1. Counts, p-values and measures are computed for all collocates.
        2. All filters except ``max_adjusted_p`` remove rows.
        3. If ``correction`` is set, adjusted p-values are computed on the rows
           that remain.
        4. ``max_adjusted_p`` removes rows based on the adjusted p-values.

    Example:
        >>> from qhchina.analytics import find_collocates
        >>> sentences = [
        ...     ["宋代", "经济", "繁荣", "人民", "安居"],
        ...     ["朝廷", "推行", "赋税", "改革", "人民", "受益"],
        ...     ["赋税", "制度", "调整", "朝廷", "关注", "民生"],
        ...     ["人民", "议论", "朝廷", "新政"],
        ... ]
        >>> df = find_collocates(
        ...     sentences=sentences,
        ...     target_words=["人民", "朝廷", "赋税"],
        ...     method="window",
        ...     horizon=2,
        ...     correction="fdr_bh",
        ...     filters={"min_obs_local": 1},
        ...     return_type="dataframe",
        ... )
        >>> top_collocates = df[["target", "collocate", "obs_local", "p_value"]].head(10)
        >>> df.to_csv("collocates.csv", index=False)
        >>> scored = find_collocates(
        ...     sentences, target_words="人民", horizon=2,
        ...     measures=["logDice", "t-score", "simple-ll"], sort_by="log_dice",
        ... )
        >>> rows = find_collocates(
        ...     sentences=sentences,
        ...     target_words="人民",
        ...     method="sentence",
        ...     return_type="list",
        ... )
        >>> sample_rows = rows[:2]
    """
    # Validate parameters that don't require data access
    return_type = _resolve_return_type(return_type)

    if correction is not None and correction not in VALID_CORRECTIONS:
        raise ValueError(
            f"Unknown correction method '{correction}'. "
            f"Valid methods are: {VALID_CORRECTIONS}"
        )
    if not isinstance(sort_by, str):
        raise ValueError("sort_by must be a string")
    if not isinstance(ascending, bool):
        raise ValueError("ascending must be a boolean")
    if not isinstance(pooled, bool):
        raise ValueError("pooled must be a boolean")
    measures = _resolve_measures(measures)
    valid_sort_keys = {
        "target", "collocate", "exp_local", "obs_local",
        "ratio_local", "obs_global", "p_value", "adjusted_p_value",
    }
    if sort_by not in valid_sort_keys:
        measure_key = _normalize_measure_name(sort_by)
        if measure_key not in _ASSOCIATION_MEASURES:
            raise ValueError(
                f"Invalid sort_by '{sort_by}'. Valid keys are: {valid_sort_keys} "
                f"or any measure in {sorted(_ASSOCIATION_MEASURES)}"
            )
        sort_by = measure_key
        if sort_by not in measures:
            measures.append(sort_by)
    if sort_by == "adjusted_p_value" and correction is None:
        raise ValueError("sort_by='adjusted_p_value' requires a correction method to be set")
    
    if not isinstance(target_words, list):
        target_words = [target_words]
    target_words = list(set(target_words))
    
    if not target_words:
        raise ValueError("target_words cannot be empty")
    
    # Internal label used while counting; joined targets make a clash with a real
    # corpus token practically impossible. Renamed to 'pooled' in the output.
    pool_label = None
    if pooled and len(target_words) > 1:
        pool_label = "\0".join(sorted(target_words))
    
    if method not in ['window', 'sentence']:
        raise ValueError(f"Invalid method: {method}. Valid methods are 'window' and 'sentence'.")

    if method == 'sentence':
        if horizon is not None:
            raise ValueError(
                "The 'horizon' parameter is not applicable when method='sentence'. "
                "Sentence-based collocation uses entire sentences as context units. "
                "Please remove the 'horizon' argument or use method='window'."
            )
    elif method == 'window':
        if horizon is None:
            horizon = 5

    if iter(sentences) is sentences:
        raise ValueError(
            "sentences must be restartable because collocation analysis traverses "
            "the corpus more than once. Use a list or a restartable iterable "
            "instead of a one-shot iterator."
        )
    
    if filters:
        valid_filter_keys = {
            'max_p', 'max_adjusted_p', 'stopwords', 'min_word_length', 
            'min_exp_local', 'max_exp_local',
            'min_obs_local', 'max_obs_local', 'min_ratio_local', 'max_ratio_local',
            'min_obs_global', 'max_obs_global'
        }
        invalid_keys = set(filters.keys()) - valid_filter_keys
        if invalid_keys:
            raise ValueError(f"Invalid filter keys: {invalid_keys}. Valid keys are: {valid_filter_keys}")

        filter_strs = [
            f"stopwords=<{len(value)} words>" if key == 'stopwords' else f"{key}={value}"
            for key, value in filters.items()
        ]
        logger.info(f"Filters: {', '.join(filter_strs)}")
    
    # Dispatch to backend
    backend_kwargs = dict(
        alternative=alternative,
        batch_words=batch_words,
        max_sentence_length=max_sentence_length,
        pool_label=pool_label,
        measures=measures,
    )

    if CYTHON_AVAILABLE:
        if method == 'window':
            results = _calculate_collocations_window_cython(
                sentences, target_words, horizon=horizon, **backend_kwargs
            )
        elif method == 'sentence':
            results = _calculate_collocations_sentence_cython(
                sentences, target_words, **backend_kwargs
            )
    else:
        logger.debug("Using pure Python fallback for find_collocates (Cython not available)")
        if method == 'window':
            results = _calculate_collocations_window_python(
                sentences, target_words, horizon=horizon, **backend_kwargs
            )
        elif method == 'sentence':
            results = _calculate_collocations_sentence_python(
                sentences, target_words, **backend_kwargs
            )

    if pool_label is not None:
        for r in results:
            r["target"] = "pooled"

    # =========================================================================
    # STAGE 1: Apply result filters before multiple testing correction
    # Counts and raw p-values above were computed on the full corpus and are not
    # affected by filters, which only drop rows. Because the correction (stage 2)
    # runs on the surviving rows only, filters do change the adjusted p-values:
    # fewer rows means fewer tests to correct for.
    # =========================================================================
    if filters:
        # Validate and extract filter values upfront
        stopwords_set = None
        if 'stopwords' in filters:
            stopwords = filters['stopwords']
            if not isinstance(stopwords, (list, set)):
                raise ValueError("stopwords must be a list or set of strings")
            stopwords_set = set(stopwords)
        
        min_word_length = filters.get('min_word_length')
        if min_word_length is not None:
            if not isinstance(min_word_length, int) or min_word_length < 1:
                raise ValueError("min_word_length must be a positive integer")
        
        min_obs_local = filters.get('min_obs_local')
        if min_obs_local is not None:
            if not isinstance(min_obs_local, int) or min_obs_local < 0:
                raise ValueError("min_obs_local must be a non-negative integer")
        
        max_obs_local = filters.get('max_obs_local')
        if max_obs_local is not None:
            if not isinstance(max_obs_local, int) or max_obs_local < 0:
                raise ValueError("max_obs_local must be a non-negative integer")
        
        min_obs_global = filters.get('min_obs_global')
        if min_obs_global is not None:
            if not isinstance(min_obs_global, int) or min_obs_global < 0:
                raise ValueError("min_obs_global must be a non-negative integer")
        
        max_obs_global = filters.get('max_obs_global')
        if max_obs_global is not None:
            if not isinstance(max_obs_global, int) or max_obs_global < 0:
                raise ValueError("max_obs_global must be a non-negative integer")
        
        min_exp_local = filters.get('min_exp_local')
        if min_exp_local is not None:
            if not isinstance(min_exp_local, (int, float)) or min_exp_local < 0:
                raise ValueError("min_exp_local must be a non-negative number")
        
        max_exp_local = filters.get('max_exp_local')
        if max_exp_local is not None:
            if not isinstance(max_exp_local, (int, float)) or max_exp_local < 0:
                raise ValueError("max_exp_local must be a non-negative number")
        
        min_ratio_local = filters.get('min_ratio_local')
        if min_ratio_local is not None:
            if not isinstance(min_ratio_local, (int, float)) or min_ratio_local < 0:
                raise ValueError("min_ratio_local must be a non-negative number")
        
        max_ratio_local = filters.get('max_ratio_local')
        if max_ratio_local is not None:
            if not isinstance(max_ratio_local, (int, float)) or max_ratio_local < 0:
                raise ValueError("max_ratio_local must be a non-negative number")
        
        max_p = filters.get('max_p')
        if max_p is not None:
            if not isinstance(max_p, (int, float)) or max_p < 0 or max_p > 1:
                raise ValueError("max_p must be a number between 0 and 1")
        
        # Single-pass filtering
        def passes_filters(r):
            collocate = r["collocate"]
            if stopwords_set is not None and collocate in stopwords_set:
                return False
            if min_word_length is not None and len(collocate) < min_word_length:
                return False
            if min_obs_local is not None and r["obs_local"] < min_obs_local:
                return False
            if max_obs_local is not None and r["obs_local"] > max_obs_local:
                return False
            if min_obs_global is not None and r["obs_global"] < min_obs_global:
                return False
            if max_obs_global is not None and r["obs_global"] > max_obs_global:
                return False
            if min_exp_local is not None and r["exp_local"] < min_exp_local:
                return False
            if max_exp_local is not None and r["exp_local"] > max_exp_local:
                return False
            if min_ratio_local is not None and r["ratio_local"] < min_ratio_local:
                return False
            if max_ratio_local is not None and r["ratio_local"] > max_ratio_local:
                return False
            if max_p is not None and r["p_value"] > max_p:
                return False
            return True
        
        results = [r for r in results if passes_filters(r)]

    # =========================================================================
    # STAGE 2: Multiple testing correction (based on filtered hypothesis count)
    # Applied only to collocates that passed all filters above.
    # =========================================================================
    if correction is not None and results:
        raw_p_values = [r["p_value"] for r in results]
        adjusted = apply_p_value_correction(raw_p_values, method=correction)
        for r, adj_p in zip(results, adjusted):
            r["adjusted_p_value"] = adj_p

    # =========================================================================
    # STAGE 3: Filter by adjusted p-value (must come after correction)
    # =========================================================================
    if filters and 'max_adjusted_p' in filters:
        max_adj_p = filters['max_adjusted_p']
        if not isinstance(max_adj_p, (int, float)) or max_adj_p < 0 or max_adj_p > 1:
            raise ValueError("max_adjusted_p must be a number between 0 and 1")
        if correction is None:
            raise ValueError("max_adjusted_p filter requires a correction method to be set")
        results = [result for result in results if result["adjusted_p_value"] <= max_adj_p]

    records = sorted(results, key=lambda r: r[sort_by], reverse=not ascending)
    if return_type == "list":
        return records

    df = pd.DataFrame(records)
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending, kind="mergesort")

    return df

def cooc_matrix(
    documents: Iterable[list[str]], 
    horizon: int | tuple[int, int] | None = None,
    method: str = 'window',
    min_word_count: int = 1, 
    min_doc_count: int = 1, 
    max_vocab_size: int | None = None, 
    vocab: list[str] | set | None = None,
    binary: bool = False,
) -> CoocMatrix:
    """
    Calculate a co-occurrence matrix from a corpus of documents.
    
    Processes data in streaming batches to keep memory low even for very large
    corpora. When ``vocab`` is not provided, requires a restartable iterable
    (iterated twice: once for vocabulary building, once for counting). Lists,
    file-backed iterators, and restartable generator classes all work;
    single-use generators require a pre-built ``vocab``.
    
    Returns a CoocMatrix object with numpy-like indexing:
    
    - ``matrix["word1", "word2"]`` - single count (int)
    - ``matrix["word1"]`` - 1D row vector, shape (V,)
    - ``matrix[["word1", "word2"]]`` - 2D row submatrix, shape (N, V)
    - ``matrix.to_dataframe()`` - pandas DataFrame
    - ``matrix.to_dense()`` - numpy array
    
    Args:
        documents (Iterable[list[str]]): Iterable of tokenized documents, where
            each document is a list of tokens. Must be restartable when ``vocab``
            is not provided (iterated twice).
        horizon: Context window size relative to each word. Only applicable for method='window'.
            If not provided, defaults to 5 for window method. Must not be provided for 
            method='document'.
            - int: Symmetric window (e.g., 5 means 5 words on each side)
            - tuple: Asymmetric window (left, right), e.g., (0, 5) for right-only context
        method: Method for calculating co-occurrences:
            - 'window': Count within sliding window (default, uses horizon)
            - 'document': Bag-of-words within each document (ignores horizon)
        min_word_count: Minimum total count for a word to be included in auto-generated
            vocabulary. Ignored if vocab is provided. Default 1.
        min_doc_count: Minimum number of documents a word must appear in to be included
            in auto-generated vocabulary. Ignored if vocab is provided. Default 1.
        max_vocab_size: Maximum vocabulary size (most frequent words kept). Only applies
            to auto-generated vocabulary. Ignored if vocab is provided. Default None.
        vocab: Predefined vocabulary to use. If provided, this vocabulary is used exactly
            as given without any filtering (min_word_count, min_doc_count, and max_vocab_size
            are ignored). Words in vocab that don't appear in documents will still be
            included in the matrix (with zero counts). When provided, only a single pass
            over documents is needed (single-use generators are accepted).
        binary: If True, count co-occurrences as binary (0/1). Default False.
    
    Returns:
        CoocMatrix: Co-occurrence matrix object.
    
    Example:
        >>> from qhchina.analytics import cooc_matrix, LineSentenceFile
        >>> documents = LineSentenceFile("corpus.txt")
        >>> matrix = cooc_matrix(documents, horizon=5)
        >>> matrix["fox", "dog"]      # Scalar count
        42
        >>> matrix["fox"]             # 1D row vector, shape (V,)
        array([0, 0, 10, 8, 42, ...])
        >>> matrix[["fox", "dog"]]    # 2D submatrix, shape (2, V)
        array([[0, 0, 10, ...], [0, 3, 0, ...]])
        >>> df = matrix.to_dataframe()
    """
    if method not in ('window', 'document'):
        raise ValueError("method must be 'window' or 'document'")
    
    if method == 'document':
        if horizon is not None:
            raise ValueError(
                "The 'horizon' parameter is not applicable when method='document'. "
                "Document-based co-occurrence uses entire documents as context units. "
                "Please remove the 'horizon' argument or use method='window'."
            )
    elif method == 'window':
        if horizon is None:
            horizon = 5
    
    # Pass 1: Build vocabulary (streams through documents once)
    if vocab is not None:
        vocab_list = sorted(set(vocab))
    else:
        word_counts, document_counts, _ = build_vocab_from_iter(documents, max_length=None)
        
        filtered_vocab = {word for word, count in word_counts.items() 
                         if count >= min_word_count and document_counts[word] >= min_doc_count}
        
        if max_vocab_size and len(filtered_vocab) > max_vocab_size:
            filtered_vocab = set(sorted(filtered_vocab, 
                                       key=lambda word: word_counts[word], 
                                       reverse=True)[:max_vocab_size])
        
        vocab_list = sorted(filtered_vocab)
    
    word_to_index = {word: i for i, word in enumerate(vocab_list)}
    
    # Parse horizon into left/right for the window method
    if method == 'window':
        if isinstance(horizon, int):
            left_horizon, right_horizon = horizon, horizon
        else:
            left_horizon, right_horizon = horizon[0], horizon[1]
    else:
        left_horizon, right_horizon = 0, 0
    
    vocab_size = len(word_to_index)
    
    # Pass 2: Count co-occurrences (streams through documents again)
    if CYTHON_AVAILABLE:
        indptr, indices, data = calculate_cooc_matrix(
            documents, word_to_index,
            method=method,
            left_horizon=left_horizon,
            right_horizon=right_horizon,
            binary=binary,
        )
        cooc_sparse = sparse.csr_matrix(
            (data, indices, indptr), shape=(vocab_size, vocab_size)
        )
        if method == 'document':
            cooc_sparse.setdiag(0)
            cooc_sparse.eliminate_zeros()
    else:
        cooc_sparse = _cooc_python_fallback(
            documents, word_to_index, method, left_horizon, right_horizon, binary
        )
        
    return CoocMatrix(cooc_sparse, vocab_list, word_to_index)


def _cooc_python_fallback(
    documents: Iterable[list[str]],
    word_to_index: dict[str, int],
    method: str,
    left_horizon: int,
    right_horizon: int,
    binary: bool,
) -> sparse.csr_matrix:
    """
    Pure Python fallback for co-occurrence matrix calculation.
    
    Used when Cython extensions are not available. Supports both window and
    document methods via a single entry point.
    
    Args:
        documents: Iterable of tokenized documents.
        word_to_index: Mapping from vocabulary words to matrix indices.
        method: 'window' or 'document'.
        left_horizon: Number of positions to look left (window method).
        right_horizon: Number of positions to look right (window method).
        binary: If True, count presence (0/1) rather than frequency.
    
    Returns:
        Sparse CSR matrix of co-occurrence counts.
    """
    vocab_size = len(word_to_index)
    logger.debug(f"Using pure Python fallback for cooc_matrix ({method} method)")
    cooc_dict: dict[tuple[int, int], int] = defaultdict(int)
    
    if method == 'window':
        for document in documents:
            if not document:
                continue
            for i, word1 in enumerate(document):
                if word1 not in word_to_index:
                    continue
                idx1 = word_to_index[word1]
                start = max(0, i - left_horizon)
                end = min(len(document), i + right_horizon + 1)
                
                for j in range(start, end):
                    if j != i:
                        word2 = document[j]
                        if word2 in word_to_index:
                            idx2 = word_to_index[word2]
                            if binary:
                                cooc_dict[(idx1, idx2)] = 1
                            else:
                                cooc_dict[(idx1, idx2)] += 1
    else:
        for document in documents:
            if not document:
                continue
            doc_word_counts: dict[int, int] = {}
            for word in document:
                if word in word_to_index:
                    idx = word_to_index[word]
                    doc_word_counts[idx] = doc_word_counts.get(idx, 0) + 1
            
            unique_indices = list(doc_word_counts.keys())
            n_unique = len(unique_indices)
            
            for a in range(n_unique):
                idx_a = unique_indices[a]
                for b in range(a + 1, n_unique):
                    idx_b = unique_indices[b]
                    if binary:
                        cooc_dict[(idx_a, idx_b)] = 1
                        cooc_dict[(idx_b, idx_a)] = 1
                    else:
                        weight = doc_word_counts[idx_a] * doc_word_counts[idx_b]
                        cooc_dict[(idx_a, idx_b)] += weight
                        cooc_dict[(idx_b, idx_a)] += weight
    
    if not cooc_dict:
        return sparse.coo_matrix((vocab_size, vocab_size), dtype=np.int64).tocsr()
    
    rows, cols, data = zip(*((i, j, c) for (i, j), c in cooc_dict.items()))
    cooc_sparse = sparse.coo_matrix(
        (data, (rows, cols)), shape=(vocab_size, vocab_size), dtype=np.int64
    ).tocsr()
    
    if method == 'document':
        cooc_sparse.setdiag(0)
        cooc_sparse.eliminate_zeros()
    
    return cooc_sparse

def plot_collocates(
    collocates: list[dict] | pd.DataFrame,
    x_col: str = 'ratio_local',
    y_col: str = 'p_value',
    x_scale: str = 'log',
    y_scale: str = 'log',
    color: str | list[str] | None = None,
    colormap: str = 'viridis',
    color_by: str | None = None,
    title: str | None = None,
    figsize: tuple = (10, 8),
    fontsize: int = 10,
    show_labels: bool = False,
    label_top_n: int | None = None,
    alpha: float = 0.6,
    marker_size: int = 50,
    show_diagonal: bool = False,
    diagonal_color: str = 'red',
    filename: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None
) -> None:
    """
    Visualize collocation results as a 2D scatter plot.
    
    Creates a customizable scatter plot from collocation data. By default, plots
    ratio_local (x-axis) vs p_value (y-axis) with logarithmic scales, but allows
    full flexibility to plot any columns with any scale type.
    
    Args:
        collocates (list[dict] | pd.DataFrame): Output from find_collocates, 
            either as a list of dictionaries or DataFrame.
        x_col (str): Column name to plot on x-axis. Common choices: 'ratio_local', 
            'obs_local', 'exp_local', 'obs_global'. Default is 'ratio_local'.
        y_col (str): Column name to plot on y-axis. Common choices: 'p_value', 
            'obs_local', 'ratio_local', 'obs_global'. Default is 'p_value'.
        x_scale (str): Scale for x-axis. Options: 'log', 'linear', 'symlog', 'logit'.
            For ratio_local, 'log' makes the scale symmetric around 1. Default is 'log'.
        y_scale (str): Scale for y-axis. Options: 'log', 'linear', 'symlog', 'logit'.
            For p_value, 'log' is recommended to visualize small values. Default is 'log'.
        color (str | list[str] | None): Color(s) for the points. Can be a single 
            color string, list of colors, or None to use default.
        colormap (str): Matplotlib colormap to use when color_by is specified. 
            Default is 'viridis'.
        color_by (str | None): Column name to use for coloring points (e.g., 
            'obs_local', 'obs_global').
        title (str | None): Title for the plot.
        figsize (tuple): Figure size as (width, height) in inches. Default is (10, 8).
        fontsize (int): Base font size for labels. Default is 10.
        show_labels (bool): Whether to show collocate text labels next to points. 
            Default is False.
        label_top_n (int | None): If specified, only label the top N points. When 
            color_by is set, ranks by that column; otherwise ranks by y-axis values. 
            For p_value, labels smallest (most significant) values; for other metrics, 
            labels largest values.
        alpha (float): Transparency of points (0.0 to 1.0). Default is 0.6.
        marker_size (int): Size of markers. Default is 50.
        show_diagonal (bool): Whether to draw a diagonal reference line (y=x). Useful 
            for observed vs expected plots. Default is False.
        diagonal_color (str): Color of the diagonal reference line. Default is 'red'.
        filename (str | None): If provided, saves the figure to the specified file path.
        xlabel (str | None): Label for x-axis. If None, auto-generated from x_col 
            and x_scale.
        ylabel (str | None): Label for y-axis. If None, auto-generated from y_col 
            and y_scale.
    
    Returns:
        None: Displays the plot using matplotlib. To further customize, use plt.gca() 
            to get the current axes object after calling this function.
    
    Example:
        # Basic usage: ratio vs p-value with log scales (default)
        collocates = find_collocates(sentences, ['天'])
        plot_collocates(collocates)
        
        # Plot observed vs expected frequency
        plot_collocates(collocates, x_col='exp_local', y_col='obs_local',
        ...                 x_scale='linear', y_scale='linear')
        
        # With labels and custom styling
        plot_collocates(collocates, show_labels=True, label_top_n=20,
        ...                 color='red', title='Collocates of 天')
    """
    # Lazy import matplotlib
    import matplotlib.pyplot as plt
    
    if isinstance(collocates, list):
        if not collocates:
            raise ValueError("Empty collocates list provided")
        df = pd.DataFrame(collocates)
    else:
        df = collocates.copy()
    
    required_cols = [x_col, y_col, 'collocate']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}. Available: {list(df.columns)}")
    
    x = df[x_col].values
    y = df[y_col].values
    labels = df['collocate'].values
    
    # Handle zero/negative values for log scales
    if x_scale == 'log':
        zero_or_neg_x = (x <= 0).sum()
        if zero_or_neg_x > 0:
            logger.warning(f"{zero_or_neg_x} values in {x_col} are ≤ 0. Replacing with 1e-300 for log scale.")
            x = np.where(x <= 0, 1e-300, x)
    
    if y_scale == 'log':
        zero_or_neg_y = (y <= 0).sum()
        if zero_or_neg_y > 0:
            logger.warning(f"{zero_or_neg_y} values in {y_col} are ≤ 0. Replacing with 1e-300 for log scale.")
            y = np.where(y <= 0, 1e-300, y)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if color_by is not None:
        if color_by not in df.columns:
            raise ValueError(f"Column '{color_by}' not found in data. Available columns: {list(df.columns)}")
        color_values = df[color_by].values
        scatter = ax.scatter(x, y, c=color_values, cmap=colormap, alpha=alpha, 
                           s=marker_size, edgecolors='black', linewidths=0.5)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(color_by, fontsize=fontsize)
    else:
        point_color = color if color is not None else '#1f77b4'
        ax.scatter(x, y, c=point_color, alpha=alpha, s=marker_size, 
                  edgecolors='black', linewidths=0.5)
    
    if show_labels:
        if label_top_n is not None:
            if color_by is not None:
                sort_values = df[color_by].values
                if color_by == 'p_value':
                    indices_to_label = np.argsort(sort_values)[:label_top_n]
                else:
                    indices_to_label = np.argsort(sort_values)[-label_top_n:][::-1]
            else:
                if y_col == 'p_value':
                    indices_to_label = np.argsort(y)[:label_top_n]
                else:
                    indices_to_label = np.argsort(y)[-label_top_n:][::-1]
        else:
            indices_to_label = range(len(labels))
        
        for idx in indices_to_label:
            ax.annotate(labels[idx], (x[idx], y[idx]), 
                       fontsize=fontsize-2, alpha=0.8,
                       xytext=(5, 5), textcoords='offset points')
    
    if xlabel is None:
        scale_suffix = f' ({x_scale} scale)' if x_scale != 'linear' else ''
        xlabel = f'{x_col}{scale_suffix}'
    if ylabel is None:
        scale_suffix = f' ({y_scale} scale)' if y_scale != 'linear' else ''
        ylabel = f'{y_col}{scale_suffix}'
    
    ax.set_xlabel(xlabel, fontsize=fontsize+2)
    ax.set_ylabel(ylabel, fontsize=fontsize+2)
    if title:
        ax.set_title(title, fontsize=fontsize+4)
    
    if x_scale != 'linear':
        ax.set_xscale(x_scale)
    
    if y_scale != 'linear':
        ax.set_yscale(y_scale)
    
    ax.grid(True, alpha=0.3, linestyle='--')
    
    if show_diagonal:
        x_data = df[x_col].values
        y_data = df[y_col].values
        min_val = max(np.min(x_data), np.min(y_data))
        max_val = min(np.max(x_data), np.max(y_data))
        ax.plot([min_val, max_val], [min_val, max_val], '--', 
                color=diagonal_color, linewidth=2.5, zorder=1)
    
    if x_col == 'ratio_local':
        ax.axvline(1, color='gray', linestyle='--', linewidth=1, alpha=0.7, 
                   label='ratio = 1 (expected frequency)')
    
    legend_elements = ax.get_legend_handles_labels()[0]
    
    if len(legend_elements) > 0:
        ax.legend(fontsize=fontsize-2, loc='best', framealpha=0.9)
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, bbox_inches='tight', dpi=300)
    
    plt.show()


def kwic(
    sentences: Iterable[list[str]],
    target: str | list[str],
    horizon: int = 10,
    sort_by: str = 'right',
    separator: str = '',
    return_type: str = "dataframe",
    max_results: int | None = None,
    max_sentence_length: int | None = 256,
) -> pd.DataFrame | list[dict]:
    """
    Generate a Keywords in Context (KWIC) concordance for target words.
    
    Scans a corpus for occurrences of one or more target words and returns
    concordance lines showing left context, the keyword (node), and right
    context. Results can be sorted by right context (R1), left context (L1),
    or corpus position — the standard concordance sort options.
    
    Args:
        sentences (Iterable[list[str]]): Iterable of tokenized sentences.
        target (str | list[str]): Target word(s) to find concordance lines for.
        horizon (int): Number of context tokens to show on each side of the
            node. Default is 10.
        sort_by (str): How to sort concordance lines:
        
            - ``'right'``: Alphabetically by right context (standard R1 sort).
            - ``'left'``: Reverse alphabetically by last token of left context
              (standard L1 sort).
            - ``'position'``: Corpus order (by doc_index, then position).
            
            Default is ``'right'``.
        separator (str): String used to join context tokens for display columns.
            Default ``""`` (direct concatenation). Use
            ``" "`` for space-segmented text.
        return_type (str): Return type.
            - ``"dataframe"`` (default): return a pandas DataFrame.
            - ``"list"``: return a ``list[dict]``.
        max_results (int | None): Maximum number of concordance lines to
            return. None for no limit. Default None.
        max_sentence_length (int | None): Truncate sentences longer than this.
            None disables truncation. Default 256.
    
    Returns:
        pd.DataFrame or list[dict] with columns/keys:
        
            - **left** (str): Left context joined by ``separator``.
            - **node** (str): The keyword.
            - **right** (str): Right context joined by ``separator``.
            - **left_tokens** (list[str]): Left context as a token list.
            - **right_tokens** (list[str]): Right context as a token list.
            - **doc_index** (int): Index of the sentence in the corpus.
            - **position** (int): Token position of the node in the sentence.
    
    Example:
        >>> from qhchina.analytics import kwic
        >>> sentences = [
        ...     ["天", "下", "大", "乱", "民", "不", "聊", "生"],
        ...     ["天", "命", "不", "可", "违"],
        ...     ["王", "者", "以", "天", "下", "为", "公"],
        ... ]
        >>> kwic_df = kwic(
        ...     sentences,
        ...     target=["天", "天下"],
        ...     horizon=2,
        ...     sort_by="right",
        ...     separator="",
        ...     return_type="dataframe",
        ... )
        >>> preview = kwic_df[["left", "node", "right"]].head(10)
        >>> kwic_df.to_csv("kwic_lines.csv", index=False)
        >>> kwic_rows = kwic(sentences, target="天", horizon=1, return_type="list")
        >>> sample_kwic_rows = kwic_rows[:2]
    """
    return_type = _resolve_return_type(return_type)

    valid_sorts = {'right', 'left', 'position'}
    if sort_by not in valid_sorts:
        raise ValueError(f"sort_by must be one of {valid_sorts}, got '{sort_by}'")
    
    if isinstance(target, str):
        target = [target]
    target_set = set(target)
    
    if not target_set:
        raise ValueError("target cannot be empty")
    
    output_cols = ['left', 'node', 'right', 'left_tokens', 'right_tokens', 'doc_index', 'position']
    results: list[dict] = []
    doc_idx = 0
    hit_count = 0
    
    for batch in iter_batches(sentences, batch_words=100_000, max_length=max_sentence_length):
        for sentence in batch:
            for pos, token in enumerate(sentence):
                if token in target_set:
                    left_start = max(0, pos - horizon)
                    right_end = min(len(sentence), pos + horizon + 1)
                    
                    left_tokens = sentence[left_start:pos]
                    right_tokens = sentence[pos + 1:right_end]
                    
                    results.append({
                        'left': separator.join(left_tokens),
                        'node': token,
                        'right': separator.join(right_tokens),
                        'left_tokens': left_tokens,
                        'right_tokens': right_tokens,
                        'doc_index': doc_idx,
                        'position': pos,
                    })
                    hit_count += 1
                    
                    if max_results is not None and hit_count >= max_results:
                        break
            
            doc_idx += 1
            if max_results is not None and hit_count >= max_results:
                break
        if max_results is not None and hit_count >= max_results:
            break
    
    if sort_by == 'right':
        results.sort(key=lambda r: r['right'])
    elif sort_by == 'left':
        results.sort(key=lambda r: r['left_tokens'][-1] if r['left_tokens'] else '')
    elif sort_by == 'position':
        results.sort(key=lambda r: (r['doc_index'], r['position']))
    
    if return_type == "list":
        return results

    df = pd.DataFrame(results, columns=output_cols) if results else pd.DataFrame(columns=output_cols)
    return df


def ngram_frequencies(
    sentences: Iterable[list[str]],
    n: int | tuple[int, int] = 2,
    separator: str = '',
    min_count: int = 1,
    stopwords: Iterable[str] | None = None,
    max_results: int | None = None,
    return_type: str = "dataframe",
) -> pd.DataFrame | list[dict]:
    """
    Count the n-grams (sequences of n consecutive tokens) in a corpus.

    Produces a frequency list of word n-grams, also known as lexical bundles
    or clusters, sorted from most to least frequent (ties in alphabetical
    order). N-grams are counted within sentences and never cross sentence
    boundaries. With ``n=1`` this is an ordinary word frequency list; with a
    range such as ``n=(1, 3)``, n-grams of all lengths are listed together.

    Args:
        sentences (Iterable[list[str]]): Iterable of tokenized sentences.
        n (int | tuple[int, int]): Number of tokens per n-gram, or an inclusive
            range ``(min_n, max_n)`` of lengths. Default is 2.
        separator (str): String used to join the tokens of an n-gram in the
            ``ngram`` column. Default ``""`` (direct concatenation). Use
            ``" "`` to keep word boundaries visible.
        min_count (int): Minimum frequency for an n-gram to be included.
            Default is 1.
        stopwords (Iterable[str] | None): Tokens to exclude. N-grams that
            contain any of them are dropped. Default None.
        max_results (int | None): Maximum number of n-grams to return (the
            most frequent ones). None for no limit. Default None.
        return_type (str): Return type.
            - ``"dataframe"`` (default): return a pandas DataFrame.
            - ``"list"``: return a ``list[dict]``.

    Returns:
        pd.DataFrame or list[dict] with columns/keys:

            - **ngram** (str): The n-gram joined by ``separator``.
            - **tokens** (list[str]): The n-gram as a token list.
            - **frequency** (int): Number of occurrences.
            - **relative_frequency** (float): Frequency divided by the total
              number of n-grams of the same length in the corpus (counted
              before ``min_count`` and ``stopwords`` are applied).

    Raises:
        ValueError: If ``n`` or ``return_type`` is invalid.
        TypeError: If ``sentences`` contains strings instead of token lists.

    Example:
        >>> from qhchina.analytics import ngram_frequencies
        >>> sentences = [
        ...     ["天", "下", "大", "乱"],
        ...     ["天", "下", "为", "公"],
        ... ]
        >>> df = ngram_frequencies(sentences, n=2)
        >>> df[["ngram", "frequency"]].head(2)
          ngram  frequency
        0    天下          2
        1    下为          1
        >>> rows = ngram_frequencies(sentences, n=2, min_count=2, return_type="list")
        >>> rows[0]["ngram"], rows[0]["frequency"]
        ('天下', 2)
        >>> ngram_frequencies(sentences, n=(1, 2), min_count=2)["ngram"].tolist()
        ['下', '天', '天下']
    """
    return_type = _resolve_return_type(return_type)
    min_n, max_n = n if isinstance(n, tuple) and len(n) == 2 else (n, n)
    if not (all(isinstance(size, int) and not isinstance(size, bool) for size in (min_n, max_n))
            and 1 <= min_n <= max_n):
        raise ValueError(
            f"n must be a positive integer or a (min_n, max_n) tuple with "
            f"1 <= min_n <= max_n, got {n!r}"
        )

    counts: Counter = Counter()
    for sentence in sentences:
        if isinstance(sentence, str):
            raise TypeError(
                "sentences must be an iterable of token lists, e.g. [['天', '下'], ...]; "
                "got a string"
            )
        sentence = list(sentence)
        for size in range(min_n, max_n + 1):
            for i in range(len(sentence) - size + 1):
                counts[tuple(sentence[i:i + size])] += 1

    # Total number of n-grams of each length, for relative frequencies
    totals: Counter = Counter()
    for ngram, count in counts.items():
        totals[len(ngram)] += count

    stopword_set = set(stopwords) if stopwords else set()

    output_cols = ['ngram', 'tokens', 'frequency', 'relative_frequency']
    items = [
        (ngram, count) for ngram, count in counts.items()
        if count >= min_count and not stopword_set.intersection(ngram)
    ]
    items.sort(key=lambda item: (-item[1], item[0]))
    if max_results is not None:
        items = items[:max_results]

    results = [
        {
            'ngram': separator.join(ngram),
            'tokens': list(ngram),
            'frequency': count,
            'relative_frequency': count / totals[len(ngram)],
        }
        for ngram, count in items
    ]

    if return_type == "list":
        return results

    return pd.DataFrame(results, columns=output_cols) if results else pd.DataFrame(columns=output_cols)


def compare_collocates(
    corpus_a: Iterable[list[str]],
    corpus_b: Iterable[list[str]],
    target_words: str | list[str],
    method: str = 'window',
    horizon: int | tuple | None = None,
    min_obs: int = 5,
    stable_threshold: float = 0.1,
    return_type: str = "dataframe",
    **kwargs,
) -> pd.DataFrame | list[dict]:
    """
    Compare collocates of target words between two corpora.
    
    Runs collocation analysis on each corpus separately, then merges the
    results to show which collocates strengthened, weakened, appeared, or
    disappeared between the two corpora.
    
    Args:
        corpus_a (Iterable[list[str]]): First corpus (tokenized sentences).
            Must be restartable.
        corpus_b (Iterable[list[str]]): Second corpus (tokenized sentences).
            Must be restartable.
        target_words (str | list[str]): Target word(s) to compare collocates for.
        method (str): Collocation method (``'window'`` or ``'sentence'``).
            Default ``'window'``.
        horizon (int | tuple | None): Context window size. See
            ``find_collocates`` for details. Default None (uses 5 for
            window method).
        min_obs (int): Minimum observed co-occurrence in either corpus for a
            collocate to be included. Default 5.
        stable_threshold (float): Minimum absolute ``log_ratio_change`` for a
            collocate to be classified as ``'strengthened'`` or ``'weakened'``
            rather than ``'stable'``. Default 0.1.
        return_type (str): Return type.
            - ``"dataframe"`` (default): return a pandas DataFrame.
            - ``"list"``: return a ``list[dict]``.
        **kwargs: Additional keyword arguments passed to ``find_collocates``
            (e.g., ``alternative``, ``batch_words``, ``max_sentence_length``).
    
    Returns:
        pd.DataFrame or list[dict] with columns/keys:
        
            - **target** (str): The target word.
            - **collocate** (str): The co-occurring word.
            - **ratio_a** (float): Observed/expected ratio in corpus A.
            - **ratio_b** (float): Observed/expected ratio in corpus B.
            - **log_ratio_change** (float): ``log2(ratio_b / ratio_a)``.
              Positive = strengthened in B, negative = weakened in B.
            - **obs_a** (int): Observed count in corpus A.
            - **obs_b** (int): Observed count in corpus B.
            - **p_value_a** (float): P-value in corpus A.
            - **p_value_b** (float): P-value in corpus B.
            - **status** (str): One of ``'strengthened'``, ``'weakened'``,
              ``'appeared'`` (only in B), ``'disappeared'`` (only in A),
              or ``'stable'``.

    Example:
        >>> from qhchina.analytics import compare_collocates
        >>> corpus_a = [
        ...     ["朝廷", "整顿", "赋税", "制度", "人民", "负担"],
        ...     ["人民", "议论", "赋税", "偏重"],
        ...     ["朝廷", "强调", "财政", "稳定"],
        ... ]
        >>> corpus_b = [
        ...     ["朝廷", "改革", "赋税", "制度", "人民", "受益"],
        ...     ["人民", "支持", "新政", "朝廷"],
        ...     ["赋税", "趋于", "公平", "民生", "改善"],
        ... ]
        >>> cmp_df = compare_collocates(
        ...     corpus_a,
        ...     corpus_b,
        ...     target_words=["朝廷", "赋税"],
        ...     method="window",
        ...     horizon=2,
        ...     min_obs=1,
        ...     return_type="dataframe",
        ... )
        >>> cmp_df["status"].value_counts().sort_index()
        status
        appeared        6
        disappeared     6
        strengthened    3
        weakened        1
        Name: count, dtype: int64

        Most collocates occur in only one corpus (``appeared`` / ``disappeared``).
        The ones found in both show how the association changed:

        >>> shared = cmp_df[cmp_df["status"].isin(["strengthened", "weakened"])]
        >>> shared[["target", "collocate", "ratio_a", "ratio_b", "log_ratio_change", "status"]].round(2)
           target collocate  ratio_a  ratio_b  log_ratio_change        status
        12     赋税        人民     1.71     1.08             -0.66      weakened
        13     赋税        制度     1.71     2.17              0.34  strengthened
        14     赋税        朝廷     0.86     1.08              0.34  strengthened
        15     朝廷        赋税     1.50     1.62              0.12  strengthened
        >>> cmp_df.to_csv("collocate_comparison.csv", index=False)

        With ``return_type="list"``, each row is a dict with the same keys:

        >>> cmp_rows = compare_collocates(
        ...     corpus_a, corpus_b, target_words="赋税", min_obs=1, return_type="list"
        ... )
        >>> row = cmp_rows[0]
        >>> {key: row[key] for key in ("target", "collocate", "obs_a", "obs_b", "status")}
        {'target': '赋税', 'collocate': '偏重', 'obs_a': 1, 'obs_b': 0, 'status': 'disappeared'}
    """
    return_type = _resolve_return_type(return_type)

    colloc_kwargs = dict(
        method=method,
        horizon=horizon,
        return_type="dataframe",
        sort_by='obs_local',
        ascending=False,
        **kwargs,
    )
    
    df_a = find_collocates(corpus_a, target_words, **colloc_kwargs)
    df_b = find_collocates(corpus_b, target_words, **colloc_kwargs)
    
    if df_a.empty and df_b.empty:
        cols = [
            'target', 'collocate', 'ratio_a', 'ratio_b', 'log_ratio_change',
            'obs_a', 'obs_b', 'p_value_a', 'p_value_b', 'status',
        ]
        if return_type == "list":
            return []
        empty_df = pd.DataFrame(columns=cols)
        return empty_df
    
    merged = pd.merge(
        df_a[['target', 'collocate', 'ratio_local', 'obs_local', 'p_value']],
        df_b[['target', 'collocate', 'ratio_local', 'obs_local', 'p_value']],
        on=['target', 'collocate'],
        how='outer',
        suffixes=('_a', '_b'),
    )
    
    merged = merged.rename(columns={
        'ratio_local_a': 'ratio_a',
        'ratio_local_b': 'ratio_b',
        'obs_local_a': 'obs_a',
        'obs_local_b': 'obs_b',
        'p_value_a': 'p_value_a',
        'p_value_b': 'p_value_b',
    })
    
    merged['obs_a'] = merged['obs_a'].fillna(0).astype(int)
    merged['obs_b'] = merged['obs_b'].fillna(0).astype(int)
    
    if min_obs > 0:
        mask = (merged['obs_a'] >= min_obs) | (merged['obs_b'] >= min_obs)
        merged = merged[mask].copy()
    
    in_a = merged['ratio_a'].notna()
    in_b = merged['ratio_b'].notna()
    
    with np.errstate(divide='ignore', invalid='ignore'):
        log_change = np.where(
            in_a & in_b,
            np.log2(merged['ratio_b'].fillna(0) / merged['ratio_a'].fillna(0).replace(0, np.nan)),
            np.nan,
        )
    merged['log_ratio_change'] = log_change
    
    conditions = [
        ~in_a & in_b,
        in_a & ~in_b,
        in_a & in_b & (log_change > stable_threshold),
        in_a & in_b & (log_change < -stable_threshold),
    ]
    choices = ['appeared', 'disappeared', 'strengthened', 'weakened']
    merged['status'] = np.select(conditions, choices, default='stable')
    
    merged = merged.sort_values(
        by='log_ratio_change', key=lambda s: s.abs().fillna(float('inf')),
        ascending=False,
    ).reset_index(drop=True)
    
    output_cols = [
        'target', 'collocate', 'ratio_a', 'ratio_b', 'log_ratio_change',
        'obs_a', 'obs_b', 'p_value_a', 'p_value_b', 'status',
    ]
    merged = merged[output_cols]
    
    if return_type == "list":
        return merged.to_dict('records')
    return merged