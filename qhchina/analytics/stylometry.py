"""
Stylometry module for authorship attribution and document clustering.

Inspired by the R package 'stylo' (https://github.com/computationalstylistics/stylo),
a much more comprehensive implementation for computational stylistics.

Workflow:
1. Create a Stylometry instance with desired parameters
2. Call fit_transform() with your corpus (dict or list of tokenized documents)
3. Analyze with: plot(), dendrogram(), most_similar(), similarity(), distance(), predict()

Two modes for supervised learning:
- 'centroid': Aggregate all author texts into one profile, compare disputed text to centroids
- 'instance': Keep individual texts separate, find nearest neighbor among all texts
"""

import logging
import warnings
from collections import Counter
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .cython_ext.statistics import batch_fisher_exact, batch_chi2, batch_log_likelihood
from .vectors import cosine_similarity as _cosine_similarity, cosine_distance
from ..helpers.stats import validate_filters, apply_p_value_correction, VALID_CORRECTIONS

logger = logging.getLogger("qhchina.analytics.stylometry")


__all__ = [
    'Stylometry',
    'compare_corpora',
    'extract_mfw',
    'burrows_delta',
    'cosine_distance',
    'manhattan_distance',
    'euclidean_distance',
    'eder_delta',
    'get_relative_frequencies',
    'compute_yule_k',
    'type_token_ratio',
    'mattr',
]


_SUPPORTED_TABULAR_EXPORT_SUFFIXES = {".csv", ".tsv", ".txt", ".json"}


def _resolve_tabular_output(output: str | None) -> tuple[str, Path | None]:
    """Resolve tabular output mode and optional output path."""
    if output is None or output == "dataframe":
        return "dataframe", None
    if output == "list":
        return "list", None
    if not isinstance(output, str):
        raise ValueError("output must be 'dataframe', 'list', or a file path string")

    path = Path(output)
    suffix = path.suffix.lower()
    if not suffix:
        raise ValueError(
            "File output path must include an extension. "
            "Supported extensions are: .csv, .tsv, .txt, .json"
        )
    if suffix not in _SUPPORTED_TABULAR_EXPORT_SUFFIXES:
        raise ValueError(
            f"Unsupported output file extension '{suffix}'. "
            "Supported extensions are: .csv, .tsv, .txt, .json"
        )
    return "file", path


def _write_tabular_output(df: pd.DataFrame, output_path: Path) -> None:
    """Write a tabular DataFrame to disk based on file extension."""
    suffix = output_path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(output_path, index=False)
    elif suffix in {".tsv", ".txt"}:
        df.to_csv(output_path, sep="\t", index=False)
    elif suffix == ".json":
        df.to_json(output_path, orient="records", force_ascii=False, indent=2)


# =============================================================================
# Standalone Functions
# =============================================================================

def extract_mfw(ngram_counts: Counter, n: int = 100) -> list[str]:
    """
    Extract the Most Frequent Words (MFW) from a frequency counter.
    
    Args:
        ngram_counts (Counter): A Counter object with n-gram/word frequencies.
        n (int): Number of most frequent items to return (default: 100).
    
    Returns:
        list: The n most common n-grams/words, ordered by frequency.
    
    Example:
        from collections import Counter
        from qhchina.analytics.stylometry import extract_mfw
        counts = Counter(['的', '是', '了', '的', '我', '的'])
        mfw = extract_mfw(counts, n=2)
        print(mfw)
        ['的', '是']
    """
    return [ngram for ngram, _ in ngram_counts.most_common(n)]


def burrows_delta(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute Burrows' Delta distance between two feature vectors.
    
    A classic stylometric measure for authorship attribution. Calculates the
    mean absolute difference between z-score normalized frequency vectors.
    Lower values indicate more similar writing styles.
    
    Args:
        vec_a (np.ndarray): First z-score feature vector.
        vec_b (np.ndarray): Second z-score feature vector.
    
    Returns:
        float: Burrows' Delta distance (lower = more similar).
    
    Reference:
        Burrows, J. (2002). "Delta: A measure of stylistic difference and a guide
        to likely authorship." Literary and Linguistic Computing, 17(3), 267-287.

    Example:
        >>> import numpy as np
        >>> from qhchina.analytics.stylometry import burrows_delta
        >>> # z-scores of the five most frequent words in two texts
        >>> text_a = np.array([1.3, 0.2, -0.5, 0.8, -1.1])
        >>> text_b = np.array([0.9, -0.4, -0.3, 1.0, -0.6])
        >>> print(round(burrows_delta(text_a, text_b), 3))
        0.38
    """
    return np.mean(np.abs(vec_a - vec_b))


def manhattan_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute Manhattan (L1) distance between two vectors.
    
    Args:
        vec_a (np.ndarray): First feature vector.
        vec_b (np.ndarray): Second feature vector.
    
    Returns:
        float: Sum of absolute differences between corresponding elements.

    Example:
        >>> import numpy as np
        >>> from qhchina.analytics.stylometry import manhattan_distance
        >>> text_a = np.array([1.3, 0.2, -0.5, 0.8, -1.1])
        >>> text_b = np.array([0.9, -0.4, -0.3, 1.0, -0.6])
        >>> print(round(manhattan_distance(text_a, text_b), 3))
        1.9
    """
    return np.sum(np.abs(vec_a - vec_b))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute Euclidean (L2) distance between two vectors.
    
    Args:
        vec_a (np.ndarray): First feature vector.
        vec_b (np.ndarray): Second feature vector.
    
    Returns:
        float: Square root of sum of squared differences.

    Example:
        >>> import numpy as np
        >>> from qhchina.analytics.stylometry import euclidean_distance
        >>> text_a = np.array([1.3, 0.2, -0.5, 0.8, -1.1])
        >>> text_b = np.array([0.9, -0.4, -0.3, 1.0, -0.6])
        >>> print(round(euclidean_distance(text_a, text_b), 3))
        0.922
    """
    return np.sqrt(np.sum((vec_a - vec_b) ** 2))


def eder_delta(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Eder's Delta distance: a variation of Burrows' Delta with different weighting.
    
    Eder's Delta squares the differences and takes the square root of the mean,
    giving more weight to larger differences. It also normalizes by vector length.
    
    Formula: $\\Delta_E = \\sqrt{\\frac{1}{n} \\sum_{i=1}^{n} (a_i - b_i)^2}$
    
    Reference: Eder, M. (2013). "Mind your corpus: systematic errors in authorship attribution"

    Example:
        >>> import numpy as np
        >>> from qhchina.analytics.stylometry import eder_delta
        >>> # z-scores ordered from most to least frequent word
        >>> text_a = np.array([1.3, 0.2, -0.5, 0.8, -1.1])
        >>> text_b = np.array([0.9, -0.4, -0.3, 1.0, -0.6])
        >>> print(round(eder_delta(text_a, text_b), 3))
        0.412
    """
    n = len(vec_a)
    if n == 0:
        return 0.0
    return np.sqrt(np.sum((vec_a - vec_b) ** 2) / n)


def get_relative_frequencies(items: list[str]) -> dict[str, float]:
    """
    Compute relative frequencies for a list of items (tokens or n-grams).
    
    Returns:
        Dict mapping each unique item to its relative frequency (count / total)

    Example:
        >>> from qhchina.analytics.stylometry import get_relative_frequencies
        >>> get_relative_frequencies(list("人人为我我为人人"))
        {'人': 0.5, '为': 0.25, '我': 0.25}
    """
    if not items:
        return {}
    counts = Counter(items)
    total = len(items)
    return {item: count / total for item, count in counts.items()}


def compute_yule_k(tokens: list[str]) -> float:
    """
    Compute Yule's K characteristic for vocabulary richness.
    
    Yule's K is a measure of lexical diversity that is relatively independent
    of text length. Higher values indicate less diverse vocabulary.
    
    Formula: $K = 10^4 \\cdot \\frac{M_2 - M_1}{M_1^2}$
    
    where $M_1$ = total tokens, $M_2 = \\sum_r r^2 \\cdot V_r$ (sum of frequency squared 
    times count of words with that frequency)
    
    Args:
        tokens: List of tokens
        
    Returns:
        Yule's K value (typically between 50-200 for normal texts)

    Example:
        >>> from qhchina.analytics.stylometry import compute_yule_k
        >>> # Repetitive text: "雨" and "打在" keep coming back
        >>> round(compute_yule_k(list("雨下了一夜雨还在下雨打在窗上雨打在瓦上")), 1)
        664.8
        >>> # No character repeats: the lowest possible value
        >>> compute_yule_k(list("夜雨初歇檐角滴翠远山浮出一抹淡青晨钟渐起"))
        0.0
    """
    if not tokens:
        return 0.0
    
    freq_counts = Counter(tokens)
    m1 = len(tokens)  # Total number of tokens
    
    # Count how many words have each frequency
    freq_of_freqs = Counter(freq_counts.values())
    
    # M2 = sum of (r^2 * V_r) where V_r is number of words appearing r times
    m2 = sum(r * r * v_r for r, v_r in freq_of_freqs.items())
    
    if m1 <= 1:
        return 0.0
    
    # Yule's K formula
    k = 10000 * (m2 - m1) / (m1 * m1)
    return k


def type_token_ratio(tokens: Iterable[str], variant: str = 'standard') -> float:
    """
    Calculate Type-Token Ratio (TTR) for lexical diversity.
    
    TTR measures lexical diversity - the ratio of unique words (types)
    to total words (tokens). Higher values indicate more diverse vocabulary.
    
    Note: Standard TTR is sensitive to text length (longer texts tend to
    have lower TTR). Use 'root' or 'log' variants for length-normalized
    measures, or use ``mattr()`` for comparing texts of different lengths.
    
    Args:
        tokens: Iterable of string tokens (e.g., list of words from a text).
        variant: Calculation method:
            - 'standard': types / tokens (range: 0.0 to 1.0)
            - 'root': types / sqrt(tokens) - Guiraud's R
            - 'log': log(types) / log(tokens) - Herdan's C
    
    Returns:
        The TTR value. For 'standard', this is between 0.0 and 1.0.
        For 'root' and 'log', values vary based on text size.
    
    Raises:
        ValueError: If variant is not recognized or tokens is empty.
    
    Example:
        >>> from qhchina.analytics import type_token_ratio
        >>> tokens = ['我', '爱', '北京', '天安门', '天安门', '上', '太阳', '升']
        >>> type_token_ratio(tokens)
        0.875
        >>> type_token_ratio(tokens, variant='root')
        2.474...
    """
    if variant not in ('standard', 'root', 'log'):
        raise ValueError(
            f"variant must be 'standard', 'root', or 'log', got '{variant}'"
        )
    
    # Convert to list if needed (to allow multiple iterations)
    if not isinstance(tokens, list):
        tokens = list(tokens)
    
    n_tokens = len(tokens)
    if n_tokens == 0:
        raise ValueError("Cannot calculate TTR for empty token sequence")
    
    n_types = len(set(tokens))
    
    if variant == 'standard':
        return n_types / n_tokens
    elif variant == 'root':
        # Guiraud's R: types / sqrt(tokens)
        return n_types / np.sqrt(n_tokens)
    else:  # log
        # Herdan's C: log(types) / log(tokens)
        if n_tokens == 1:
            return 1.0  # Edge case: single token
        return np.log(n_types) / np.log(n_tokens)


def mattr(tokens: Iterable[str], window_size: int = 500) -> float:
    """
    Calculate Moving Average Type-Token Ratio (MATTR).
    
    MATTR is more reliable than standard TTR for comparing texts of
    different lengths. It calculates TTR for a sliding window across
    the token sequence and returns the mean.
    
    Args:
        tokens: Iterable of string tokens (e.g., list of words from a text).
        window_size: Number of tokens per window. Default is 500,
            which is standard in the literature. Smaller windows
            give higher MATTR values.
    
    Returns:
        Mean TTR across all windows (0.0 to 1.0).
    
    Raises:
        ValueError: If tokens has fewer than window_size elements.
    
    Example:
        >>> from qhchina.analytics import mattr
        >>> tokens = ['word'] * 1000  # 1000 identical tokens
        >>> mattr(tokens, window_size=100)
        0.01
        >>> 
        >>> # More diverse text
        >>> diverse_tokens = [f'word_{i}' for i in range(1000)]
        >>> mattr(diverse_tokens, window_size=100)
        1.0
    
    Reference:
        Covington, M. A., & McFall, J. D. (2010). Cutting the Gordian knot:
        The moving-average type-token ratio (MATTR). Journal of Quantitative
        Linguistics, 17(2), 94-100.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be positive, got {window_size}")
    
    # Convert to list for indexing
    if not isinstance(tokens, list):
        tokens = list(tokens)
    
    n_tokens = len(tokens)
    
    if n_tokens < window_size:
        raise ValueError(
            f"Token sequence has {n_tokens} tokens, but window_size is {window_size}. "
            f"Use a smaller window_size or provide more tokens."
        )
    
    # Calculate TTR for each window position
    n_windows = n_tokens - window_size + 1
    ttr_sum = 0.0
    
    # Use a sliding window with incremental updates for efficiency
    window_counts: Counter = Counter(tokens[:window_size])
    ttr_sum += len(window_counts) / window_size
    
    for i in range(1, n_windows):
        # Remove token leaving the window
        leaving = tokens[i - 1]
        window_counts[leaving] -= 1
        if window_counts[leaving] == 0:
            del window_counts[leaving]
        
        # Add token entering the window
        entering = tokens[i + window_size - 1]
        window_counts[entering] += 1
        
        # Calculate TTR for this window
        ttr_sum += len(window_counts) / window_size
    
    return ttr_sum / n_windows


# =============================================================================
# Main Stylometry Class
# =============================================================================

class Stylometry:
    """
    Stylometry for authorship attribution and document clustering.
    
    Implements classic and modern stylometric methods for analyzing writing style,
    comparing authors, and attributing disputed texts. Inspired by the R package
    'stylo' but designed for Chinese text analysis.
    
    Args:
        n_features (int): Number of most frequent n-grams to use as features (default: 100).
            Higher values capture more stylistic variation but may include noise.
        ngram_range (tuple): Range of n-gram sizes as (min_n, max_n). Default (1, 1) uses
            only unigrams (single tokens). Use (2, 2) for bigrams only, or (1, 2) to pool
            unigrams and bigrams together. When multiple n-gram sizes are pooled, the top
            ``n_features`` are selected from the combined set ranked by corpus frequency,
            so the final feature set may contain a mix of different n-gram sizes.
        transform (str): Feature transformation method:
            - 'zscore': Z-score normalization (default, recommended for Delta methods)
            - 'tfidf': TF-IDF weighting
        distance (str): Distance metric for comparing documents:
            - 'cosine': Cosine distance (default)
            - 'burrows_delta': Classic Burrows' Delta
            - 'manhattan': Manhattan/L1 distance
            - 'euclidean': Euclidean/L2 distance
            - 'eder_delta': Eder's Delta variant
        classifier (str): Classification method for authorship attribution:
            - 'delta': Delta-based nearest neighbor (default)
            - 'svm': Linear Support Vector Machine with calibrated probabilities.
              Requires at least 2 documents per author.
        cull (float): Minimum document frequency ratio (0.0-1.0). N-grams appearing in
            fewer than cull*100% of documents are removed. Helps filter rare words.
            Default: None (no culling).
        min_variance (float): Minimum variance threshold for features. Features with
            variance (across documents) below this threshold are removed after the
            top n_features are selected. Useful for filtering features that don't
            vary enough to discriminate between authors. Default: None (no filtering).
            Typical values for relative frequency features: 1e-6 to 1e-4.
        mode (str): Attribution mode for delta classifier:
            - 'centroid': Compare to author centroids (averaged profiles)
            - 'instance': Compare to individual text instances

    Example:
        Two invented writers describe the same mountain town: a terse chronicler
        in Classical Chinese and a chatty storyteller in the vernacular. Each
        text is split into characters, and the model learns both styles:

        >>> from qhchina.analytics import Stylometry
        >>> chronicler = [
        ...     "镇北有山曰青崖其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉",
        ...     "岁大旱泉不竭乡人以为神乃立祠于泉侧春秋祭之至今不废",
        ...     "镇东三里为茶山其地多雾故茶味醇厚商贾争购之岁入颇丰",
        ...     "寺在崖下创于前代后毁于火僧散而寺废唯古钟犹存其声清越",
        ... ]
        >>> storyteller = [
        ...     "老周的茶馆就开在桥头每天天不亮他就把炉子生起来等着赶集的人进来喝一碗热茶",
        ...     "那年夏天的雨下了整整一个月河水涨得老高大家都说青崖上的老松树要被冲倒了",
        ...     "画师住进废寺的时候谁也不知道他是从哪儿来的他只说自己喜欢听那口旧钟的声音",
        ...     "茶山上的雾一散采茶的姑娘们就唱起歌来歌声顺着山坡一直飘到镇子里",
        ... ]
        >>> corpus = {
        ...     "chronicler": [list(text) for text in chronicler],
        ...     "storyteller": [list(text) for text in storyteller],
        ... }
        >>> stylo = Stylometry(n_features=30, ngram_range=(1, 2))
        >>> stylo.fit_transform(corpus)

        Attribute two unsigned passages:

        >>> unsigned = list("他们说寺里那口钟到了夜里会自己响起来可是谁也没有真的听见过")
        >>> stylo.predict_author(unsigned)
        'storyteller'
        >>> [(author, round(delta, 2)) for author, delta in stylo.predict(unsigned, k=2)]
        [('storyteller', 0.65), ('chronicler', 1.35)]
        >>> stylo.predict_author(list("崖下旧有画师居之不知其姓名或曰前朝之遗民也"))
        'chronicler'

        Visualize how the documents group:

        >>> stylo.plot(method="pca")   # scatter plot of all documents
        >>> stylo.dendrogram()         # hierarchical clustering tree
    """
    
    # Registries for extensibility
    DISTANCE_FUNCTIONS = {
        'burrows_delta': burrows_delta,
        'cosine': cosine_distance,
        'manhattan': manhattan_distance,
        'euclidean': euclidean_distance,
        'eder_delta': eder_delta,
    }
    
    VALID_TRANSFORMS = ('zscore', 'tfidf')
    VALID_CLASSIFIERS = ('delta', 'svm')
    VALID_MODES = ('centroid', 'instance')
    VALID_CLUSTERING_METHODS = ('single', 'complete', 'average', 'weighted', 'ward')
    
    def __init__(
        self,
        n_features: int = 100,
        ngram_range: tuple[int, int] = (1, 1),
        transform: str = 'zscore',
        distance: str = 'cosine',
        classifier: str = 'delta',
        cull: float | None = None,
        min_variance: float | None = None,
        mode: str = 'centroid',
    ):
        # Validate n_features
        if not isinstance(n_features, int):
            raise TypeError(f"n_features must be an integer, got {type(n_features).__name__}")
        if n_features < 1:
            raise ValueError(f"n_features must be at least 1, got {n_features}")
        
        # Validate ngram_range
        if not isinstance(ngram_range, tuple) or len(ngram_range) != 2:
            raise TypeError(f"ngram_range must be a tuple of (min_n, max_n), got {ngram_range}")
        min_n, max_n = ngram_range
        if not (isinstance(min_n, int) and isinstance(max_n, int)):
            raise TypeError(f"ngram_range values must be integers")
        if min_n < 1 or max_n < min_n:
            raise ValueError(f"ngram_range must satisfy 1 <= min_n <= max_n, got {ngram_range}")
        
        # Validate transform
        if transform not in self.VALID_TRANSFORMS:
            raise ValueError(f"transform must be one of {self.VALID_TRANSFORMS}, got '{transform}'")
        
        # Validate distance metric
        if distance not in self.DISTANCE_FUNCTIONS:
            raise ValueError(f"distance must be one of {list(self.DISTANCE_FUNCTIONS.keys())}, got '{distance}'")
        
        # Validate classifier
        if classifier not in self.VALID_CLASSIFIERS:
            raise ValueError(f"classifier must be one of {self.VALID_CLASSIFIERS}, got '{classifier}'")
        
        # Validate cull
        if cull is not None:
            if not isinstance(cull, (int, float)) or not (0.0 < cull < 1.0):
                raise ValueError(f"cull must be a float between 0 and 1, got {cull}")
        
        # Validate min_variance
        if min_variance is not None:
            if not isinstance(min_variance, (int, float)) or min_variance < 0:
                raise ValueError(f"min_variance must be a non-negative number, got {min_variance}")
        
        # Validate mode
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got '{mode}'")
        
        # Store parameters
        self.n_features = n_features
        self.ngram_range = ngram_range
        self.transform_type = transform
        self.distance_metric = distance
        self.classifier = classifier
        self.cull = cull
        self.min_variance = min_variance
        self.mode = mode
        
        # Feature vocabulary learned from corpus
        self.features: list[str] = []  # Selected n-gram features
        self.feature_means: np.ndarray | None = None  # For z-score
        self.feature_stds: np.ndarray | None = None   # For z-score
        self.idf_weights: np.ndarray | None = None    # For TF-IDF
        
        # Author information
        self.authors: list[str] = []
        
        # Document storage - extensible structure
        # Each doc has: tokens, ngrams, ngram_freqs, yule_k, etc.
        self._doc_features: dict[str, dict] = {}
        
        # Transformed vectors for classification
        self.document_vectors: list[np.ndarray] = []
        self.document_labels: list[str] = []  # Author name for each document
        self.document_ids: list[str] = []     # Unique ID for each document
        
        # Centroid mode: one vector per author
        self.author_centroids: dict[str, np.ndarray] = {}
        
        # Mapping from doc_id to index for fast lookup
        self._doc_id_to_index: dict[str, int] = {}
        
        # SVM model (fitted on demand)
        self._svm_model = None
        
        self._is_fitted: bool = False
    
    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    def _get_distance_fn(self, distance: str | None = None) -> tuple[Callable, str]:
        """Get the distance function, using provided metric or falling back to default."""
        metric = distance if distance is not None else self.distance_metric
        if metric not in self.DISTANCE_FUNCTIONS:
            raise ValueError(f"distance must be one of {list(self.DISTANCE_FUNCTIONS.keys())}, got '{metric}'")
        return self.DISTANCE_FUNCTIONS[metric], metric

    @staticmethod
    def _distances_to_vectors(
        query: np.ndarray,
        vectors: np.ndarray,
        metric: str,
    ) -> np.ndarray:
        """Vectorize distances from one query to a matrix of row vectors."""
        query = np.asarray(query)
        vectors = np.asarray(vectors)
        if query.ndim != 1:
            raise ValueError("query must be a one-dimensional feature vector")
        if vectors.ndim != 2:
            raise ValueError("vectors must be a two-dimensional feature matrix")
        if vectors.shape[1] != query.shape[0]:
            raise ValueError(
                "query and vectors must have the same number of features"
            )

        if metric == 'cosine':
            similarities = _cosine_similarity(
                query[np.newaxis, :],
                vectors,
            )
            return 1.0 - np.asarray(similarities).reshape(-1)

        differences = vectors - query
        if metric == 'burrows_delta':
            return np.mean(np.abs(differences), axis=1)
        if metric == 'manhattan':
            return np.sum(np.abs(differences), axis=1)
        if metric == 'euclidean':
            return np.linalg.norm(differences, axis=1)
        if metric == 'eder_delta':
            return np.sqrt(np.mean(differences ** 2, axis=1))
        raise ValueError(f"Unsupported distance metric: {metric!r}")
    
    def _validate_tokens(self, tokens: list[str], name: str = "tokens") -> None:
        """Validate that tokens is a non-empty list of strings."""
        if not isinstance(tokens, list):
            raise TypeError(f"{name} must be a list, got {type(tokens).__name__}")
        if not tokens:
            raise ValueError(f"{name} cannot be empty")
        # Only check first few for performance
        for i, token in enumerate(tokens[:10]):
            if not isinstance(token, str):
                raise TypeError(f"Token {i} must be a string, got {type(token).__name__}")
    
    def _validate_level(self, level: str) -> None:
        """Validate the level parameter."""
        if level not in ('document', 'author'):
            raise ValueError(f"level must be 'document' or 'author', got '{level}'")
    
    # =========================================================================
    # N-gram Extraction
    # =========================================================================
    
    def _extract_ngrams(self, tokens: list[str]) -> list[str]:
        """
        Extract n-grams from a list of tokens based on ngram_range.
        
        Args:
            tokens: List of word tokens
            
        Returns:
            List of n-gram strings (joined with space for n > 1, e.g., "the cat")
        """
        min_n, max_n = self.ngram_range
        ngrams = []
        
        for n in range(min_n, max_n + 1):
            if n == 1:
                ngrams.extend(tokens)
            else:
                for i in range(len(tokens) - n + 1):
                    ngram = ' '.join(tokens[i:i + n])
                    ngrams.append(ngram)
        
        return ngrams
    
    # =========================================================================
    # Culling (Sparsity Filter)
    # =========================================================================
    
    def _apply_culling(
        self, 
        corpus_ngram_counts: Counter, 
        doc_ngram_sets: list[set],
    ) -> Counter:
        """
        Remove n-grams that appear in fewer than cull% of documents.
        
        Args:
            corpus_ngram_counts: Total n-gram counts across corpus
            doc_ngram_sets: List of sets, each containing unique n-grams in a document
            
        Returns:
            Filtered Counter with sparse n-grams removed
        """
        if self.cull is None:
            return corpus_ngram_counts
        
        n_docs = len(doc_ngram_sets)
        min_docs = int(np.ceil(self.cull * n_docs))
        
        # Count document frequency for each n-gram
        doc_freq = Counter()
        for ngram_set in doc_ngram_sets:
            doc_freq.update(ngram_set)
        
        # Filter: keep only n-grams appearing in >= min_docs documents
        filtered = Counter()
        for ngram, count in corpus_ngram_counts.items():
            if doc_freq[ngram] >= min_docs:
                filtered[ngram] = count
        
        if len(filtered) == 0:
            warnings.warn(
                f"Culling with cull={self.cull} removed all n-grams. "
                f"Consider lowering the cull threshold.",
                UserWarning
            )
        
        return filtered
    
    # =========================================================================
    # Transformation Methods
    # =========================================================================
    
    def _compute_zscore(self, freq_vector: np.ndarray) -> np.ndarray:
        """Convert a frequency vector to z-scores using corpus statistics."""
        return (freq_vector - self.feature_means) / self.feature_stds
    
    def _compute_tfidf(self, freq_vector: np.ndarray) -> np.ndarray:
        """Apply TF-IDF weighting to a frequency vector."""
        return freq_vector * self.idf_weights
    
    def _transform_vector(self, freq_vector: np.ndarray) -> np.ndarray:
        """Transform frequency vector according to configured transform type."""
        if self.transform_type == 'zscore':
            return self._compute_zscore(freq_vector)
        elif self.transform_type == 'tfidf':
            return self._compute_tfidf(freq_vector)
        else:
            return freq_vector
    
    # =========================================================================
    # Vector Resolution
    # =========================================================================
    
    def _tokens_to_vector(self, tokens: list[str]) -> np.ndarray:
        """
        Transform raw tokens to a feature vector using fitted features and transformation.
        """
        ngrams = self._extract_ngrams(tokens)
        freq_dict = get_relative_frequencies(ngrams)
        freq_vector = np.array([freq_dict.get(f, 0.0) for f in self.features])
        return self._transform_vector(freq_vector)
    
    def _get_author_vector(self, author: str) -> np.ndarray:
        """
        Get the vector for an author.
        
        In centroid mode, returns the precomputed centroid.
        In instance mode, returns the mean of all document vectors for that author.
        """
        if self.mode == 'centroid':
            return self.author_centroids[author]
        else:
            author_indices = [i for i, lbl in enumerate(self.document_labels) if lbl == author]
            author_vecs = [self.document_vectors[i] for i in author_indices]
            return np.mean(author_vecs, axis=0)
    
    def _resolve_to_vector(self, query: str | list[str]) -> tuple[np.ndarray, str | None]:
        """
        Resolve a query (doc_id or tokens) to a feature vector.
        
        Returns:
            Tuple of (vector, doc_id if query was a doc_id else None)
        """
        if isinstance(query, str):
            # It's a doc_id
            if query not in self._doc_id_to_index:
                partial_matches = [doc_id for doc_id in self.document_ids if query in doc_id]
                if partial_matches:
                    hint = f"Did you mean one of: {partial_matches[:10]}"
                    if len(partial_matches) > 10:
                        hint += f" ... ({len(partial_matches)} matches)"
                else:
                    hint = f"Available: {self.document_ids[:10]}"
                    if len(self.document_ids) > 10:
                        hint += f" ... ({len(self.document_ids)} total)"
                raise ValueError(f"Unknown document ID '{query}'. {hint}")
            idx = self._doc_id_to_index[query]
            return self.document_vectors[idx], query
        elif isinstance(query, list):
            self._validate_tokens(query, "query")
            return self._tokens_to_vector(query), None
        else:
            raise TypeError(f"query must be a string (doc_id) or list of tokens, got {type(query).__name__}")
    
    def _get_vectors_and_labels(self, level: str) -> tuple[list[np.ndarray], list[str]]:
        """Get vectors and labels for the specified level."""
        self._validate_level(level)
        
        if level == 'document':
            return self.document_vectors, self.document_ids.copy()
        else:  # level == 'author'
            vectors = [self._get_author_vector(author) for author in self.authors]
            return vectors, self.authors.copy()
    
    # =========================================================================
    # Fit / Transform
    # =========================================================================
    
    def fit_transform(
        self, 
        corpus: dict[str, list[list[str]]] | list[list[str]],
        labels: list[str] | None = None,
    ) -> None:
        """
        Fit the model on a corpus and transform documents to feature vectors.
        
        Args:
            corpus: Either:
                - Dict mapping author names to their documents (supervised):
                  {'AuthorA': [[tok1, tok2, ...], [tok1, ...]], 'AuthorB': [...]}
                - List of tokenized documents (unsupervised):
                  [[tok1, tok2, ...], [tok1, ...], ...]
            labels: Optional list of labels for list input. Documents sharing
                    the same label are grouped together.
        
        Pipeline:
        1. Extract n-grams from all documents
        2. Apply culling (remove sparse n-grams)
        3. Select top n_features by frequency
        4. Compute feature vectors for each document
        5. Apply transformation (z-score or TF-IDF)
        6. Compute author centroids (if mode='centroid')

        Example:
            Continuing the class example above: ``fit_transform`` returns ``None`` and
            stores the fitted state on the model. Document ids are built from the author
            name plus a running number:

            >>> stylo.fit_transform(corpus)
            >>> stylo.authors
            ['chronicler', 'storyteller']
            >>> stylo.document_ids[:3]
            ['chronicler_1', 'chronicler_2', 'chronicler_3']
            >>> len(stylo.features), stylo.features[:6]
            (30, ['的', '茶', '泉', '山', '其', '不'])

            A plain list of documents also works; ``labels`` groups them by author:

            >>> docs = corpus["chronicler"] + corpus["storyteller"]
            >>> other = Stylometry(n_features=30, ngram_range=(1, 2))
            >>> other.fit_transform(docs, labels=["A"] * 4 + ["B"] * 4)
            >>> other.document_ids[:2], other.document_ids[-1]
            (['A_1', 'A_2'], 'B_4')
        """
        # Convert list input to dict format
        if isinstance(corpus, list):
            corpus = self._list_to_dict(corpus, labels)
        elif not isinstance(corpus, dict):
            raise TypeError(f"corpus must be a dict or list, got {type(corpus).__name__}")
        
        # Validate corpus
        if not corpus:
            raise ValueError("corpus cannot be empty")
        
        for author, documents in corpus.items():
            if not isinstance(author, str):
                raise TypeError(f"Author keys must be strings")
            if not isinstance(documents, list) or len(documents) == 0:
                raise ValueError(f"Author '{author}' must have at least one document")
            for i, doc in enumerate(documents):
                if not isinstance(doc, list) or len(doc) == 0:
                    raise ValueError(f"Document {i} for '{author}' must be non-empty list of tokens")
        
        # Validate we have enough documents
        total_docs = sum(len(docs) for docs in corpus.values())
        if total_docs < 2:
            raise ValueError("corpus must contain at least 2 documents")
        
        self.authors = list(corpus.keys())
        
        # Check for imbalanced corpus sizes
        if len(self.authors) >= 2:
            author_token_counts = {}
            for author, documents in corpus.items():
                total_tokens = sum(len(doc) for doc in documents)
                author_token_counts[author] = total_tokens
            
            min_tokens = min(author_token_counts.values())
            max_tokens = max(author_token_counts.values())
            
            if min_tokens > 0 and max_tokens >= 3 * min_tokens:
                min_author = min(author_token_counts, key=author_token_counts.get)
                max_author = max(author_token_counts, key=author_token_counts.get)
                ratio = max_tokens / min_tokens
                warnings.warn(
                    f"Imbalanced corpus: '{max_author}' has {max_tokens:,} tokens while "
                    f"'{min_author}' has only {min_tokens:,} tokens ({ratio:.1f}x difference). "
                    f"This may skew feature selection toward the larger corpus.",
                    UserWarning
                )
        
        # Step 1: Extract n-grams and build corpus-wide counts
        corpus_ngram_counts = Counter()
        doc_ngram_sets: list[set] = []
        
        # Temporary storage for per-document data
        temp_doc_data: list[dict] = []
        
        for author, documents in corpus.items():
            for i, tokens in enumerate(documents):
                ngrams = self._extract_ngrams(tokens)
                doc_ngram_set = set(ngrams)
                doc_ngram_sets.append(doc_ngram_set)
                corpus_ngram_counts.update(ngrams)
                
                # Generate doc_id
                if len(documents) == 1:
                    doc_id = author
                else:
                    doc_id = f"{author}_{i + 1}"
                
                temp_doc_data.append({
                    'doc_id': doc_id,
                    'author': author,
                    'tokens': tokens,
                    'ngrams': ngrams,
                    'yule_k': compute_yule_k(tokens),
                })
        
        # Step 2: Apply culling
        filtered_counts = self._apply_culling(corpus_ngram_counts, doc_ngram_sets)
        
        if len(filtered_counts) == 0:
            raise ValueError("No features remaining after culling. Lower the cull threshold.")
        
        # Step 3: Select top n_features
        self.features = extract_mfw(filtered_counts, min(self.n_features, len(filtered_counts)))
        
        if len(self.features) < self.n_features:
            warnings.warn(
                f"Only {len(self.features)} features available (requested {self.n_features}). "
                f"Consider lowering n_features or cull threshold.",
                UserWarning
            )
        
        # Step 4: Compute frequency vectors for each document
        all_freq_vectors = []
        doc_freq_counts = np.zeros(len(self.features))  # For IDF calculation
        
        for doc_data in temp_doc_data:
            freq_dict = get_relative_frequencies(doc_data['ngrams'])
            freq_vector = np.array([freq_dict.get(f, 0.0) for f in self.features])
            doc_data['freq_vector'] = freq_vector
            all_freq_vectors.append(freq_vector)
            
            # Track document frequency for IDF
            doc_freq_counts += (freq_vector > 0).astype(float)
        
        freq_matrix = np.array(all_freq_vectors)
        n_docs = len(temp_doc_data)
        
        # Step 4b: Filter by variance threshold
        if self.min_variance is not None:
            variances = np.var(freq_matrix, axis=0)
            keep_mask = variances >= self.min_variance
            n_removed = (~keep_mask).sum()
            
            if not keep_mask.any():
                raise ValueError(
                    f"No features remaining with variance >= {self.min_variance}. "
                    "Lower the min_variance threshold."
                )
            
            if n_removed > 0:
                # Filter features, matrix, and doc_freq_counts
                self.features = [f for f, keep in zip(self.features, keep_mask) if keep]
                freq_matrix = freq_matrix[:, keep_mask]
                doc_freq_counts = doc_freq_counts[keep_mask]
                
                # Update stored freq vectors in temp_doc_data
                for doc_data in temp_doc_data:
                    doc_data['freq_vector'] = doc_data['freq_vector'][keep_mask]
                
                logger.info(
                    f"Variance filter (threshold={self.min_variance:.2e}): "
                    f"removed {n_removed} low-variance features, {len(self.features)} remaining"
                )
        
        # Step 5: Compute transformation statistics
        if self.transform_type == 'zscore':
            self.feature_means = np.mean(freq_matrix, axis=0)
            self.feature_stds = np.std(freq_matrix, axis=0)
            self.feature_stds[self.feature_stds < 1e-10] = 1.0  # Avoid division by zero
        elif self.transform_type == 'tfidf':
            # IDF = log(N / df) where df is document frequency
            doc_freq_counts[doc_freq_counts == 0] = 1  # Avoid division by zero
            self.idf_weights = np.log(n_docs / doc_freq_counts)
        
        # Step 6: Build final document storage and transformed vectors
        self._doc_features = {}
        self.document_vectors = []
        self.document_labels = []
        self.document_ids = []
        self._doc_id_to_index = {}
        
        for idx, doc_data in enumerate(temp_doc_data):
            doc_id = doc_data['doc_id']
            author = doc_data['author']
            
            # Store document features (extensible dict)
            self._doc_features[doc_id] = {
                'tokens': doc_data['tokens'],
                'ngrams': doc_data['ngrams'],
                'freq_vector': doc_data['freq_vector'],
                'yule_k': doc_data['yule_k'],
                # Future: add more features here
            }
            
            # Transform and store vector
            transformed = self._transform_vector(doc_data['freq_vector'])
            self.document_vectors.append(transformed)
            self.document_labels.append(author)
            self.document_ids.append(doc_id)
            self._doc_id_to_index[doc_id] = idx
        
        # Step 7: Compute author centroids (for centroid mode)
        if self.mode == 'centroid':
            for author in self.authors:
                author_indices = [i for i, lbl in enumerate(self.document_labels) if lbl == author]
                # Average the raw frequency vectors, then transform
                author_freq_vecs = [temp_doc_data[i]['freq_vector'] for i in author_indices]
                avg_freq = np.mean(author_freq_vecs, axis=0)
                self.author_centroids[author] = self._transform_vector(avg_freq)
        
        # Reset SVM model (needs retraining)
        self._svm_model = None
        
        self._is_fitted = True
    
    def transform(self, tokens: list[str], warn_oov: bool = True) -> np.ndarray:
        """
        Transform a tokenized text to a feature vector using fitted features.
        
        Args:
            tokens: List of tokens (a tokenized document)
            warn_oov: If True (default), warn when the text has low overlap with
                      the trained features (less than 50% of n-grams recognized).
        
        Returns:
            Feature vector (numpy array)

        Example:
            Continuing the class example above, turn the unsigned passage into a vector
            over the 30 fitted features (z-scored against the training corpus):

            >>> vec = stylo.transform(unsigned)
            >>> vec.shape
            (30,)
            >>> vec[:5].round(2)
            array([ 0.06, -0.93, -0.57, -0.73, -0.73])
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        self._validate_tokens(tokens)
        
        # Check OOV ratio and warn if needed
        if warn_oov:
            ngrams = self._extract_ngrams(tokens)
            if ngrams:
                feature_set = set(self.features)
                known_count = sum(1 for ng in ngrams if ng in feature_set)
                overlap_ratio = known_count / len(ngrams)
                
                if overlap_ratio < 0.5:
                    warnings.warn(
                        f"Low feature overlap: only {known_count}/{len(ngrams)} "
                        f"({overlap_ratio:.1%}) of the text's n-grams match trained features. "
                        f"Results may be unreliable. This can happen when the text is from "
                        f"a very different domain or style than the training corpus.",
                        UserWarning
                    )
        
        return self._tokens_to_vector(tokens)
    
    def _list_to_dict(
        self, 
        documents: list[list[str]], 
        labels: list[str] | None = None,
    ) -> dict[str, list[list[str]]]:
        """Convert a list of documents to dict format, grouped by label."""
        if not documents:
            raise ValueError("documents cannot be empty")
        
        if labels is None:
            return {'unk': documents}
        
        if len(labels) != len(documents):
            raise ValueError(f"labels length ({len(labels)}) must match documents length ({len(documents)})")
        
        result: dict[str, list[list[str]]] = {}
        for label, doc in zip(labels, documents):
            if not isinstance(label, str):
                raise TypeError(f"labels must be strings, got {type(label).__name__}")
            if label not in result:
                result[label] = []
            result[label].append(doc)
        
        return result
    
    # =========================================================================
    # Prediction Methods
    # =========================================================================
    
    def predict(
        self, 
        text: list[str],
        k: int = 1,
        distance: str | None = None,
        classifier: str | None = None,
    ) -> list[tuple[str, float]]:
        """
        Predict the most likely author for a tokenized text.
        
        Args:
            text: List of tokens (the disputed text)
            k: Number of top results to return.
            distance: Distance metric override (for delta classifier).
            classifier: Classifier override ('delta' or 'svm').
        
        Returns:
            List of (author, score) tuples.
            - For 'delta': score is distance (lower = more similar)
            - For 'svm': score is probability (higher = more likely)

        Example:
            Continuing the class example above. With the default delta classifier the
            scores are distances (lower = closer):

            >>> [(author, round(d, 2)) for author, d in stylo.predict(unsigned, k=2)]
            [('storyteller', 0.65), ('chronicler', 1.35)]
            >>> [(author, round(d, 2))
            ...  for author, d in stylo.predict(unsigned, k=2, distance="burrows_delta")]
            [('storyteller', 0.56), ('chronicler', 0.89)]

            With ``classifier="svm"`` the scores are probabilities (higher = likelier):

            >>> [(author, round(p, 2)) for author, p in stylo.predict(unsigned, k=2, classifier="svm")]
            [('storyteller', 0.72), ('chronicler', 0.28)]
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        self._validate_tokens(text, "text")
        
        if not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")
        
        clf = classifier if classifier is not None else self.classifier
        
        if clf == 'delta':
            return self._predict_delta(text, k, distance)
        elif clf == 'svm':
            return self._predict_svm(text, k)
        else:
            raise ValueError(f"Unknown classifier: {clf}")
    
    def _predict_delta(
        self, 
        text: list[str], 
        k: int,
        distance: str | None = None,
    ) -> list[tuple[str, float]]:
        """Delta (distance-based) prediction."""
        text_vector = self._tokens_to_vector(text)
        distance_fn, _ = self._get_distance_fn(distance)
        
        if self.mode == 'centroid':
            results = []
            for author in self.authors:
                dist = distance_fn(text_vector, self.author_centroids[author])
                results.append((author, float(dist)))
            results.sort(key=lambda x: x[1])
            return results[:k]
        else:  # mode == 'instance'
            distances = []
            for i, doc_vector in enumerate(self.document_vectors):
                dist = distance_fn(text_vector, doc_vector)
                distances.append((self.document_labels[i], self.document_ids[i], float(dist)))
            distances.sort(key=lambda x: x[2])
            results = [(author, dist) for author, _, dist in distances[:k]]
            return results
    
    def _predict_svm(self, text: list[str], k: int) -> list[tuple[str, float]]:
        """SVM prediction with probability output."""
        if self._svm_model is None:
            self._fit_svm()
        
        text_vector = self._tokens_to_vector(text).reshape(1, -1)
        
        # Get probability predictions
        probas = self._svm_model.predict_proba(text_vector)[0]
        classes = self._svm_model.classes_
        
        # Sort by probability (descending)
        results = [(str(cls), float(prob)) for cls, prob in zip(classes, probas)]
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:k]
    
    def _fit_svm(self) -> None:
        """Fit a linear SVM with sigmoid (Platt) probability calibration.

        Probabilities are calibrated with stratified cross-validation, using
        up to 5 folds but never more than the number of documents of the
        smallest author. The final SVM is refit on all documents.
        """
        from sklearn.svm import SVC
        from sklearn.calibration import CalibratedClassifierCV

        X = np.array(self.document_vectors)
        y = np.array(self.document_labels)
        unique_classes, class_counts = np.unique(y, return_counts=True)
        if len(unique_classes) < 2:
            raise ValueError(
                "SVM classifier requires at least 2 classes/authors. "
                f"Found {len(unique_classes)}: {unique_classes.tolist()}"
            )
        if class_counts.min() < 2:
            single = unique_classes[class_counts < 2].tolist()
            raise ValueError(
                "SVM classifier requires at least 2 documents per author to "
                f"calibrate probabilities. Authors with only one document: {single}"
            )

        n_folds = int(min(5, class_counts.min()))
        self._svm_model = CalibratedClassifierCV(
            SVC(kernel='linear'), method='sigmoid', cv=n_folds, ensemble=False
        )
        self._svm_model.fit(X, y)
    
    def predict_author(
        self, 
        text: list[str], 
        k: int = 1, 
        distance: str | None = None,
        classifier: str | None = None,
    ) -> str:
        """
        Convenience method to get just the predicted author name.
        
        Args:
            text: List of tokens (the disputed text)
            k: For 'instance' mode only: number of nearest neighbors for majority voting.
                In 'centroid' mode, this parameter is ignored.
            distance: Distance metric override (for delta classifier).
            classifier: Classifier override ('delta' or 'svm').
        
        Returns:
            Predicted author name (str).

        Example:
            Continuing the class example above:

            >>> stylo.predict_author(unsigned)
            'storyteller'
            >>> stylo.predict_author(unsigned, classifier="svm")
            'storyteller'

            In ``mode="instance"``, ``k`` sets how many nearest documents vote:

            >>> nearest = Stylometry(n_features=30, ngram_range=(1, 2), mode="instance")
            >>> nearest.fit_transform(corpus)
            >>> [author for author, _ in nearest.predict(unsigned, k=3)]
            ['storyteller', 'storyteller', 'chronicler']
            >>> nearest.predict_author(unsigned, k=3)
            'storyteller'
        """
        clf = classifier if classifier is not None else self.classifier
        
        # In centroid mode, k doesn't affect the result, so we always use k=1
        effective_k = k if (clf == 'delta' and self.mode == 'instance') else 1
        results = self.predict(text, k=effective_k, distance=distance, classifier=classifier)
        
        if clf == 'delta' and self.mode == 'instance' and k > 1:
            # Majority vote for instance mode
            author_counts = Counter(author for author, _ in results)
            return author_counts.most_common(1)[0][0]
        else:
            return results[0][0]
    
    def predict_confidence(
        self, 
        text: list[str], 
        k: int = 1,
        classifier: str | None = None,
    ) -> list[tuple[str, float]]:
        """
        Predict with unified confidence scores (higher = more likely).
        
        Abstracts away the difference between delta (distance) and SVM (probability).
        
        Returns:
            List of (author, confidence) tuples where confidence is 0-1, higher = more likely.

        Example:
            Continuing the class example above. For the delta classifier the distances to
            each author are turned into scores that sum to 1 (a softmax over negative
            distances, so even clear cases rarely approach 1.0):

            >>> [(author, round(c, 2)) for author, c in stylo.predict_confidence(unsigned, k=2)]
            [('storyteller', 0.67), ('chronicler', 0.33)]

            With ``classifier="svm"`` the scores are calibrated SVM probabilities:

            >>> [(author, round(c, 2))
            ...  for author, c in stylo.predict_confidence(unsigned, k=2, classifier="svm")]
            [('storyteller', 0.72), ('chronicler', 0.28)]

            A classical-sounding line leans the other way:

            >>> line = list("崖下旧有画师居之不知其姓名或曰前朝之遗民也")
            >>> [(author, round(c, 2)) for author, c in stylo.predict_confidence(line, k=2)]
            [('chronicler', 0.69), ('storyteller', 0.31)]
            >>> [(author, round(c, 2))
            ...  for author, c in stylo.predict_confidence(line, k=2, classifier="svm")]
            [('chronicler', 0.94), ('storyteller', 0.06)]

            A passage that switches register halfway through sits right on the fence:

            >>> mixed = list("画师每日清晨登青崖观云其后归寺作画他说山里的雾比茶还要香")
            >>> [(author, round(c, 2)) for author, c in stylo.predict_confidence(mixed, k=2)]
            [('chronicler', 0.5), ('storyteller', 0.5)]
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        clf = classifier if classifier is not None else self.classifier
        
        if clf == 'svm':
            # SVM already returns probabilities
            return self.predict(text, k=k, classifier='svm')
        else:
            # Delta: convert distances to confidences
            results = self.predict(text, k=len(self.authors), distance=None, classifier='delta')
            
            # Convert distances to similarities using softmax-like normalization
            distances = np.array([dist for _, dist in results])
            # Avoid overflow by subtracting max
            exp_neg_dist = np.exp(-distances + distances.min())
            confidences = exp_neg_dist / exp_neg_dist.sum()
            
            conf_results = [(author, float(conf)) for (author, _), conf in zip(results, confidences)]
            return conf_results[:k]
    
    # =========================================================================
    # Bootstrap Analysis
    # =========================================================================
    
    def bootstrap_predict(
        self,
        text: list[str],
        n_iter: int = 100,
        sample_ratio: float = 0.8,
        distance: str | None = None,
        seed: int | None = None,
    ) -> dict:
        """
        Bootstrap analysis for prediction robustness.
        
        Resamples features n_iter times and computes prediction statistics
        to assess how robust the attribution is. In ``centroid`` mode, each
        sampled query is compared with author centroids. In ``instance`` mode,
        it is compared with individual documents and the nearest document's
        author receives the prediction.
        
        Args:
            text: List of tokens (the disputed text)
            n_iter: Number of bootstrap iterations
            sample_ratio: Fraction of features to use per iteration (0.0-1.0)
            distance: Distance metric override
            seed: Random seed for reproducibility. If None, results will vary
                between calls.
        
        Returns:
            Dict with:
                - 'prediction': Most frequent prediction across iterations
                - 'confidence': Proportion of iterations agreeing with top prediction
                - 'distribution': Dict of author -> proportion of iterations
                - 'distances': Dict of author -> (mean_distance, std_distance)
                - 'n_iterations': Number of iterations performed
        
        Example:
            # Prepare corpus with known authors
            corpus = {'author1': [list_of_tokens1, ...], 'author2': [list_of_tokens2, ...]}
            
            # Fit model
            stylo = Stylometry(n_features=500)
            stylo.fit_transform(corpus)
            
            # Bootstrap analysis on disputed text
            disputed_text = ['token1', 'token2', ...]  # flat list of tokens
            result = stylo.bootstrap_predict(
                disputed_text,
                n_iter=100,       # 100 bootstrap iterations
                sample_ratio=0.8  # use 80% of features each iteration
            )
            
            print(f"Predicted author: {result['prediction']}")
            print(f"Confidence: {result['confidence']:.1%}")
            print(f"Vote distribution: {result['distribution']}")
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        self._validate_tokens(text, "text")
        
        if not isinstance(n_iter, int) or n_iter < 1:
            raise ValueError(f"n_iter must be a positive integer, got {n_iter}")
        if not (0.0 < sample_ratio <= 1.0):
            raise ValueError(f"sample_ratio must be between 0 and 1, got {sample_ratio}")
        
        _, metric = self._get_distance_fn(distance)
        n_features = len(self.features)
        sample_size = max(1, int(n_features * sample_ratio))
        
        # Extract n-grams from text once
        text_ngrams = self._extract_ngrams(text)
        text_freq_dict = get_relative_frequencies(text_ngrams)

        # Transform the full query once. All supported transformations are
        # feature-wise, so selecting bootstrap columns afterward is equivalent
        # to rebuilding and transforming a sampled vector each iteration.
        text_freq_vector = np.array(
            [text_freq_dict.get(feature, 0.0) for feature in self.features]
        )
        if self.transform_type == 'zscore':
            transformed_text_vector = (
                text_freq_vector - self.feature_means
            ) / self.feature_stds
        elif self.transform_type == 'tfidf':
            transformed_text_vector = text_freq_vector * self.idf_weights
        else:
            transformed_text_vector = text_freq_vector
        
        # Track predictions and distances per iteration
        predictions = []
        author_distances: dict[str, list[float]] = {author: [] for author in self.authors}

        centroid_matrix = None
        document_matrix = None
        author_document_indices = None
        if self.mode == 'centroid':
            centroid_matrix = np.vstack(
                [self.author_centroids[author] for author in self.authors]
            )
        else:
            document_matrix = np.asarray(self.document_vectors)
            document_labels = np.asarray(self.document_labels, dtype=object)
            author_document_indices = {
                author: np.flatnonzero(document_labels == author)
                for author in self.authors
            }
        
        rng = np.random.default_rng(seed)
        
        for _ in range(n_iter):
            # Sample features
            feature_indices = rng.choice(n_features, size=sample_size, replace=False)
            text_vec = transformed_text_vector[feature_indices]
            
            if self.mode == 'centroid':
                sampled_centroids = centroid_matrix[:, feature_indices]
                distances = self._distances_to_vectors(
                    text_vec,
                    sampled_centroids,
                    metric,
                )
                best_author = self.authors[int(np.argmin(distances))]
                for author, dist in zip(self.authors, distances):
                    author_distances[author].append(float(dist))
            else:
                sampled_documents = document_matrix[:, feature_indices]
                distances = self._distances_to_vectors(
                    text_vec,
                    sampled_documents,
                    metric,
                )
                best_author = self.document_labels[int(np.argmin(distances))]
                for author, document_indices in author_document_indices.items():
                    author_distances[author].append(
                        float(np.min(distances[document_indices]))
                    )

            predictions.append(best_author)
        
        # Compute statistics
        prediction_counts = Counter(predictions)
        top_prediction = prediction_counts.most_common(1)[0][0]
        confidence = prediction_counts[top_prediction] / n_iter
        
        distribution = {author: count / n_iter for author, count in prediction_counts.items()}
        # Ensure all authors are in distribution
        for author in self.authors:
            if author not in distribution:
                distribution[author] = 0.0
        
        distances_stats = {
            author: (float(np.mean(dists)), float(np.std(dists)))
            for author, dists in author_distances.items()
        }
        
        return {
            'prediction': top_prediction,
            'confidence': confidence,
            'distribution': distribution,
            'distances': distances_stats,
            'n_iterations': n_iter,
        }
    
    # =========================================================================
    # Rolling Delta Analysis
    # =========================================================================
    
    def rolling_delta(
        self,
        text: list[str],
        reference: str | None = None,
        window: int = 5000,
        step: int = 1000,
        distance: str | None = None,
        show: bool = True,
        figsize: tuple[int, int] = (12, 6),
        title: str | None = None,
        filename: str | None = None,
    ) -> pd.DataFrame:
        """
        Rolling window analysis across a long text.
        
        Computes distance to a reference at each window position,
        useful for detecting authorship changes or style variation within a text.
        
        Args:
            text: List of tokens (the long text to analyze)
            reference: Author name to compare against. If None, compares each
                      window to the average representation of the entire text
                      (self-comparison mode for detecting internal variation).
            window: Window size in tokens
            step: Step size for sliding window
            distance: Distance metric override
            show: If True, display plot
            figsize: Figure size for plot
            title: Plot title
            filename: If provided, save figure to this path
        
        Returns:
            DataFrame with columns:
                - 'position': Starting token position of window
                - 'distance': Distance to reference
                - 'end_position': Ending token position of window
        
        Example:
            # Prepare corpus with known authors
            corpus = {'author1': [list_of_tokens1, ...], 'author2': [list_of_tokens2, ...]}
            
            # Fit model on known authors
            stylo = Stylometry(n_features=500)
            stylo.fit_transform(corpus)
            
            # Analyze a long disputed text for authorship changes
            disputed_text = ['token1', 'token2', ...]  # flat list of tokens
            results = stylo.rolling_delta(
                disputed_text,
                reference='author1',  # compare windows to author1's style
                window=5000,          # 5000-token windows
                step=1000             # slide by 1000 tokens
            )
            
            # Results show distance at each position
            print(results[['position', 'distance']])
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        self._validate_tokens(text, "text")
        
        if reference is not None and reference not in self.authors:
            raise ValueError(f"Unknown reference author '{reference}'. Known authors: {self.authors}")
        
        if not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be a positive integer, got {window}")
        if not isinstance(step, int) or step < 1:
            raise ValueError(f"step must be a positive integer, got {step}")
        
        if len(text) < window:
            raise ValueError(f"text length ({len(text)}) is shorter than window size ({window})")
        
        distance_fn, _ = self._get_distance_fn(distance)
        
        # Determine reference vector
        if reference is None:
            # Self-comparison mode: use average of entire text
            ref_vector = self._tokens_to_vector(text)
            ref_label = "text average"
        else:
            # Compare to fitted author
            if self.mode == 'centroid':
                ref_vector = self.author_centroids[reference]
            else:
                ref_vector = self._get_author_vector(reference)
            ref_label = reference
        
        # Compute rolling delta
        results = []
        positions = range(0, len(text) - window + 1, step)
        
        for pos in positions:
            window_tokens = text[pos:pos + window]
            window_vector = self._tokens_to_vector(window_tokens)
            dist = distance_fn(window_vector, ref_vector)
            
            results.append({
                'position': pos,
                'distance': float(dist),
                'end_position': pos + window,
            })
        
        df = pd.DataFrame(results)
        
        # Plot if requested
        if show or filename:
            fig, ax = plt.subplots(figsize=figsize)
            
            ax.plot(df['position'], df['distance'], 'b-', linewidth=1.5, alpha=0.8)
            ax.fill_between(df['position'], df['distance'], alpha=0.3)
            
            ax.set_xlabel('Token Position', fontsize=12)
            ax.set_ylabel(f'Distance to {ref_label}', fontsize=12)
            
            if title:
                ax.set_title(title, fontsize=14)
            else:
                mode_str = "self-comparison" if reference is None else f"vs {reference}"
                ax.set_title(f'Rolling Delta ({mode_str}, window={window}, step={step})', fontsize=14)
            
            ax.grid(True, alpha=0.3, linestyle='--')
            
            # Add horizontal line for mean
            mean_dist = df['distance'].mean()
            ax.axhline(y=mean_dist, color='r', linestyle='--', alpha=0.7, 
                      label=f'Mean: {mean_dist:.4f}')
            ax.legend()
            
            plt.tight_layout()
            
            if filename:
                plt.savefig(filename, bbox_inches='tight', dpi=300)
            
            if show:
                plt.show()
            else:
                plt.close()
        
        return df
    
    # =========================================================================
    # Similarity / Distance Methods
    # =========================================================================
    
    def most_similar(
        self, 
        query: str | list[str], 
        k: int | None = None,
        return_distance: bool = False,
        distance: str | None = None,
    ) -> list[tuple[str, float]]:
        """
        Find the most similar documents to a query.
        
        Args:
            query: Document ID (str) or list of tokens.
            k: Number of results to return. If None, returns all.
            return_distance: If False, returns similarity. If True, returns distance.
            distance: Distance metric override.
        
        Returns:
            List of (doc_id, value) tuples sorted by similarity (most similar first).

        Example:
            Continuing the class example above. Query with a list of tokens, or with a
            fitted document id (the document itself is then left out of the results):

            >>> [(doc, round(s, 2)) for doc, s in stylo.most_similar(unsigned, k=3)]
            [('storyteller_3', 0.66), ('storyteller_1', 0.26), ('chronicler_4', 0.02)]
            >>> [(doc, round(d, 2))
            ...  for doc, d in stylo.most_similar("storyteller_3", k=2, return_distance=True)]
            [('storyteller_1', 0.77), ('chronicler_4', 0.89)]
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        query_vector, query_doc_id = self._resolve_to_vector(query)
        distance_fn, metric = self._get_distance_fn(distance)
        
        results = []
        for i, doc_vector in enumerate(self.document_vectors):
            doc_id = self.document_ids[i]
            if query_doc_id is not None and doc_id == query_doc_id:
                continue
            dist = distance_fn(query_vector, doc_vector)
            
            if return_distance:
                results.append((doc_id, float(dist)))
            else:
                similarity = self._distance_to_similarity(dist, metric)
                results.append((doc_id, float(similarity)))
        
        results.sort(key=lambda x: x[1], reverse=(not return_distance))
        
        if k is not None:
            results = results[:k]
        
        return results
    
    def _distance_to_similarity(self, dist: float, metric: str | None = None) -> float:
        """Convert distance to similarity based on the metric."""
        metric = metric if metric is not None else self.distance_metric
        if metric == 'cosine':
            return 1.0 - dist
        else:
            return 1.0 / (1.0 + dist)
    
    def distance(
        self, 
        a: str | list[str], 
        b: str | list[str],
        distance: str | None = None,
    ) -> float:
        """
        Compute the distance between two documents. Lower = more similar.

        Example:
            Continuing the class example above. Each argument may be a fitted document id
            or a list of tokens:

            >>> round(stylo.distance("chronicler_1", "chronicler_2"), 2)
            0.98
            >>> round(stylo.distance("chronicler_1", "storyteller_1"), 2)
            1.51
            >>> round(stylo.distance(unsigned, "storyteller_3"), 2)
            0.34
            >>> round(stylo.distance(unsigned, "storyteller_3", distance="burrows_delta"), 2)
            0.3
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        vector_a, _ = self._resolve_to_vector(a)
        vector_b, _ = self._resolve_to_vector(b)
        
        distance_fn, _ = self._get_distance_fn(distance)
        return float(distance_fn(vector_a, vector_b))
    
    def similarity(
        self, 
        a: str | list[str], 
        b: str | list[str],
        distance: str | None = None,
    ) -> float:
        """
        Compute the similarity between two documents. Higher = more similar.

        Example:
            Continuing the class example above. For cosine, similarity is
            ``1 - distance``; for the other metrics it is ``1 / (1 + distance)``:

            >>> round(stylo.similarity(unsigned, "storyteller_3"), 2)
            0.66
            >>> round(stylo.similarity("chronicler_1", "chronicler_2", distance="manhattan"), 3)
            0.026
        """
        _, metric = self._get_distance_fn(distance)
        return self._distance_to_similarity(self.distance(a, b, distance=distance), metric)
    
    # =========================================================================
    # Distance Matrix / Clustering
    # =========================================================================
    
    def _compute_distance_matrix(
        self, 
        vectors: list[np.ndarray], 
        distance: str | None = None,
    ) -> np.ndarray:
        """Compute pairwise distance matrix for a list of vectors."""
        from scipy.spatial.distance import cdist
        
        _, metric = self._get_distance_fn(distance)
        vectors_array = np.array(vectors)
        
        # Map our metric names to scipy's cdist metrics
        metric_map = {
            'burrows_delta': 'cityblock',
            'cosine': 'cosine',
            'manhattan': 'cityblock',
            'euclidean': 'euclidean',
            'eder_delta': 'euclidean',  # Eder's delta uses euclidean, then normalizes
        }
        
        scipy_metric = metric_map[metric]
        dist_matrix = cdist(vectors_array, vectors_array, metric=scipy_metric)
        
        # Apply metric-specific post-processing
        n_features = vectors_array.shape[1]
        if metric == 'burrows_delta':
            # Burrows' Delta: mean absolute difference
            dist_matrix = dist_matrix / n_features
        elif metric == 'eder_delta':
            # Eder's Delta: sqrt(sum((a-b)^2) / n) = euclidean / sqrt(n)
            dist_matrix = dist_matrix / np.sqrt(n_features)
        
        np.fill_diagonal(dist_matrix, 0.0)
        return dist_matrix
    
    def distance_matrix(
        self, 
        level: str = 'document', 
        distance: str | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Compute pairwise distance matrix from fitted data.
        
        Args:
            level: 'document' for individual documents, 'author' for author profiles
            distance: Distance metric override.
        
        Returns:
            (distance_matrix, labels)

        Example:
            Continuing the class example above:

            >>> matrix, labels = stylo.distance_matrix()
            >>> matrix.shape
            (8, 8)
            >>> labels[:2], labels[-1]
            (['chronicler_1', 'chronicler_2'], 'storyteller_4')
            >>> matrix[:3, :3].round(2)
            array([[0.  , 0.98, 0.94],
                   [0.98, 0.  , 1.13],
                   [0.94, 1.13, 0.  ]])
            >>> author_matrix, authors = stylo.distance_matrix(level="author", distance="burrows_delta")
            >>> authors
            ['chronicler', 'storyteller']
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        vectors, labels = self._get_vectors_and_labels(level)
        return self._compute_distance_matrix(vectors, distance=distance), labels
    
    def hierarchical_clustering(
        self,
        method: str = 'average',
        level: str = 'document',
        distance: str | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Perform hierarchical clustering on fitted data.
        
        Args:
            method: Linkage method - 'single', 'complete', 'average', 'weighted', or 'ward'
            level: 'document' or 'author'
            distance: Distance metric override. Ward linkage requires
                Euclidean distance.
        
        Returns:
            (linkage_matrix, labels)

        Example:
            Continuing the class example above. Each row of the scipy linkage matrix is
            ``[cluster_a, cluster_b, distance, size]``; the first merge joins
            storyteller_1 (index 4) and storyteller_3 (index 6):

            >>> Z, labels = stylo.hierarchical_clustering(method="average")
            >>> Z.shape
            (7, 4)
            >>> Z[0].round(2)
            array([4.  , 6.  , 0.77, 2.  ])
            >>> labels[4], labels[6]
            ('storyteller_1', 'storyteller_3')
        """
        from scipy.cluster.hierarchy import linkage
        from scipy.spatial.distance import squareform
        
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        if method not in self.VALID_CLUSTERING_METHODS:
            raise ValueError(f"method must be one of {self.VALID_CLUSTERING_METHODS}, got '{method}'")
        
        _, metric = self._get_distance_fn(distance)
        if method == 'ward' and metric != 'euclidean':
            raise ValueError(
                f"Ward linkage requires Euclidean distance, got '{metric}'"
            )

        vectors, doc_labels = self._get_vectors_and_labels(level)
        
        if len(vectors) < 2:
            raise ValueError("Need at least 2 items for hierarchical clustering")
        
        dist_matrix = self._compute_distance_matrix(vectors, distance=distance)
        condensed = squareform(dist_matrix)
        linkage_matrix = linkage(condensed, method=method)
        
        return linkage_matrix, doc_labels
    
    # =========================================================================
    # Analysis Methods
    # =========================================================================
    
    def vocabulary_stats(self) -> pd.DataFrame:
        """
        Get vocabulary richness statistics for all fitted documents.
        
        Returns:
            DataFrame with columns: doc_id, author, yule_k, token_count, type_count

        Example:
            Continuing the class example above:

            >>> stats = stylo.vocabulary_stats()
            >>> stats[["doc_id", "token_count", "type_count", "ttr"]].head(3).round(2)
                     doc_id  token_count  type_count   ttr
            0  chronicler_1           29          25  0.86
            1  chronicler_2           25          23  0.92
            2  chronicler_3           25          24  0.96
            >>> stats.groupby("author")["token_count"].mean().round(1).to_dict()
            {'chronicler': 26.2, 'storyteller': 34.5}
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        rows = []
        for doc_id in self.document_ids:
            doc_data = self._doc_features[doc_id]
            tokens = doc_data['tokens']
            author = self.document_labels[self._doc_id_to_index[doc_id]]
            
            rows.append({
                'doc_id': doc_id,
                'author': author,
                'yule_k': doc_data['yule_k'],
                'token_count': len(tokens),
                'type_count': len(set(tokens)),
                'ttr': len(set(tokens)) / len(tokens) if tokens else 0.0,
            })
        
        return pd.DataFrame(rows)
    
    def get_author_profile(self, author: str) -> pd.DataFrame:
        """
        Get the feature values for a specific author.
        
        Returns a DataFrame with 'feature' and 'value' columns, sorted by value descending.

        Example:
            Continuing the class example above, the storyteller's most over-used
            features (z-scores averaged over their documents):

            >>> stylo.get_author_profile("storyteller").head(4).round(2)
               feature  value
            0        的   0.97
            6        来   0.72
            7        一   0.68
            19       就   0.55
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        if author not in self.authors:
            raise ValueError(f"Unknown author '{author}'. Known authors: {self.authors}")
        
        vector = self._get_author_vector(author)
        
        return pd.DataFrame({
            'feature': self.features,
            'value': vector,
        }).sort_values('value', ascending=False)
    
    def get_feature_comparison(self) -> pd.DataFrame:
        """
        Get a comparison table of feature values across all fitted authors.
        
        Returns a DataFrame with one column per author plus a 'variance' column.

        Example:
            Continuing the class example above. Sorted by variance, the top rows show the
            features that separate the two writers most: vernacular 的/来/一 against
            classical 之/其:

            >>> comparison = stylo.get_feature_comparison()
            >>> comparison.head(5).round(2)
               feature  chronicler  storyteller  variance
            0        的       -0.97         0.97      1.89
            13       之        0.77        -0.77      1.19
            4        其        0.73        -0.73      1.06
            6        来       -0.72         0.72      1.04
            7        一       -0.68         0.68      0.93
            >>> comparison.loc[comparison["chronicler"] > 0, "feature"].head(3).tolist()
            ['之', '其', '清']
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        data = {'feature': self.features}
        
        for author in self.authors:
            data[author] = self._get_author_vector(author)
        
        df = pd.DataFrame(data)
        author_cols = [col for col in df.columns if col != 'feature']
        df['variance'] = df[author_cols].var(axis=1)
        
        return df.sort_values('variance', ascending=False)
    
    # =========================================================================
    # Visualization Methods
    # =========================================================================
    
    def plot(
        self,
        method: str = 'pca',
        level: str = 'document',
        figsize: tuple[int, int] = (10, 8),
        show_labels: bool = True,
        labels: list[str] | None = None,
        title: str | None = None,
        colors: dict[str, str] | None = None,
        marker_size: int = 100,
        fontsize: int = 12,
        filename: str | None = None,
        random_state: int = 42,
        show: bool = True,
        show_loadings: bool = False,
        n_loadings: int = 20,
        loading_by: str = 'pc',
        loading_scale: float = 1.0,
        loading_alpha: float = 0.5,
        loading_color: str = 'gray',
    ) -> tuple[plt.Figure, plt.Axes] | None:
        """
        Create a 2D scatter plot of documents or authors.
        
        Args:
            method: Dimensionality reduction - 'pca', 'tsne', or 'mds'
            level: 'document' for individual documents, 'author' for author profiles
            figsize: Figure size as (width, height)
            show_labels: Whether to show text labels on points
            labels: Custom labels for points
            title: Custom title
            colors: Dict mapping author names to colors
            marker_size: Size of scatter points
            fontsize: Base font size
            filename: If provided, save figure to this path
            random_state: Random seed for t-SNE/MDS
            show: If True, display plot. If False, return (fig, ax).
            show_loadings: If True, show feature loading arrows (PCA biplot). Only works
                with method='pca'.
            n_loadings: Number of top features to show as loading arrows.
            loading_by: How to select top features for loadings:
                - 'pc': Select top N features per principal component (PC1 and PC2 separately, default)
                - 'overall': Select top N features by combined loading magnitude
                - 'author': Select top N features per author based on centroid direction
                  alignment (shows which features characterize each author)
            loading_scale: Scaling factor for loading arrows (default 1.0).
            loading_alpha: Transparency of loading arrows (default 0.5).
            loading_color: Color of loading arrows for 'overall' mode (default 'gray').
                In 'author' mode, arrows use author colors.
        
        Returns:
            None if show=True, otherwise (fig, ax) tuple.

        Example:
            Continuing the class example above. With ``show=False`` the figure is returned
            for further editing instead of being displayed:

            >>> fig, ax = stylo.plot(method="pca", show=False)
            >>> ax.get_xlabel()
            'PC1 (31.3%)'
            >>> fig, ax = stylo.plot(method="pca", show_loadings=True, n_loadings=5, show=False)
            >>> stylo.plot(method="mds", level="author", filename="authors_mds.png")
        """
        import matplotlib
        
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        if method not in ('pca', 'tsne', 'mds'):
            raise ValueError(f"method must be 'pca', 'tsne', or 'mds', got '{method}'")
        
        if show_loadings and method != 'pca':
            logger.warning(
                f"show_loadings=True only works with method='pca', not '{method}'. "
                "Loadings will not be displayed."
            )
            show_loadings = False
        
        if loading_by not in ('overall', 'pc', 'author'):
            raise ValueError(f"loading_by must be 'overall', 'pc', or 'author', got '{loading_by}'")
        
        vectors, doc_labels = self._get_vectors_and_labels(level)
        author_for_point = self.document_labels if level == 'document' else self.authors
        unique_authors = self.authors
        
        if labels is not None:
            if len(labels) != len(doc_labels):
                raise ValueError(f"labels length ({len(labels)}) must match number of points ({len(doc_labels)})")
            doc_labels = list(labels)
        
        vectors = np.array(vectors)
        
        if len(vectors) < 2:
            raise ValueError("Need at least 2 items to create a plot")
        
        coords, axis_labels, pca_reducer = self._reduce_dimensions(vectors, method, random_state)
        
        if coords.ndim == 1 or coords.shape[1] == 1:
            coords = np.column_stack([coords.flatten(), np.zeros(len(vectors))])
        
        fig, ax = plt.subplots(figsize=figsize)
        
        is_unsupervised = len(unique_authors) == 1 and unique_authors[0] == 'unk'
        
        # Build color map for authors
        cmap = matplotlib.colormaps['tab10']
        if colors is None:
            color_map = {author: cmap(i % 10) for i, author in enumerate(unique_authors)}
        else:
            color_map = colors
        
        if is_unsupervised:
            self._plot_unsupervised(ax, coords, doc_labels, show_labels, marker_size, fontsize)
        else:
            self._plot_supervised(
                ax, coords, doc_labels, author_for_point, unique_authors,
                colors, show_labels, marker_size, fontsize, cmap
            )
        
        # Draw loading arrows for PCA biplot
        loading_scale_used = None
        if show_loadings and pca_reducer is not None:
            loading_scale_used = self._plot_loadings(
                ax=ax,
                coords=coords,
                pca=pca_reducer,
                n_loadings=n_loadings,
                loading_by=loading_by,
                loading_scale=loading_scale,
                loading_alpha=loading_alpha,
                loading_color=loading_color,
                fontsize=fontsize,
                author_for_point=author_for_point if loading_by == 'author' else None,
                color_map=color_map if loading_by == 'author' else None,
            )
        
        ax.set_xlabel(axis_labels[0], fontsize=fontsize + 2)
        ax.set_ylabel(axis_labels[1], fontsize=fontsize + 2)
        
        # Build title with loading scale info if applicable
        plot_title = title
        if show_loadings and loading_scale_used is not None and title is None:
            plot_title = f"PCA with Top Feature Loadings (×{loading_scale_used:.0f})"
        
        if plot_title:
            ax.set_title(plot_title, fontsize=fontsize + 4)
        
        ax.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if filename:
            plt.savefig(filename, bbox_inches='tight', dpi=300)
        
        if show:
            plt.show()
            return None
        else:
            return fig, ax
    
    def _reduce_dimensions(
        self,
        vectors: np.ndarray,
        method: str,
        random_state: int,
    ) -> tuple[np.ndarray, tuple[str, str], Any]:
        """Reduce high-dimensional vectors to 2D for visualization.
        
        Returns:
            Tuple of (coords, axis_labels, reducer) where reducer is the fitted
            PCA object when method='pca', or None for other methods.
        """
        reducer_out = None
        if method == 'pca':
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=min(2, len(vectors)))
            coords = reducer.fit_transform(vectors)
            var_explained = reducer.explained_variance_ratio_
            if len(var_explained) >= 2:
                axis_labels = (
                    f'PC1 ({var_explained[0]*100:.1f}%)',
                    f'PC2 ({var_explained[1]*100:.1f}%)'
                )
            else:
                axis_labels = (f'PC1 ({var_explained[0]*100:.1f}%)', 'PC2')
            reducer_out = reducer
        elif method == 'tsne':
            from sklearn.manifold import TSNE
            perplexity = min(30, len(vectors) - 1)
            reducer = TSNE(n_components=2, perplexity=max(1, perplexity), random_state=random_state)
            coords = reducer.fit_transform(vectors)
            axis_labels = ('t-SNE 1', 't-SNE 2')
        else:  # mds
            from sklearn.manifold import MDS
            reducer = MDS(n_components=2, random_state=random_state)
            coords = reducer.fit_transform(vectors)
            axis_labels = ('MDS 1', 'MDS 2')
        
        return coords, axis_labels, reducer_out
    
    def _plot_unsupervised(
        self,
        ax: plt.Axes,
        coords: np.ndarray,
        doc_labels: list[str],
        show_labels: bool,
        marker_size: int,
        fontsize: int,
    ) -> None:
        """Plot points for unsupervised mode."""
        ax.scatter(
            coords[:, 0], coords[:, 1],
            c='steelblue', s=marker_size,
            edgecolors='black', linewidths=0.5, alpha=0.7
        )
        if show_labels:
            for i, label in enumerate(doc_labels):
                ax.annotate(
                    label, (coords[i, 0], coords[i, 1]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=fontsize - 2, alpha=0.8
                )
    
    def _plot_supervised(
        self,
        ax: plt.Axes,
        coords: np.ndarray,
        doc_labels: list[str],
        author_for_point: list[str],
        unique_authors: list[str],
        colors: dict[str, str] | None,
        show_labels: bool,
        marker_size: int,
        fontsize: int,
        cmap,
    ) -> None:
        """Plot points for supervised mode."""
        if colors is None:
            color_map = {author: cmap(i % 10) for i, author in enumerate(unique_authors)}
        else:
            color_map = colors
        
        plotted_authors = set()
        for i, (label, author) in enumerate(zip(doc_labels, author_for_point)):
            color = color_map.get(author, 'gray')
            legend_label = author if author not in plotted_authors else None
            plotted_authors.add(author)
            
            ax.scatter(
                coords[i, 0], coords[i, 1],
                c=[color], s=marker_size,
                label=legend_label, edgecolors='black', linewidths=0.5
            )
            
            if show_labels:
                ax.annotate(
                    label, (coords[i, 0], coords[i, 1]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=fontsize - 2, alpha=0.8
                )
        
        ax.legend(loc='best', fontsize=fontsize - 2)
    
    def _plot_loadings(
        self,
        ax: plt.Axes,
        coords: np.ndarray,
        pca: Any,
        n_loadings: int,
        loading_by: str,
        loading_scale: float,
        loading_alpha: float,
        loading_color: str,
        fontsize: int,
        author_for_point: list[str] | None = None,
        color_map: dict[str, Any] | None = None,
    ) -> float:
        """Draw feature loading arrows for PCA biplot.
        
        Args:
            ax: Matplotlib axes to draw on
            coords: PCA-transformed coordinates, shape (n_points, 2)
            pca: Fitted PCA object (must have components_ attribute)
            n_loadings: Number of top features to display
            loading_by: 'overall', 'pc', or 'author'
            loading_scale: Multiplier to scale arrow lengths
            loading_alpha: Arrow transparency (0-1)
            loading_color: Arrow color (for overall mode)
            fontsize: Base font size for labels
            author_for_point: Author label for each point (required for 'author' mode)
            color_map: Author to color mapping (for 'author' mode)
            
        Returns:
            The computed scale factor used for the loadings.
        """
        loadings = pca.components_.T  # Shape: (n_features, 2)
        
        # Scale loadings to fit data range
        data_max = np.max(np.abs(coords))
        loading_max = np.max(np.abs(loadings))
        scale = (data_max / loading_max) * loading_scale
        
        if loading_by == 'overall' or (loading_by not in ('pc', 'author') and author_for_point is None):
            # Overall mode: top N by combined magnitude
            magnitudes = np.sqrt(loadings[:, 0]**2 + loadings[:, 1]**2)
            top_indices = np.argsort(magnitudes)[-n_loadings:]
            self._draw_loading_arrows(
                ax, loadings, top_indices, scale,
                loading_color, loading_alpha, fontsize
            )
        elif loading_by == 'pc':
            # Per-PC mode: top N features for each principal component
            # Get top features for PC1 (by absolute loading)
            pc1_top = set(np.argsort(np.abs(loadings[:, 0]))[-n_loadings:])
            # Get top features for PC2 (by absolute loading)
            pc2_top = set(np.argsort(np.abs(loadings[:, 1]))[-n_loadings:])
            # Union of both sets (avoids duplicates)
            top_indices = list(pc1_top | pc2_top)
            self._draw_loading_arrows(
                ax, loadings, top_indices, scale,
                loading_color, loading_alpha, fontsize
            )
        else:
            # Per-author mode: top N per author by centroid alignment
            unique_authors = list(dict.fromkeys(author_for_point))  # Preserve order
            drawn_features = set()  # Track which features we've drawn
            
            for author in unique_authors:
                # Get author's centroid in PCA space
                author_mask = np.array([a == author for a in author_for_point])
                author_coords = coords[author_mask]
                centroid = author_coords.mean(axis=0)
                
                # Normalize centroid direction
                centroid_norm = np.linalg.norm(centroid)
                if centroid_norm < 1e-10:
                    continue
                centroid_dir = centroid / centroid_norm
                
                # Cosine similarity: loading · centroid_dir
                similarities = loadings @ centroid_dir
                
                # Top N features aligned with this author's direction
                # Exclude features already drawn for other authors
                sorted_indices = np.argsort(similarities)[::-1]
                top_indices = []
                for idx in sorted_indices:
                    if idx not in drawn_features:
                        top_indices.append(idx)
                        drawn_features.add(idx)
                    if len(top_indices) >= n_loadings:
                        break
                
                # Use author's color
                color = color_map.get(author, loading_color) if color_map else loading_color
                self._draw_loading_arrows(
                    ax, loadings, top_indices, scale,
                    color, loading_alpha, fontsize
                )
        
        # Draw reference lines at x=0 and y=0
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        
        return scale
    
    def _draw_loading_arrows(
        self,
        ax: plt.Axes,
        loadings: np.ndarray,
        indices: list[int],
        scale: float,
        color: Any,
        alpha: float,
        fontsize: int,
    ) -> None:
        """Helper to draw arrows for selected feature indices.
        
        Args:
            ax: Matplotlib axes
            loadings: Loading matrix, shape (n_features, 2)
            indices: Feature indices to draw
            scale: Scaling factor for arrow coordinates
            color: Arrow and label color
            alpha: Arrow transparency
            fontsize: Base font size
        """
        for idx in indices:
            x, y = loadings[idx] * scale
            feature_name = self.features[idx]
            
            # Draw arrow from origin
            ax.annotate(
                '', xy=(x, y), xytext=(0, 0),
                arrowprops=dict(
                    arrowstyle='->', color=color,
                    alpha=alpha, lw=1
                )
            )
            # Label at arrow tip
            ax.annotate(
                feature_name, xy=(x, y),
                fontsize=fontsize - 2, alpha=0.7, color=color,
                ha='center', va='bottom'
            )
    
    def dendrogram(
        self,
        method: str = 'average',
        level: str = 'document',
        orientation: str = 'top',
        figsize: tuple[int, int] = (12, 8),
        labels: list[str] | None = None,
        title: str | None = None,
        fontsize: int = 10,
        color_threshold: float | None = None,
        color_mode: str = 'clusters',
        above_threshold_color: str = 'C0',
        filename: str | None = None,
        show: bool = True,
        distance: str | None = None,
    ) -> dict | None:
        """
        Visualize hierarchical clustering as a dendrogram.
        
        Args:
            method: Linkage method. Ward linkage requires Euclidean distance.
            level: 'document' or 'author'
            orientation: 'top', 'bottom', 'left', or 'right'
            figsize: Figure size
            labels: Custom labels for leaves
            title: Plot title
            fontsize: Font size for labels
            color_threshold: Distance threshold for coloring. If None, uses
                0.7 * max distance for 'clusters' mode, or no coloring for 'branches' mode.
            color_mode: Coloring strategy:
                - 'clusters': (scipy default) Links below threshold get distinct colors,
                  identifying clusters that would form if cutting at that height.
                - 'branches': Links above threshold get distinct colors, propagating
                  downward to all descendants. Highlights major branching structure.
            above_threshold_color: Color for links above threshold in 'clusters' mode,
                or the default/root color in 'branches' mode when threshold is at max.
            filename: If provided, save figure to this path
            show: If True, display plot. If False, return result dict.
            distance: Distance metric override.
        
        Returns:
            None if show=True, otherwise dict with 'fig', 'ax', and dendrogram data.

        Example:
            Continuing the class example above. With ``show=False`` you get scipy's
            dendrogram data plus the figure; ``ivl`` lists the leaves from left to right:

            >>> tree = stylo.dendrogram(show=False)
            >>> tree["ivl"][:4]
            ['storyteller_1', 'storyteller_3', 'chronicler_3', 'storyteller_4']
            >>> tree["fig"].savefig("tree.png")
            >>> stylo.dendrogram(method="ward", distance="euclidean", color_mode="branches")
        """
        from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
        
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted. Call fit_transform() first.")
        
        valid_orientations = ('top', 'bottom', 'left', 'right')
        if orientation not in valid_orientations:
            raise ValueError(f"orientation must be one of {valid_orientations}, got '{orientation}'")
        
        valid_color_modes = ('clusters', 'branches')
        if color_mode not in valid_color_modes:
            raise ValueError(f"color_mode must be one of {valid_color_modes}, got '{color_mode}'")
        
        linkage_matrix, doc_labels = self.hierarchical_clustering(
            method=method,
            level=level,
            distance=distance,
        )
        
        if labels is not None:
            if len(labels) != len(doc_labels):
                raise ValueError(f"labels length ({len(labels)}) must match number of leaves ({len(doc_labels)})")
            doc_labels = list(labels)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if color_mode == 'clusters':
            dendro_result = scipy_dendrogram(
                linkage_matrix,
                labels=doc_labels,
                orientation=orientation,
                leaf_font_size=fontsize,
                color_threshold=color_threshold,
                above_threshold_color=above_threshold_color,
                ax=ax,
            )
        else:
            link_color_func = self._compute_branch_colors(
                linkage_matrix,
                color_threshold,
                above_threshold_color,
            )
            dendro_result = scipy_dendrogram(
                linkage_matrix,
                labels=doc_labels,
                orientation=orientation,
                leaf_font_size=fontsize,
                color_threshold=0,
                link_color_func=link_color_func,
                ax=ax,
            )
        
        if title:
            ax.set_title(title, fontsize=fontsize + 4)
        
        plt.tight_layout()
        if filename:
            plt.savefig(filename, bbox_inches='tight', dpi=300)
        
        if show:
            plt.show()
            return None
        else:
            dendro_result['fig'] = fig
            dendro_result['ax'] = ax
            return dendro_result
    
    def _compute_branch_colors(
        self,
        linkage_matrix: np.ndarray,
        threshold: float | None,
        default_color: str,
    ) -> Callable[[int], str]:
        """
        Compute colors for 'branches' mode: major branches above threshold
        get distinct colors that propagate to all descendants.
        
        Args:
            linkage_matrix: Hierarchical clustering linkage matrix
            threshold: Distance threshold. Links above this spawn new branch colors.
                If None, no coloring is applied (all same color).
            default_color: Color for the root/above-threshold portion
        
        Returns:
            A function mapping cluster index to color string
        """
        n_leaves = len(linkage_matrix) + 1
        n_merges = len(linkage_matrix)
        
        if threshold is None:
            return lambda k: default_color
        
        colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
            '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
        ]
        
        link_colors: dict[int, str] = {}
        color_idx = 0
        
        def assign_colors(cluster_id: int, inherited_color: str | None) -> None:
            nonlocal color_idx
            
            if cluster_id < n_leaves:
                return
            
            row_idx = cluster_id - n_leaves
            dist = linkage_matrix[row_idx, 2]
            left = int(linkage_matrix[row_idx, 0])
            right = int(linkage_matrix[row_idx, 1])
            
            if dist >= threshold:
                link_colors[cluster_id] = default_color
                
                for child in (left, right):
                    if child < n_leaves:
                        continue
                    child_dist = linkage_matrix[child - n_leaves, 2]
                    if child_dist < threshold:
                        new_color = colors[color_idx % len(colors)]
                        color_idx += 1
                        link_colors[child] = new_color
                        assign_colors(child, new_color)
                    else:
                        assign_colors(child, None)
            else:
                if inherited_color is not None:
                    link_colors[cluster_id] = inherited_color
                else:
                    link_colors[cluster_id] = default_color
                assign_colors(left, inherited_color)
                assign_colors(right, inherited_color)
        
        root_id = n_leaves + n_merges - 1
        assign_colors(root_id, None)
        
        return lambda k: link_colors.get(k, default_color)


# =============================================================================
# Corpus Comparison Functions
# =============================================================================

_EMPTY = object()


def _iter_corpus_tokens(corpus: Iterable[str] | Iterable[Iterable[str]]) -> Iterable[str]:
    """
    Yield tokens from a flat token iterable or nested sentence/doc iterable.
    """
    iterator = iter(corpus)
    first = next(iterator, _EMPTY)
    if first is _EMPTY:
        return iter(())

    # Flat token stream (e.g., list[str], generator[str])
    if isinstance(first, str):
        return chain((first,), iterator)

    # Nested stream (e.g., list[list[str]], generator[list[str]])
    def _flattened_tokens() -> Iterable[str]:
        for sentence in chain((first,), iterator):
            if not sentence:
                continue
            for token in sentence:
                yield token

    return _flattened_tokens()


def compare_corpora(corpusA: Iterable[str] | Iterable[list[str]], 
                    corpusB: Iterable[str] | Iterable[list[str]], 
                    method: str = 'fisher', 
                    filters: dict | None = None,
                    correction: str | None = None,
                    output: str | None = "dataframe",
                    sort_by: str = 'rel_ratio',
                    ascending: bool = False) -> pd.DataFrame | list[dict]:
    """
    Compare two corpora to identify statistically significant differences in word usage.
    
    Args:
        corpusA: Iterable of tokens (flat) or iterable of token lists (nested).
            Accepts lists, generators, or any iterable.
        corpusB: Iterable of tokens (flat) or iterable of token lists (nested).
            Accepts lists, generators, or any iterable.
        method (str): Statistical test to use. All tests use two-sided alternatives.
            
            - 'fisher': Fisher's exact test (default). Exact, recommended for small
              sample sizes. Does not produce a test statistic.
            - 'chi2': Pearson's chi-squared test.
            - 'chi2_corrected': Chi-squared with Yates' continuity correction.
            - 'log_likelihood': Log-likelihood ratio (G2) test. Standard "keyness"
              measure in corpus linguistics (used by AntConc, Sketch Engine).
        filters (dict, optional): Dictionary of filters to apply to results.
            
            Eligibility filters (applied before testing; define the hypothesis family):
            
            - 'min_count': int or tuple - Minimum count threshold(s), combined
              with AND semantics. An integer ``n`` requires at least ``n``
              occurrences in both corpora. A tuple ``(a, b)`` requires at
              least ``a`` occurrences in corpus A and at least ``b`` in
              corpus B. Thus ``(5, 0)`` filters only on corpus A, while
              ``(0, 5)`` filters only on corpus B. Default is 0.
            - 'stopwords': list - Words to exclude from results.
            - 'min_word_length': int - Minimum character length for words.
            
            These filters are based on word properties (not p-values) and are
            applied before any statistical tests are computed. They safely reduce the
            hypothesis family and improve both performance and statistical power.
            
            P-value filters (two mutually exclusive workflows):
            
            - 'max_p': float - Maximum raw p-value threshold. Only valid when 
              ``correction`` is None. Use for simple unadjusted hypothesis testing.
            - 'max_adjusted_p': float - Maximum adjusted p-value. Only valid when 
              ``correction`` is set. Applied after correction is computed.
            
            Using ``max_p`` together with ``correction`` raises a ValueError, because
            pre-filtering on raw p-values violates the distributional assumptions
            required by multiple testing procedures (BH, Bonferroni).
              
        correction (str, optional): Multiple testing correction method. When set,
            an ``adjusted_p_value`` column is added to the results. The correction
            is applied after eligibility filters, so only words that pass those
            filters count toward the number of tests.
            
            - 'bonferroni': Bonferroni correction (conservative, controls family-wise 
              error rate).
            - 'fdr_bh': Benjamini-Hochberg procedure (controls false discovery rate,
              recommended for corpus comparison).
            - None: No correction (default).
        output (str | None): Output mode.
            - ``"dataframe"`` (default): return a pandas DataFrame.
            - ``"list"``: return a ``list[dict]``.
            - File path ending in ``.csv``, ``.tsv``, ``.txt``, or ``.json``:
              write the results to that file and return a pandas DataFrame.
            - ``None``: alias for ``"dataframe"``.
        sort_by (str): Field to sort results by. Default is 'rel_ratio'.
        ascending (bool): Sort direction. Default is False (descending).
    
    Returns:
        pandas.DataFrame or list[dict] with columns/keys:
        
            - **word** (str): The word.
            - **abs_freqA** / **abs_freqB** (int): Absolute frequency in each corpus.
            - **rel_freqA** / **rel_freqB** (float): Relative frequency in each corpus.
            - **rel_ratio** (float): Ratio of relative frequencies (relA / relB).
            - **statistic** (float, optional): Test statistic (chi-squared or G2).
              Present for 'chi2', 'chi2_corrected', and 'log_likelihood' methods.
              Not present for 'fisher' (which has no test statistic).
            - **p_value** (float): Two-sided p-value.
            - **adjusted_p_value** (float, optional): Present only if ``correction`` is set.
    
    Note:
        Two-sided tests are used because we want to detect whether words are 
        overrepresented in either corpus.
    
    Example:
        # Compare word usage between two authors:
        
        import os
        from qhchina import download_corpus, load_stopwords
        from qhchina.preprocessing import create_segmenter
        from qhchina.analytics import compare_corpora
        
        # Download corpora
        download_corpus("莫言", parent_dir="corpora")
        download_corpus("张爱玲", parent_dir="corpora")
        
        # Set up segmenter
        segmenter = create_segmenter(
            backend="jieba", 
            strategy="sentence",
        )
        
        # Load and segment
        moyan = []
        for f in os.listdir("corpora/莫言"):
            with open(f"corpora/莫言/{f}", encoding="utf-8") as fp:
                moyan.extend(segmenter.segment(fp.read()))
        
        zal = []
        for f in os.listdir("corpora/张爱玲"):
            with open(f"corpora/张爱玲/{f}", encoding="utf-8") as fp:
                zal.extend(segmenter.segment(fp.read()))
        
        # Compare corpora
        stopwords = load_stopwords("zh")
        results = compare_corpora(
            moyan, zal,
            filters={"min_count": 5, 
                    "max_p": 0.05, 
                    "min_word_length": 2, 
                    "stopwords": stopwords
                    }
        )
        results.to_csv("results.csv", index=False)
    """
    output_mode, output_path = _resolve_tabular_output(output)

    # Validate correction parameter
    if correction is not None and correction not in VALID_CORRECTIONS:
        raise ValueError(
            f"Unknown correction method '{correction}'. "
            f"Valid methods are: {VALID_CORRECTIONS}"
        )
    if not isinstance(sort_by, str):
        raise ValueError("sort_by must be a string")
    if not isinstance(ascending, bool):
        raise ValueError("ascending must be a boolean")
    valid_sort_keys = {
        "word", "abs_freqA", "abs_freqB", "rel_freqA",
        "rel_freqB", "rel_ratio", "statistic", "p_value", "adjusted_p_value",
    }
    if sort_by not in valid_sort_keys:
        raise ValueError(f"Invalid sort_by '{sort_by}'. Valid keys are: {valid_sort_keys}")
    if sort_by == "adjusted_p_value" and correction is None:
        raise ValueError("sort_by='adjusted_p_value' requires a correction method to be set")
    if sort_by == "statistic" and method == 'fisher':
        raise ValueError("sort_by='statistic' is not available for method='fisher' (Fisher's test has no test statistic)")
    
    # Validate filter keys
    valid_filter_keys = {'min_count', 'max_p', 'max_adjusted_p', 'stopwords', 'min_word_length'}
    validate_filters(filters, valid_filter_keys, context='compare_corpora')
    
    # Validate and print filters
    if filters:
        
        # Validate filter values
        if 'min_count' in filters:
            min_count_val = filters['min_count']
            if isinstance(min_count_val, int):
                if min_count_val < 0:
                    raise ValueError("min_count must be non-negative")
            elif isinstance(min_count_val, tuple):
                if len(min_count_val) != 2 or any(v < 0 for v in min_count_val):
                    raise ValueError("min_count tuple must have 2 non-negative values")
            else:
                raise ValueError("min_count must be an int or tuple of 2 ints")
        
        if 'max_p' in filters:
            if not isinstance(filters['max_p'], (int, float)) or filters['max_p'] < 0 or filters['max_p'] > 1:
                raise ValueError("max_p must be a number between 0 and 1")
            if correction is not None:
                raise ValueError(
                    "max_p cannot be used with a correction method. "
                    "Pre-filtering on raw p-values violates the assumptions of "
                    "multiple testing correction. Use max_adjusted_p instead."
                )
        
        if 'max_adjusted_p' in filters:
            if not isinstance(filters['max_adjusted_p'], (int, float)) or filters['max_adjusted_p'] < 0 or filters['max_adjusted_p'] > 1:
                raise ValueError("max_adjusted_p must be a number between 0 and 1")
            if correction is None:
                raise ValueError("max_adjusted_p filter requires a correction method to be set")
        
        if 'stopwords' in filters:
            if not isinstance(filters['stopwords'], (list, set)):
                raise ValueError("stopwords must be a list or set")
        
        if 'min_word_length' in filters:
            if not isinstance(filters['min_word_length'], int) or filters['min_word_length'] < 1:
                raise ValueError("min_word_length must be a positive integer")
        
        # Print filters
        filter_strs = []
        if 'min_count' in filters:
            filter_strs.append(f"min_count={filters['min_count']}")
        if 'max_p' in filters:
            filter_strs.append(f"max_p={filters['max_p']}")
        if 'max_adjusted_p' in filters:
            filter_strs.append(f"max_adjusted_p={filters['max_adjusted_p']}")
        if 'stopwords' in filters:
            filter_strs.append(f"stopwords=<{len(filters['stopwords'])} words>")
        if 'min_word_length' in filters:
            filter_strs.append(f"min_word_length={filters['min_word_length']}")
        logger.info(f"Filters: {', '.join(filter_strs)}")
    
    # Consume each corpus once; supports one-time generators.
    abs_freqA = Counter(_iter_corpus_tokens(corpusA))
    abs_freqB = Counter(_iter_corpus_tokens(corpusB))
    totalA = sum(abs_freqA.values())
    totalB = sum(abs_freqB.values())
    
    if totalA == 0:
        raise ValueError("corpusA is empty or contains only empty sentences")
    if totalB == 0:
        raise ValueError("corpusB is empty or contains only empty sentences")
    
    # Extract eligibility filters
    min_count = filters.get('min_count', 0) if filters else 0
    if isinstance(min_count, int):
        min_count = (min_count, min_count)
    stopwords_set: set | None = None
    if filters and 'stopwords' in filters:
        stopwords_set = set(filters["stopwords"])
    min_word_len: int | None = filters.get('min_word_length') if filters else None
    
    # =========================================================================
    # Pre-filter: apply all eligibility filters (min_count, stopwords,
    # min_word_length) before computing any p-values. These are based on word
    # properties, not test statistics, so they safely define the hypothesis
    # family and avoid wasted computation.
    # =========================================================================
    all_words = set(abs_freqA).union(abs_freqB)
    kept_words = []
    a_list = []
    b_list = []
    for w in all_words:
        if stopwords_set is not None and w in stopwords_set:
            continue
        if min_word_len is not None and len(w) < min_word_len:
            continue
        a = abs_freqA.get(w, 0)
        b = abs_freqB.get(w, 0)
        if a >= min_count[0] and b >= min_count[1]:
            kept_words.append(w)
            a_list.append(a)
            b_list.append(b)
    
    if not kept_words:
        cols = [
            "word", "abs_freqA", "abs_freqB",
            "rel_freqA", "rel_freqB", "rel_ratio",
        ]
        if method != 'fisher':
            cols.append("statistic")
        cols.append("p_value")
        if correction is not None:
            cols.append("adjusted_p_value")
        if output_mode == "list":
            return []
        empty_df = pd.DataFrame(columns=cols)
        if output_mode == "file":
            _write_tabular_output(empty_df, output_path)
        return empty_df
    
    a_arr = np.asarray(a_list, dtype=np.int64)
    b_arr = np.asarray(b_list, dtype=np.int64)
    c_arr = totalA - a_arr
    d_arr = totalB - b_arr
    
    stat_values = None
    
    if method == 'fisher':
        pvals = batch_fisher_exact(a_arr, b_arr, c_arr, d_arr, 'two-sided')
    elif method in ('chi2', 'chi2_corrected'):
        corr = (method == 'chi2_corrected')
        stat_values, pvals = batch_chi2(a_arr, b_arr, c_arr, d_arr, correction=corr)
    elif method == 'log_likelihood':
        stat_values, pvals = batch_log_likelihood(a_arr, b_arr, c_arr, d_arr)
    else:
        raise ValueError("method must be 'fisher', 'chi2', 'chi2_corrected', or 'log_likelihood'")
    
    # Vectorized relative frequencies and ratios
    relA = a_arr / totalA
    relB = b_arr / totalB
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(relB > 0, relA / relB, np.inf)
    
    # =========================================================================
    # Apply max_p filter (only valid when correction is None; validated above)
    # =========================================================================
    if filters and 'max_p' in filters:
        mask = pvals <= filters['max_p']
        if not mask.all():
            indices = np.nonzero(mask)[0]
            kept_words = [kept_words[i] for i in indices]
            a_arr = a_arr[indices]
            b_arr = b_arr[indices]
            relA = relA[indices]
            relB = relB[indices]
            ratio = ratio[indices]
            pvals = pvals[indices]
            if stat_values is not None:
                stat_values = stat_values[indices]
    
    # =========================================================================
    # Multiple testing correction (based on the hypothesis family defined by
    # the eligibility filters above)
    # =========================================================================
    p_adj = None
    if correction is not None and len(kept_words) > 0:
        p_adj = apply_p_value_correction(pvals.tolist(), method=correction)
    
    # =========================================================================
    # Filter by adjusted p-value (must come after correction)
    # =========================================================================
    if filters and 'max_adjusted_p' in filters and p_adj is not None:
        adj_mask = p_adj <= filters['max_adjusted_p']
        if not adj_mask.all():
            indices = np.nonzero(adj_mask)[0]
            kept_words = [kept_words[i] for i in indices]
            a_arr = a_arr[indices]
            b_arr = b_arr[indices]
            relA = relA[indices]
            relB = relB[indices]
            ratio = ratio[indices]
            pvals = pvals[indices]
            p_adj = p_adj[indices]
            if stat_values is not None:
                stat_values = stat_values[indices]
    
    out = []
    for i, w in enumerate(kept_words):
        entry = {
            "word": w,
            "abs_freqA": int(a_arr[i]),
            "abs_freqB": int(b_arr[i]),
            "rel_freqA": float(relA[i]),
            "rel_freqB": float(relB[i]),
            "rel_ratio": float(ratio[i]) if np.isfinite(ratio[i]) else np.inf,
        }
        if stat_values is not None:
            entry["statistic"] = float(stat_values[i])
        entry["p_value"] = float(pvals[i])
        if p_adj is not None:
            entry["adjusted_p_value"] = float(p_adj[i])
        out.append(entry)
    out.sort(key=lambda r: r[sort_by], reverse=not ascending)
    if output_mode == "list":
        return out

    results = pd.DataFrame(out)
    if sort_by in results.columns:
        results = results.sort_values(sort_by, ascending=ascending, kind="mergesort").reset_index(drop=True)
    if output_mode == "file":
        _write_tabular_output(results, output_path)
    return results
