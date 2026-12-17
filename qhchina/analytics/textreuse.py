"""
Text reuse detection across a collection of tokenized documents.

Uses a seed-and-extend algorithm (similar to BLAST in bioinformatics):
1. Build vocabulary of n-grams and map to integer IDs
2. Fingerprint each document with n-gram hashes at each position
3. Build an inverted index to find candidate matching positions
4. Chain nearby seeds and verify with banded edit distance, splitting
   chains that fail verification at their widest gap

Each document is a ``list[str]`` of tokens.  For character-level analysis
of raw strings, convert with ``[list(text) for text in raw_texts]``.

Uses the Cython extension when compiled (see setup.py), otherwise the
slower pure-Python implementation in ``_textreuse_py``.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("qhchina.analytics.textreuse")

try:
    from .cython_ext.textreuse import fingerprint_documents, find_candidate_pairs, merge_and_verify
    CYTHON_AVAILABLE = True
except ImportError:
    from ._textreuse_py import fingerprint_documents, find_candidate_pairs, merge_and_verify
    CYTHON_AVAILABLE = False
    logger.warning("Cython extensions not available; using slower Python fallback.")


__all__ = [
    'find_shared_sequences',
]

_RESULT_COLUMNS = ['doc_a', 'doc_b', 'pos_a', 'pos_b', 'length', 'similarity', 'passage_a', 'passage_b']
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


def _validate_documents(documents):
    """Validate that *documents* is a ``list[list[str]]`` and return it."""
    if not isinstance(documents, list):
        raise TypeError(
            f"documents must be a list[list[str]], got {type(documents).__name__}"
        )
    for i, doc in enumerate(documents):
        if not isinstance(doc, list):
            raise TypeError(
                f"Each document must be a list[str], "
                f"but document {i} is {type(doc).__name__}"
            )
    return documents


def _build_token_vocab(docs):
    """Build vocabulary mapping tokens to integer IDs."""
    vocab = {}
    idx = 0
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = idx
                idx += 1
    return vocab


def _encode_docs(docs, token_vocab):
    """Encode documents as int32 arrays using token vocabulary."""
    encoded = []
    for doc in docs:
        arr = np.array([token_vocab[t] for t in doc], dtype=np.int32)
        encoded.append(arr)
    return encoded


def find_shared_sequences(
    documents: list[list[str]],
    *,
    n: int = 5,
    min_length: int = 10,
    min_similarity: float = 0.8,
    within_documents: bool = False,
    output: str | None = "dataframe",
    _max_gap: int | None = None,
    _max_distance: int | None = None,
) -> pd.DataFrame | list[dict]:
    """
    Find shared sequences (text reuse) across a collection of documents.

    Uses a seed-and-extend algorithm: finds exact n-gram matches as seeds,
    merges nearby seeds into passage candidates, then verifies each with
    banded edit distance. This allows fuzzy matching (insertions, deletions,
    substitutions) while remaining fast at scale.

    Each document is a ``list[str]`` of tokens.  For character-level
    analysis of raw strings, convert with
    ``[list(text) for text in raw_texts]``.

    Args:
        documents: List of tokenized documents (``list[list[str]]``).
        n (int): N-gram size for seeding. Smaller values find more matches
            but are slower. Default 5.
        min_length (int): Minimum passage length (in tokens) to report.
            Default 10.
        min_similarity (float): Minimum similarity score (0-1) for a passage
            to be reported. Computed as ``1 - distance / max_length``.
            Default 0.8.
        within_documents (bool): If True, also detect repeated passages
            within a single document. If False (default), only compare
            distinct document pairs.
        output (str | None): Output mode.
            - ``"dataframe"`` (default): return a pandas DataFrame.
            - ``"list"``: return a ``list[dict]``.
            - File path ending in ``.csv``, ``.tsv``, ``.txt``, or ``.json``:
              write the results to that file and return a pandas DataFrame.
            - ``None``: alias for ``"dataframe"``.
        _max_gap (int | None): Maximum gap (in token positions)
            between consecutive seeds to still merge them into one passage.
            Defaults to ``n + 1``.  Why: a single substitution destroys
            ``n`` consecutive n-gram seeds, producing a gap of exactly
            ``n``; the default ``n + 1`` bridges that gap.  Increase to
            tolerate longer insertions/deletions between seed clusters.
        _max_distance (int | None): Maximum edit distance
            allowed during passage verification.  Also controls the band
            width of the banded Levenshtein computation, so it affects
            both accuracy and speed.  Defaults to
            ``int((1 - min_similarity) * min_length)`` — i.e. the number
            of edits that would reduce a minimal-length passage to exactly
            the similarity threshold.  Increase if you expect long passages
            with many local edits that still meet ``min_similarity``
            overall.

    Returns:
        pd.DataFrame or list[dict] in reading order (by document pair, then position), with columns/keys:

            - **doc_a** (int): Index of the first document.
            - **doc_b** (int): Index of the second document (may equal
              doc_a when ``within_documents=True``).
            - **pos_a** (int): Start position in document A.
            - **pos_b** (int): Start position in document B.
            - **length** (int): Length of the matched passage (maximum of
              len_a and len_b).
            - **similarity** (float): Similarity score (1 - distance/length).
            - **passage_a** (str): Matched text from document A.
            - **passage_b** (str): Matched text from document B.

    Example:
        Three invented descriptions of the same spring: a county gazetteer, a
        provincial gazetteer that copied from it with small changes, and a
        travel diary that only paraphrases:

        >>> from qhchina.analytics import find_shared_sequences
        >>> county = "云栖镇在县北六十里四面皆山镇北有山曰青崖其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉"
        >>> province = "青崖山在府城东北其上多松其下有泉泉水清冽可以烹茶土人谓之玉泉相传其水能愈目疾"
        >>> travel = "余游云栖访玉泉泉在青崖下水甚清冽汲以烹茶味极甘"
        >>> docs = [list(county), list(province), list(travel)]
        >>> matches = find_shared_sequences(docs, n=4, min_length=8)
        >>> matches[["doc_a", "doc_b", "similarity"]].round(3)
           doc_a  doc_b  similarity
        0      0      1       0.954
        >>> print(matches.loc[0, "passage_a"])
        其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉
        >>> print(matches.loc[0, "passage_b"])
        其上多松其下有泉泉水清冽可以烹茶土人谓之玉泉

        The borrowed passage is found despite the changed word (乡人 → 土人); the
        paraphrase in the travel diary is not. Require exact copies only:

        >>> find_shared_sequences(docs, n=4, min_length=8, min_similarity=1.0).empty
        True

        Two borrowed passages close together, separated by a short insertion
        (相传), are reported separately:

        >>> county = county + "岁大旱泉不竭乡人以为神乃立祠于泉侧"
        >>> province = "青崖山在府城东北其上多松其下有泉泉水清冽可以烹茶土人谓之玉泉相传岁大旱泉不竭乡人以为神立祠祀之"
        >>> matches = find_shared_sequences([list(county), list(province)], n=4, min_length=8)
        >>> matches[["pos_a", "pos_b", "similarity", "passage_a"]]
           pos_a  pos_b  similarity               passage_a
        0     20      8      0.9545  其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉
        1     42     32      1.0000             岁大旱泉不竭乡人以为神

        Results follow the order of the text. To see the closest matches first,
        sort by similarity:

        >>> matches.sort_values("similarity", ascending=False)["passage_a"].tolist()
        ['岁大旱泉不竭乡人以为神', '其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉']

        A lower ``min_similarity`` tolerates more edits, so the two are joined
        into one longer passage:

        >>> loose = find_shared_sequences([list(county), list(province)], n=4, min_length=8,
        ...                               min_similarity=0.5)
        >>> print(loose.loc[0, "passage_b"])
        其上多松其下有泉泉水清冽可以烹茶土人谓之玉泉相传岁大旱泉不竭乡人以为神

        Tokenized documents work the same way, with words instead of characters:

        >>> docs = [["天地", "玄黄", "宇宙", "洪荒", "日月", "盈昃"],
        ...         ["天地", "玄黄", "宇宙", "洪荒", "寒来", "暑往"]]
        >>> find_shared_sequences(docs, n=2, min_length=3)[["length", "passage_a"]]
           length passage_a
        0       4  天地玄黄宇宙洪荒
    """
    output_mode, output_path = _resolve_tabular_output(output)

    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if min_length < 1:
        raise ValueError(f"min_length must be >= 1, got {min_length}")
    if not 0 < min_similarity <= 1.0:
        raise ValueError(f"min_similarity must be in (0, 1], got {min_similarity}")

    max_gap = _max_gap if _max_gap is not None else n + 1
    max_distance = _max_distance if _max_distance is not None else max(1, int((1.0 - min_similarity) * min_length))

    docs = _validate_documents(documents)

    if not docs:
        if output_mode == "list":
            return []
        empty_df = pd.DataFrame(columns=_RESULT_COLUMNS)
        if output_mode == "file":
            _write_tabular_output(empty_df, output_path)
        return empty_df

    token_vocab = _build_token_vocab(docs)
    encoded = _encode_docs(docs, token_vocab)

    ngram_ids, doc_ids, positions = fingerprint_documents(encoded, n)

    if len(ngram_ids) == 0:
        if output_mode == "list":
            return []
        empty_df = pd.DataFrame(columns=_RESULT_COLUMNS)
        if output_mode == "file":
            _write_tabular_output(empty_df, output_path)
        return empty_df

    candidate_pairs = find_candidate_pairs(
        ngram_ids, doc_ids, positions, within_documents
    )

    results = []
    for (da, db), (sp_a, sp_b) in candidate_pairs.items():
        passages = merge_and_verify(
            sp_a, sp_b, encoded[da], encoded[db], n, max_gap, max_distance
        )

        for p in passages:
            length = max(p['len_a'], p['len_b'])
            if length < min_length:
                continue

            similarity = 1.0 - p['distance'] / length if length > 0 else 0.0
            if similarity < min_similarity:
                continue

            pa_start = p['pos_a']
            pb_start = p['pos_b']

            results.append({
                'doc_a': da,
                'doc_b': db,
                'pos_a': pa_start,
                'pos_b': pb_start,
                'length': length,
                'similarity': round(similarity, 4),
                'passage_a': ''.join(docs[da][pa_start:pa_start + p['len_a']]),
                'passage_b': ''.join(docs[db][pb_start:pb_start + p['len_b']]),
            })

    # Reading order: by document pair, then by position in the text.
    results.sort(key=lambda r: (r['doc_a'], r['doc_b'], r['pos_a'], r['pos_b']))

    if output_mode == "list":
        return results

    df = pd.DataFrame(results, columns=_RESULT_COLUMNS) if results else pd.DataFrame(columns=_RESULT_COLUMNS)
    if output_mode == "file":
        _write_tabular_output(df, output_path)
    return df
