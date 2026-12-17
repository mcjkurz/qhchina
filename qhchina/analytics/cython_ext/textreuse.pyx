# distutils: define_macros=NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: infer_types=True
"""
Cython-accelerated text reuse detection via seed-and-extend.

Provides fast n-gram fingerprinting and seed merging with banded
edit distance verification, all with the GIL released for maximum
throughput on large corpora.
"""
import numpy as np
cimport numpy as np
from libc.stdint cimport int32_t, int64_t, uint64_t
from libc.stdlib cimport malloc, free


def fingerprint_documents(list encoded_docs, int n):
    """
    Compute n-gram fingerprints for a list of integer-encoded documents.

    For each document (a 1-D int32 array of token IDs), produces a
    polynomial hash of the n-gram at each position.

    Parameters
    ----------
    encoded_docs : list of numpy.ndarray (int32, contiguous)
        Each element is a 1-D array of token IDs for one document.
    n : int
        N-gram size for fingerprinting.

    Returns
    -------
    tuple of (ngram_ids, doc_ids, positions)
        ngram_ids : int64 array — hash of the n-gram at each position
        doc_ids : int32 array — which document each fingerprint belongs to
        positions : int32 array — token position within the document
    """
    cdef Py_ssize_t num_docs = len(encoded_docs)
    cdef Py_ssize_t total_ngrams = 0
    cdef Py_ssize_t d, i, doc_len
    cdef uint64_t h
    cdef int32_t[::1] doc_view
    cdef uint64_t base = 31

    for d in range(num_docs):
        doc_len = len(encoded_docs[d])
        if doc_len >= n:
            total_ngrams += doc_len - n + 1

    ngram_ids_np = np.empty(total_ngrams, dtype=np.int64)
    doc_ids_np = np.empty(total_ngrams, dtype=np.int32)
    positions_np = np.empty(total_ngrams, dtype=np.int32)

    cdef int64_t[::1] ngram_ids = ngram_ids_np
    cdef int32_t[::1] doc_ids = doc_ids_np
    cdef int32_t[::1] positions = positions_np

    # Precompute base^n for the rolling hash removal step
    cdef uint64_t base_n = 1
    cdef Py_ssize_t k
    for k in range(n):
        base_n = base_n * base

    cdef Py_ssize_t idx = 0
    cdef Py_ssize_t j

    for d in range(num_docs):
        doc_arr = encoded_docs[d]
        doc_view = doc_arr
        doc_len = doc_view.shape[0]

        if doc_len < n:
            continue

        # Compute hash for the first n-gram from scratch
        h = 0
        for j in range(n):
            h = h * base + <uint64_t>doc_view[j]
        ngram_ids[idx] = <int64_t>h
        doc_ids[idx] = <int32_t>d
        positions[idx] = 0
        idx += 1

        # Rabin-Karp rolling hash: O(1) per subsequent position
        for i in range(1, doc_len - n + 1):
            h = h * base - <uint64_t>doc_view[i - 1] * base_n + <uint64_t>doc_view[i + n - 1]
            ngram_ids[idx] = <int64_t>h
            doc_ids[idx] = <int32_t>d
            positions[idx] = <int32_t>i
            idx += 1

    return ngram_ids_np, doc_ids_np, positions_np


def find_candidate_pairs(int64_t[::1] ngram_ids, int32_t[::1] doc_ids,
                         int32_t[::1] positions,
                         bint within_documents):
    """
    Build candidate seed-match pairs from fingerprint arrays.

    Groups fingerprints by n-gram hash (via sorting), then emits all
    valid ``(doc_a, doc_b, pos_a, pos_b)`` seed pairs within each group.

    Parameters
    ----------
    ngram_ids : int64 array
        N-gram hashes (from ``fingerprint_documents``).
    doc_ids : int32 array
        Document index for each fingerprint.
    positions : int32 array
        Token position within the document for each fingerprint.
    within_documents : bool
        If True, also emit pairs where ``doc_a == doc_b`` (self-reuse
        within a single document).  If False, only pair distinct documents.

    Returns
    -------
    dict of (int, int) -> (ndarray, ndarray)
        Maps ``(doc_a, doc_b)`` with ``doc_a <= doc_b`` to a pair of
        int32 arrays ``(pos_a, pos_b)``, sorted by ``(pos_a, pos_b)``.
    """
    cdef Py_ssize_t N = ngram_ids.shape[0]
    if N == 0:
        return {}

    order_np = np.argsort(np.asarray(ngram_ids))
    cdef int64_t[::1] order = order_np.astype(np.int64)

    candidates = {}

    cdef Py_ssize_t grp_start = 0
    cdef Py_ssize_t grp_end, gi, gj, n_seeds
    cdef int64_t cur_hash
    cdef int32_t da, db, pa, pb
    cdef int32_t[::1] va, vb

    while grp_start < N:
        cur_hash = ngram_ids[order[grp_start]]
        grp_end = grp_start + 1
        while grp_end < N and ngram_ids[order[grp_end]] == cur_hash:
            grp_end += 1

        if grp_end - grp_start < 2:
            grp_start = grp_end
            continue

        for gi in range(grp_start, grp_end):
            da = doc_ids[order[gi]]
            pa = positions[order[gi]]
            for gj in range(gi + 1, grp_end):
                db = doc_ids[order[gj]]
                if da == db and not within_documents:
                    continue
                pb = positions[order[gj]]
                if da <= db:
                    key = (da, db)
                    try:
                        (<list>candidates[key]).append((pa, pb))
                    except KeyError:
                        candidates[key] = [(pa, pb)]
                else:
                    key = (db, da)
                    try:
                        (<list>candidates[key]).append((pb, pa))
                    except KeyError:
                        candidates[key] = [(pb, pa)]

        grp_start = grp_end

    result = {}
    for pair_key, seed_list in candidates.items():
        seed_list.sort()
        n_seeds = len(seed_list)
        arr_a = np.empty(n_seeds, dtype=np.int32)
        arr_b = np.empty(n_seeds, dtype=np.int32)
        va = arr_a
        vb = arr_b
        for gi in range(n_seeds):
            va[gi] = seed_list[gi][0]
            vb[gi] = seed_list[gi][1]
        result[pair_key] = (arr_a, arr_b)

    return result


cdef inline int _min_int(int a, int b) noexcept nogil:
    return a if a < b else b


def merge_and_verify(int32_t[::1] seeds_pos_a, int32_t[::1] seeds_pos_b,
                     int32_t[::1] tokens_a, int32_t[::1] tokens_b,
                     int n, int max_gap, int max_distance):
    """
    Chain nearby seed matches into passages and verify with banded edit distance.

    Seeds are visited in ``(pos_a, pos_b)`` order.  A seed may extend a
    chain when it lies after the chain's last seed in both documents, at
    most *max_gap* further on in document A, and on a diagonal
    (``pos_a - pos_b``) at most *max_gap* away from it.  Seeds sharing a
    ``pos_a`` are matched to open chains greedily, closest diagonal first,
    so separate alignment regions (common in large documents) stay apart.

    Each chain spans ``[first seed, last seed + n)`` in both documents and
    is verified with banded edit distance.  A chain that fails is split at
    its widest gap between consecutive seeds and each part is verified on
    its own, recursively, so a valid passage is not lost because a nearby
    partial match was chained to it.

    Must give the same results as ``qhchina.analytics._textreuse_py.merge_and_verify``.

    Parameters
    ----------
    seeds_pos_a, seeds_pos_b : 1-D int32 arrays (contiguous)
        Parallel arrays of matching positions in doc A and doc B.
    tokens_a, tokens_b : 1-D int32 arrays (contiguous)
        Full token ID sequences for documents A and B.
    n : int
        N-gram size used for seeding. Each seed covers positions
        [pos, pos+n), so passage length is (end - start + n).
    max_gap : int
        Maximum advance in ``pos_a`` between consecutive seeds of a chain,
        and maximum diagonal offset difference between them.
    max_distance : int
        Maximum edit distance (band width) for verification.

    Returns
    -------
    list of dict
        Each dict has keys: 'pos_a', 'pos_b', 'len_a', 'len_b', 'distance',
        sorted by ``(pos_a, pos_b)``.  Only passages with
        distance <= max_distance are returned.
    """
    cdef Py_ssize_t n_seeds = seeds_pos_a.shape[0]
    if n_seeds == 0:
        return []

    # Seeds in (pos_a, pos_b) order.
    order_np = np.lexsort((np.asarray(seeds_pos_b), np.asarray(seeds_pos_a)))
    sa_np = np.ascontiguousarray(np.asarray(seeds_pos_a)[order_np], dtype=np.int32)
    sb_np = np.ascontiguousarray(np.asarray(seeds_pos_b)[order_np], dtype=np.int32)
    cdef int32_t[::1] sa = sa_np
    cdef int32_t[::1] sb = sb_np

    # Chains as linked lists over sorted seed indices.  Open chains are
    # indexed by the diagonal of their last seed, so each seed only looks
    # at the 2 * max_gap + 1 diagonals around its own.
    next_np = np.full(n_seeds, -1, dtype=np.int64)
    head_np = np.empty(n_seeds, dtype=np.int64)
    tail_np = np.empty(n_seeds, dtype=np.int64)
    chain_of_np = np.empty(n_seeds, dtype=np.int64)
    taken_np = np.zeros(n_seeds, dtype=np.uint8)
    cdef int64_t[::1] next_seed = next_np
    cdef int64_t[::1] chain_head = head_np     # chain id -> first seed index
    cdef int64_t[::1] chain_tail = tail_np     # chain id -> last seed index
    cdef int64_t[::1] chain_of = chain_of_np   # seed index -> chain id
    cdef unsigned char[::1] seed_taken = taken_np
    cdef Py_ssize_t n_chains = 0
    cdef dict by_diag = {}         # diagonal -> ids of open chains ending there
    cdef list ids, kept, candidates
    cdef set chain_taken

    cdef Py_ssize_t i = 0, j, si, g, tail, cid, k, lo_k, hi_k, mid
    cdef Py_ssize_t prev_start = 0, prev_end = 0
    cdef int32_t a, b, end_a, end_b, prev_a = -1
    cdef int64_t diag, d, ddiff, last_sweep = 0
    cdef bint swept = False, any_left

    while i < n_seeds:
        a = sa[i]
        j = i
        while j < n_seeds and sa[j] == a:
            j += 1
        g = j - i

        # Drop chains that can no longer be extended (amortised sweep).
        if not swept or a - last_sweep > max_gap:
            for key in list(by_diag):
                kept = []
                for cid in <list>by_diag[key]:
                    if a - sa[chain_tail[cid]] <= max_gap:
                        kept.append(cid)
                if kept:
                    by_diag[key] = kept
                else:
                    del by_diag[key]
            last_sweep = a
            swept = True

        # Fast path: a seed whose chain ends at (a - 1, b - 1) continues it.
        # That pairing (diagonal difference 0, latest possible end) is the
        # one the greedy matching below would pick first, and no other seed
        # can claim that chain with the same key, so taking it up front
        # gives identical results.  The diagonal is unchanged, so by_diag
        # needs no update.
        any_left = False
        chain_taken = set()
        for si in range(g):
            seed_taken[i + si] = 0
            if prev_a == a - 1:
                b = sb[i + si] - 1
                lo_k = prev_start
                hi_k = prev_end
                while lo_k < hi_k:
                    mid = (lo_k + hi_k) >> 1
                    if sb[mid] < b:
                        lo_k = mid + 1
                    else:
                        hi_k = mid
                if lo_k < prev_end and sb[lo_k] == b:
                    k = lo_k
                    cid = chain_of[k]
                    if chain_tail[cid] == k:
                        next_seed[k] = i + si
                        chain_tail[cid] = i + si
                        chain_of[i + si] = cid
                        seed_taken[i + si] = 1
                        chain_taken.add(cid)
                        continue
            any_left = True

        if any_left:
            candidates = []
            for si in range(g):
                if seed_taken[i + si]:
                    continue
                b = sb[i + si]
                diag = <int64_t>a - b
                for d in range(diag - max_gap, diag + max_gap + 1):
                    ids = by_diag.get(d)
                    if ids is None:
                        continue
                    for cid in ids:
                        if cid in chain_taken:
                            continue
                        tail = chain_tail[cid]
                        end_a = sa[tail]
                        end_b = sb[tail]
                        if a - end_a > max_gap or b <= end_b:
                            continue
                        ddiff = diag - d
                        if ddiff < 0:
                            ddiff = -ddiff
                        candidates.append((ddiff, -end_a, b, cid, si))
            candidates.sort()

            for cand in candidates:
                cid = cand[3]
                si = cand[4]
                if seed_taken[i + si] or cid in chain_taken:
                    continue
                seed_taken[i + si] = 1
                chain_taken.add(cid)
                tail = chain_tail[cid]
                (<list>by_diag[<int64_t>sa[tail] - sb[tail]]).remove(cid)
                next_seed[tail] = i + si
                chain_tail[cid] = i + si
                chain_of[i + si] = cid
                diag = <int64_t>a - sb[i + si]
                ids = by_diag.get(diag)
                if ids is None:
                    by_diag[diag] = [cid]
                else:
                    ids.append(cid)

            for si in range(g):
                if not seed_taken[i + si]:
                    cid = n_chains
                    n_chains += 1
                    chain_head[cid] = i + si
                    chain_tail[cid] = i + si
                    chain_of[i + si] = cid
                    diag = <int64_t>a - sb[i + si]
                    ids = by_diag.get(diag)
                    if ids is None:
                        by_diag[diag] = [cid]
                    else:
                        ids.append(cid)

        prev_a = a
        prev_start = i
        prev_end = j
        i = j

    # Verify each chain; split failing chains at their widest gap.
    members_np = np.empty(n_seeds, dtype=np.int64)
    cdef int64_t[::1] members = members_np
    cdef Py_ssize_t m, lo, hi, split
    cdef int64_t s
    cdef int32_t pa, pb, gap, widest
    cdef Py_ssize_t len_a_val, len_b_val
    cdef int dist
    cdef list stack
    cdef list results = []

    for cid in range(n_chains):
        m = 0
        s = chain_head[cid]
        while s != -1:
            members[m] = s
            m += 1
            s = next_seed[<Py_ssize_t>s]

        stack = [(0, m - 1)]
        while stack:
            lo, hi = stack.pop()
            pa = sa[members[lo]]
            pb = sb[members[lo]]
            len_a_val = <Py_ssize_t>(sa[members[hi]] - pa + n)
            len_b_val = <Py_ssize_t>(sb[members[hi]] - pb + n)
            if pa + len_a_val > tokens_a.shape[0]:
                len_a_val = tokens_a.shape[0] - pa
            if pb + len_b_val > tokens_b.shape[0]:
                len_b_val = tokens_b.shape[0] - pb
            if len_a_val <= 0 or len_b_val <= 0:
                continue

            dist = _banded_edit_distance(tokens_a, pa, len_a_val,
                                         tokens_b, pb, len_b_val,
                                         max_distance)
            if dist <= max_distance:
                results.append({
                    'pos_a': int(pa),
                    'pos_b': int(pb),
                    'len_a': int(len_a_val),
                    'len_b': int(len_b_val),
                    'distance': dist,
                })
                continue

            # Split at the widest gap (first one on ties); a chain without
            # gaps is an exact match and cannot fail.
            split = -1
            widest = 1
            for k in range(lo, hi):
                gap = sa[members[k + 1]] - sa[members[k]]
                if sb[members[k + 1]] - sb[members[k]] > gap:
                    gap = sb[members[k + 1]] - sb[members[k]]
                if gap > widest:
                    split = k
                    widest = gap
            if split >= 0:
                stack.append((split + 1, hi))
                stack.append((lo, split))

    results.sort(key=lambda p: (p['pos_a'], p['pos_b']))
    return results


cdef int _banded_edit_distance(int32_t[::1] seq_a, Py_ssize_t start_a, Py_ssize_t len_a,
                               int32_t[::1] seq_b, Py_ssize_t start_b, Py_ssize_t len_b,
                               int band) nogil:
    """
    Banded Levenshtein distance between two subsequences.

    Only computes cells within `band` diagonals of the main diagonal,
    giving O(n * band) time instead of O(n * m).
    Returns band+1 if the true distance exceeds the band.
    """
    cdef Py_ssize_t i, j, j_start, j_end
    cdef int sub_cost, ins_cost, del_cost, best
    cdef int* prev_row
    cdef int* curr_row
    cdef Py_ssize_t alloc_size = len_b + 1

    prev_row = <int*>malloc(alloc_size * sizeof(int))
    curr_row = <int*>malloc(alloc_size * sizeof(int))

    if prev_row == NULL or curr_row == NULL:
        if prev_row != NULL:
            free(prev_row)
        if curr_row != NULL:
            free(curr_row)
        return band + 1

    for j in range(alloc_size):
        prev_row[j] = band + 1

    prev_row[0] = 0
    for j in range(1, _min_int(band + 1, <int>alloc_size)):
        prev_row[j] = j

    for i in range(1, len_a + 1):
        j_start = 1 if (i - band) < 1 else (i - band)
        j_end = len_b if (i + band) > len_b else (i + band)

        for j in range(alloc_size):
            curr_row[j] = band + 1

        if j_start == 1:
            curr_row[0] = i if i <= band else band + 1

        for j in range(j_start, j_end + 1):
            if seq_a[start_a + i - 1] == seq_b[start_b + j - 1]:
                sub_cost = prev_row[j - 1]
            else:
                sub_cost = prev_row[j - 1] + 1

            del_cost = prev_row[j] + 1
            ins_cost = curr_row[j - 1] + 1

            best = sub_cost
            if del_cost < best:
                best = del_cost
            if ins_cost < best:
                best = ins_cost
            curr_row[j] = best

        # Swap rows
        prev_row, curr_row = curr_row, prev_row

    best = prev_row[len_b]

    free(prev_row)
    free(curr_row)

    return best
