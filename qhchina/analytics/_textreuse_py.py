"""
Pure-Python fallback for ``qhchina.analytics.cython_ext.textreuse``.

Mirrors the Cython functions ``fingerprint_documents``,
``find_candidate_pairs`` and ``merge_and_verify`` with the same signatures
and the same results (up to hash collisions in the Cython fingerprints,
which can only add seeds that verification then rejects).  Used
automatically when the compiled extension is not available.
"""

import numpy as np


def fingerprint_documents(encoded_docs, n):
    """Assign an integer ID to the n-gram at every position of every document.

    Returns ``(ngram_ids, doc_ids, positions)`` as int64/int32/int32 arrays.
    """
    ngram_vocab = {}
    ngram_ids, doc_ids, positions = [], [], []
    for d, doc in enumerate(encoded_docs):
        tokens = [int(t) for t in doc]
        for i in range(len(tokens) - n + 1):
            gram = tuple(tokens[i:i + n])
            gid = ngram_vocab.setdefault(gram, len(ngram_vocab))
            ngram_ids.append(gid)
            doc_ids.append(d)
            positions.append(i)
    return (
        np.asarray(ngram_ids, dtype=np.int64),
        np.asarray(doc_ids, dtype=np.int32),
        np.asarray(positions, dtype=np.int32),
    )


def find_candidate_pairs(ngram_ids, doc_ids, positions, within_documents):
    """Map ``(doc_a, doc_b)`` (``doc_a <= doc_b``) to sorted seed arrays ``(pos_a, pos_b)``."""
    groups = {}
    for gid, d, p in zip(ngram_ids.tolist(), doc_ids.tolist(), positions.tolist()):
        groups.setdefault(gid, []).append((d, p))

    candidates = {}
    for occurrences in groups.values():
        for i in range(len(occurrences)):
            da, pa = occurrences[i]
            for j in range(i + 1, len(occurrences)):
                db, pb = occurrences[j]
                if da == db and not within_documents:
                    continue
                if da <= db:
                    candidates.setdefault((da, db), []).append((pa, pb))
                else:
                    candidates.setdefault((db, da), []).append((pb, pa))

    result = {}
    for key, seeds in candidates.items():
        seeds.sort()
        result[key] = (
            np.asarray([s[0] for s in seeds], dtype=np.int32),
            np.asarray([s[1] for s in seeds], dtype=np.int32),
        )
    return result


def _chain_seeds(seeds, max_gap):
    """Group seeds (sorted by ``(pos_a, pos_b)``) into chains moving forward in both documents.

    A seed may extend a chain when it lies after the chain's last seed in
    both documents, at most ``max_gap`` further on in document A, and on a
    diagonal (``pos_a - pos_b``) at most ``max_gap`` away from it.  Seeds
    sharing a ``pos_a`` are matched to chains greedily, closest diagonal
    first.  Open chains are indexed by the diagonal of their last seed, so
    each seed only looks at nearby diagonals.  Returns a list of chains,
    each a list of ``(pos_a, pos_b)``.
    """
    chains = []      # chain id -> list of seeds
    by_diag = {}     # diagonal of last seed -> ids of open chains ending there
    last_sweep = None
    i = 0
    n_seeds = len(seeds)
    while i < n_seeds:
        a = seeds[i][0]
        j = i
        while j < n_seeds and seeds[j][0] == a:
            j += 1
        group = seeds[i:j]
        i = j

        # Drop chains that can no longer be extended (amortised sweep).
        if last_sweep is None or a - last_sweep > max_gap:
            for d in list(by_diag):
                ids = [c for c in by_diag[d] if a - chains[c][-1][0] <= max_gap]
                if ids:
                    by_diag[d] = ids
                else:
                    del by_diag[d]
            last_sweep = a

        candidates = []
        for si, (_, b) in enumerate(group):
            diag = a - b
            for d in range(diag - max_gap, diag + max_gap + 1):
                for c in by_diag.get(d, ()):
                    end_a, end_b = chains[c][-1]
                    if a - end_a > max_gap or b <= end_b:
                        continue
                    candidates.append((abs(diag - d), -end_a, b, c, si))
        candidates.sort()

        seed_taken = [False] * len(group)
        chain_taken = set()
        for _, _, _, c, si in candidates:
            if seed_taken[si] or c in chain_taken:
                continue
            seed_taken[si] = True
            chain_taken.add(c)
            end_a, end_b = chains[c][-1]
            by_diag[end_a - end_b].remove(c)
            chains[c].append(group[si])
            by_diag.setdefault(a - group[si][1], []).append(c)

        for si, seed in enumerate(group):
            if not seed_taken[si]:
                by_diag.setdefault(seed[0] - seed[1], []).append(len(chains))
                chains.append([seed])

    return chains


def _banded_edit_distance(seq_a, start_a, len_a, seq_b, start_b, len_b, band):
    """Levenshtein distance restricted to ``band`` diagonals; ``band + 1`` if exceeded."""
    inf = band + 1
    prev = [inf] * (len_b + 1)
    for j in range(min(band + 1, len_b + 1)):
        prev[j] = j
    for i in range(1, len_a + 1):
        cur = [inf] * (len_b + 1)
        if i <= band:
            cur[0] = i
        token_a = seq_a[start_a + i - 1]
        for j in range(max(1, i - band), min(len_b, i + band) + 1):
            best = prev[j - 1] + (0 if token_a == seq_b[start_b + j - 1] else 1)
            if prev[j] + 1 < best:
                best = prev[j] + 1
            if cur[j - 1] + 1 < best:
                best = cur[j - 1] + 1
            cur[j] = best
        prev = cur
    return min(prev[len_b], inf)


def merge_and_verify(seeds_pos_a, seeds_pos_b, tokens_a, tokens_b, n, max_gap, max_distance):
    """Chain nearby seeds into passages and verify them with banded edit distance.

    A chain that fails verification is split at its widest gap between
    consecutive seeds and each part is verified on its own, recursively,
    so a valid passage is not lost because a neighbouring one was merged
    into the same chain.  Returns dicts with keys ``pos_a``, ``pos_b``,
    ``len_a``, ``len_b``, ``distance``, sorted by ``(pos_a, pos_b)``.
    """
    seeds = sorted(zip(np.asarray(seeds_pos_a).tolist(), np.asarray(seeds_pos_b).tolist()))
    if not seeds:
        return []
    tok_a = np.asarray(tokens_a).tolist()
    tok_b = np.asarray(tokens_b).tolist()

    results = []
    for chain in _chain_seeds(seeds, max_gap):
        stack = [(0, len(chain) - 1)]
        while stack:
            lo, hi = stack.pop()
            pa, pb = chain[lo]
            len_a = min(chain[hi][0] - pa + n, len(tok_a) - pa)
            len_b = min(chain[hi][1] - pb + n, len(tok_b) - pb)
            if len_a <= 0 or len_b <= 0:
                continue
            dist = _banded_edit_distance(tok_a, pa, len_a, tok_b, pb, len_b, max_distance)
            if dist <= max_distance:
                results.append({
                    'pos_a': pa, 'pos_b': pb,
                    'len_a': len_a, 'len_b': len_b,
                    'distance': dist,
                })
                continue
            # Split at the widest gap (first one on ties); a chain without
            # gaps is an exact match and cannot fail.
            split, widest = -1, 1
            for k in range(lo, hi):
                gap = max(chain[k + 1][0] - chain[k][0], chain[k + 1][1] - chain[k][1])
                if gap > widest:
                    split, widest = k, gap
            if split >= 0:
                stack.append((split + 1, hi))
                stack.append((lo, split))

    results.sort(key=lambda p: (p['pos_a'], p['pos_b']))
    return results
