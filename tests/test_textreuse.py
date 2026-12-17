"""
Tests for qhchina.analytics.textreuse module.
"""
import pytest
import pandas as pd


class TestFindSharedSequences:
    """Tests for find_shared_sequences()."""

    def test_basic_match(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [list("天地玄黄宇宙洪荒日月盈昃"), list("天地玄黄宇宙洪荒")]
        result = find_shared_sequences(docs, n=3, min_length=5, min_similarity=0.8)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert result.iloc[0]['similarity'] >= 0.8

    def test_multiple_documents(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [list("天地玄黄宇宙洪荒"), list("天地玄黄日月盈昃")]
        result = find_shared_sequences(docs, n=2, min_length=3, min_similarity=0.8)
        assert isinstance(result, pd.DataFrame)

    def test_all_pairs(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [list("ABCDEFGH"), list("ABCDEFIJ"), list("XXXXXXXXY")]
        result = find_shared_sequences(docs, n=3, min_length=3, min_similarity=0.7)
        assert isinstance(result, pd.DataFrame)
        if len(result) > 0:
            assert all(result['doc_a'] <= result['doc_b'])

    def test_tokenized_input(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [['a', 'b', 'c', 'd', 'e', 'f', 'g'],
                ['a', 'b', 'c', 'd', 'e', 'x', 'y']]
        result = find_shared_sequences(docs, n=3, min_length=3, min_similarity=0.7)
        assert isinstance(result, pd.DataFrame)

    def test_empty_documents(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        result = find_shared_sequences([], n=3, min_length=3)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_as_list(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [list("天地玄黄宇宙洪荒"), list("天地玄黄宇宙洪荒")]
        result = find_shared_sequences(docs, n=3, min_length=3,
                                       min_similarity=0.8, output="list")
        assert isinstance(result, list)
        if result:
            assert 'similarity' in result[0]
            assert 'passage_a' in result[0]

    def test_file_output_csv(self, tmp_path):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [list("天地玄黄宇宙洪荒"), list("天地玄黄宇宙洪荒")]
        out_path = tmp_path / "reuse.csv"
        result = find_shared_sequences(docs, n=3, min_length=3, output=str(out_path))
        assert isinstance(result, pd.DataFrame)
        assert out_path.exists()

    def test_invalid_output_raises(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [list("天地玄黄宇宙洪荒"), list("天地玄黄宇宙洪荒")]
        with pytest.raises(ValueError, match="output|extension|File output path"):
            find_shared_sequences(docs, output="reuse.parquet")

    def test_output_columns(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        docs = [list("天地玄黄宇宙洪荒"), list("天地玄黄宇宙洪荒")]
        result = find_shared_sequences(docs, n=3, min_length=3)
        expected_cols = {'doc_a', 'doc_b', 'pos_a', 'pos_b', 'length',
                        'similarity', 'passage_a', 'passage_b'}
        assert expected_cols == set(result.columns)

    def test_exact_match_similarity_1(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        doc = list("天地玄黄宇宙洪荒日月盈昃")
        result = find_shared_sequences([doc, doc], n=3, min_length=5, min_similarity=0.9)
        assert len(result) > 0
        assert result.iloc[0]['similarity'] == 1.0

    def test_within_documents_false_skips_self(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        doc = list("ABCDEFABCDEF")
        result = find_shared_sequences([doc], n=3, min_length=3,
                                       min_similarity=0.8, within_documents=False)
        assert len(result) == 0

    def test_within_documents_true_finds_self_reuse(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        doc = list("ABCDEFGHIJ") + list("ABCDEFGHIJ")
        result = find_shared_sequences([doc], n=3, min_length=5,
                                       min_similarity=0.8, within_documents=True)
        assert len(result) > 0
        assert result.iloc[0]['doc_a'] == 0
        assert result.iloc[0]['doc_b'] == 0

    def test_invalid_n_raises(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        with pytest.raises(ValueError, match="n must be"):
            find_shared_sequences([list("abc")], n=0)

    def test_invalid_min_similarity_raises(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        with pytest.raises(ValueError, match="min_similarity"):
            find_shared_sequences([list("abc")], min_similarity=0.0)
        with pytest.raises(ValueError, match="min_similarity"):
            find_shared_sequences([list("abc")], min_similarity=1.5)

    def test_rejects_raw_string(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        with pytest.raises(TypeError, match="documents must be"):
            find_shared_sequences("天地玄黄")

    def test_rejects_list_of_strings(self):
        from qhchina.analytics.textreuse import find_shared_sequences
        with pytest.raises(TypeError, match="Each document must be"):
            find_shared_sequences(["天地玄黄", "宇宙洪荒"])


# Regression: a nearby second match used to swallow the first passage.
# Seeds were merged in (diagonal, pos_a) order, so seeds of the 岁大旱… passage
# were chained backwards onto the 其上多松… passage and the bogus cluster was
# discarded.
_COUNTY = "云栖镇在县北六十里四面皆山镇北有山曰青崖其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉岁大旱泉不竭乡人以为神乃立祠于泉侧"
_PROVINCE = "青崖山在府城东北其上多松其下有泉泉水清冽可以烹茶土人谓之玉泉相传岁大旱泉不竭乡人以为神立祠祀之"


@pytest.fixture(params=["cython", "python"])
def textreuse_backend(request, monkeypatch):
    """Run find_shared_sequences with the Cython extension or the Python fallback."""
    import qhchina.analytics.textreuse as tr
    if request.param == "cython":
        if not tr.CYTHON_AVAILABLE:
            pytest.skip("Cython textreuse extension not built")
    else:
        from qhchina.analytics import _textreuse_py as py
        for name in ("fingerprint_documents", "find_candidate_pairs", "merge_and_verify"):
            monkeypatch.setattr(tr, name, getattr(py, name))
    return tr.find_shared_sequences


class TestNearbyPartialMatch:

    def test_both_passages_found(self, textreuse_backend):
        result = textreuse_backend([list(_COUNTY), list(_PROVINCE)], n=4, min_length=8)
        assert set(result["passage_a"]) == {
            "其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉",
            "岁大旱泉不竭乡人以为神",
        }
        row = result.set_index("passage_a").loc["其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉"]
        assert row["passage_b"] == "其上多松其下有泉泉水清冽可以烹茶土人谓之玉泉"
        assert row["similarity"] == pytest.approx(0.9545, abs=1e-4)

    @pytest.mark.parametrize("cut", [45, 46, 50, 55, len(_COUNTY)])
    def test_truncation_does_not_lose_first_passage(self, textreuse_backend, cut):
        result = textreuse_backend([list(_COUNTY[:cut]), list(_PROVINCE)], n=4, min_length=8)
        assert "其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉" in set(result["passage_a"])

    def test_loose_threshold_reports_whole_region(self, textreuse_backend):
        result = textreuse_backend([list(_COUNTY), list(_PROVINCE)], n=4, min_length=8,
                                   min_similarity=0.5)
        assert len(result) == 1
        assert result.iloc[0]["passage_a"] == "其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉岁大旱泉不竭乡人以为神"


class TestResultOrder:
    """Results are in reading order: by document pair, then position."""

    def test_reading_order_not_similarity(self, textreuse_backend):
        result = textreuse_backend([list(_COUNTY), list(_PROVINCE)], n=4, min_length=8)
        assert list(result["passage_a"]) == [
            "其上多松其下有泉泉水清冽可以烹茶乡人谓之玉泉",  # similarity 0.95, earlier in text
            "岁大旱泉不竭乡人以为神",                      # similarity 1.0, later in text
        ]

    def test_document_pairs_then_positions(self, textreuse_backend):
        passage = "春雨落在青崖古寺的屋檐上"
        docs = [list(passage), list("他说" + passage), list("又说" + passage + "了")]
        result = textreuse_backend(docs, n=3, min_length=6)
        pairs = list(zip(result["doc_a"], result["doc_b"]))
        assert pairs == sorted(pairs)

    def test_repeated_passage_ordered_by_position(self, textreuse_backend):
        passage = "春雨落在青崖古寺的屋檐上"
        repeated = list("他说" + passage + "又说" + passage)
        result = textreuse_backend([repeated, list(passage)], n=3, min_length=6)
        assert list(result["pos_a"]) == [2, 16]


class TestPythonFallbackParity:
    """The Python fallback must give the same passages as the Cython extension."""

    @pytest.mark.parametrize("seed", range(20))
    def test_merge_and_verify_matches_cython(self, seed):
        import numpy as np
        from qhchina.analytics import _textreuse_py as py
        cy = pytest.importorskip("qhchina.analytics.cython_ext.textreuse")

        rng = np.random.default_rng(seed)
        base = rng.integers(0, 6, size=120).astype(np.int32)  # small alphabet: many repeats
        edited = list(base)
        for _ in range(12):  # random substitutions, insertions, deletions
            pos = int(rng.integers(0, len(edited)))
            op = rng.integers(0, 3)
            if op == 0:
                edited[pos] = int(rng.integers(0, 6))
            elif op == 1:
                edited.insert(pos, int(rng.integers(0, 6)))
            elif len(edited) > 1:
                del edited[pos]
        docs = [base, np.asarray(edited, dtype=np.int32)]

        n, max_gap, max_distance = 3, 4, 2
        fp = py.fingerprint_documents(docs, n)
        pairs = py.find_candidate_pairs(*fp, False)
        if (0, 1) not in pairs:
            pytest.skip("no seeds")
        sp_a, sp_b = pairs[(0, 1)]
        cy_fp = cy.fingerprint_documents(docs, n)
        cy_pairs = cy.find_candidate_pairs(*cy_fp, False)
        np.testing.assert_array_equal(cy_pairs[(0, 1)][0], sp_a)
        np.testing.assert_array_equal(cy_pairs[(0, 1)][1], sp_b)

        expected = py.merge_and_verify(sp_a, sp_b, docs[0], docs[1], n, max_gap, max_distance)
        actual = cy.merge_and_verify(sp_a, sp_b, docs[0], docs[1], n, max_gap, max_distance)
        assert actual == expected
