from app.rag import sparse


def test_hangul_runs_become_bigrams():
    assert sparse.tokenize("보안정책을") == ["보안", "안정", "정책", "책을"]


def test_single_hangul_character_is_kept():
    assert sparse.tokenize("년") == ["년"]


def test_numbers_and_latin_words_stay_whole():
    tokens = sparse.tokenize("2026년 예산 1,000억 원, ISO27001 v2.1 대응 15.3%")

    assert "2026" in tokens
    assert "1000" in tokens
    assert "iso27001" in tokens
    assert "v2.1" in tokens
    assert "15.3" in tokens


def test_full_width_characters_are_normalized():
    assert sparse.tokenize("ＡＢＣ") == ["abc"]


def test_term_id_is_stable_uint32():
    first = sparse.termId("정책")

    assert first == sparse.termId("정책")
    assert 0 <= first < 2**32
    assert first != sparse.termId("예산")


def test_document_vector_has_unique_sorted_positive_weights():
    indices, values = sparse.documentVector("정책 정책 정책 예산")

    assert indices == sorted(set(indices))
    assert len(indices) == len(values)
    assert all(value > 0 for value in values)

    weights = dict(zip(indices, values, strict=True))
    assert weights[sparse.termId("정책")] > weights[sparse.termId("예산")]


def test_empty_text_gives_empty_vector():
    assert sparse.documentVector("  ...  ") == ([], [])


def test_query_vector_uses_unit_weights_once_per_term():
    indices, values = sparse.queryVector("정책 정책 예산")

    assert len(indices) == 2
    assert values == [1.0, 1.0]


def test_html_table_markup_is_not_tokenized():
    tokens = sparse.tokenize(
        "<table><tr><td>ECDH &amp; ECDSA<br/>P-256</td></tr></table>"
    )

    assert tokens == ["ecdh", "ecdsa", "p-256"]


def test_plain_text_keeps_comparison_signs():
    assert (
        sparse.plainText("평균 < 300 ms (P95 ≤ 300 ms)")
        == "평균 < 300 ms (P95 ≤ 300 ms)"
    )
