"""Corpus size, distribution and reproducibility guarantees."""

from collections import Counter

from ffx.corpus.generate import BENCHMARK_MIX, LEGACY_MIX, generate_corpus, select_per_mode


def test_six_per_mode_keeps_ids_and_every_condition():
    full = generate_corpus(seed=7)
    small = select_per_mode(full, 6)

    assert len(small) == 6 * len(BENCHMARK_MIX) == 84
    assert set(Counter(d.failure_mode for d in small).values()) == {6}
    by_id = {d.document.doc_id: d for d in full}
    for doc in small:  # same id, same document: stored traces stay valid
        assert doc.model_dump() == by_id[doc.document.doc_id].model_dump()
    # documents that already have eval cases are kept
    assert {"doc_002", "doc_005", "doc_009"} <= {d.document.doc_id for d in small}


def test_default_selection_keeps_twelve_clean_controls():
    from ffx.models import FailureMode

    small = select_per_mode(generate_corpus(seed=7), 6, clean=12)
    counts = Counter(d.failure_mode for d in small)
    assert len(small) == 90
    assert counts[FailureMode.CLEAN] == 12
    assert all(n == 6 for mode, n in counts.items() if mode != FailureMode.CLEAN)


def test_answer_keys_follow_the_shared_peril_taxonomy():
    # The prompt and the answer keys must use one definition of each peril.
    from ffx.models import PERIL_CATEGORIES

    for d in generate_corpus(seed=7):
        key = d.answer_key
        if key.doc_type.value == "claim_notice":
            assert key.claim_category in PERIL_CATEGORIES[key.peril], d.document.doc_id


def test_per_mode_zero_keeps_everything():
    full = generate_corpus(seed=7)
    assert select_per_mode(full, 0) == full


def test_default_corpus_has_expected_220_document_mix():
    docs = generate_corpus(seed=7)

    assert len(docs) == 220
    assert Counter(d.failure_mode for d in docs) == Counter(BENCHMARK_MIX)
    assert len({d.document.doc_id for d in docs}) == 220
    assert docs[0].document.doc_id == "doc_001"
    assert docs[-1].document.doc_id == "doc_220"


def test_original_50_document_prefix_remains_semantically_stable():
    expanded = generate_corpus(seed=7)[:50]
    legacy = generate_corpus(seed=7, mix=LEGACY_MIX)

    for new, old in zip(expanded, legacy):
        assert new.document.doc_id == old.document.doc_id
        assert new.document.source_text == old.document.source_text
        assert new.document.channel == old.document.channel
        assert new.failure_mode == old.failure_mode
        assert new.answer_key == old.answer_key


def test_generation_is_fully_reproducible_for_a_seed():
    first = generate_corpus(seed=19)
    second = generate_corpus(seed=19)

    assert [d.model_dump(mode="json") for d in first] == [d.model_dump(mode="json") for d in second]
