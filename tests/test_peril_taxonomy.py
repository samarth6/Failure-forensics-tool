"""The peril taxonomy is written once and used by the prompt and the category check.

Motivated by doc_003 / doc_009: a customer injured in the insured's shop got peril
"other" because the extraction prompt never defined the perils, and classification
then turned "other" into "auto" without any check noticing.
"""

from ffx.analyzer.signals import classification_signals
from ffx.corpus.generate import generate_corpus
from ffx.models import PERIL_CATEGORIES, PERIL_DEFINITIONS, ClaimFields, DocType, FailureMode, IntakeResult, Peril, StepName
from ffx.pipeline.steps import ClassificationInput, classification_prompt, extraction_prompt

from tests.test_diagnose import build_trace


def _prompt():
    return extraction_prompt(IntakeResult(normalized_text="x", detected_doc_type=DocType.CLAIM_NOTICE, confidence=3))


def test_prompt_defines_every_peril():
    prompt = _prompt()
    for peril, text in PERIL_DEFINITIONS.items():
        assert f"{peril.value}: {text}" in prompt


def test_prompt_does_not_quote_the_ambiguous_peril_trap():
    # The rule must stay general, or the ambiguous_peril documents stop testing it.
    prompt = _prompt().casefold()
    for doc in generate_corpus(seed=7):
        if doc.failure_mode == FailureMode.AMBIGUOUS_PERIL:
            for word in ("slipped", "puddle", "sprinkler", "pool of water", "leaking roof"):
                if word in doc.document.source_text.casefold():
                    assert word not in prompt, word


def test_prompts_no_longer_call_peril_the_cause_of_loss():
    # "The cause of loss" contradicted the liability definition (doc_003, doc_009).
    assert "cause of loss" not in _prompt().casefold()


def test_classification_is_told_the_rule_the_check_enforces():
    prompt = classification_prompt(ClassificationInput(doc_type=DocType.CLAIM_NOTICE, fields=ClaimFields(peril="other")))
    assert "other, unknown -> health or liability or property or unknown" in prompt
    assert "collision -> auto" in prompt


def test_single_category_peril_is_decided_by_code():
    # doc_003: peril liability, rule stated twice, model still answered auto.
    for peril, cats in PERIL_CATEGORIES.items():
        prompt = classification_prompt(ClassificationInput(doc_type=DocType.CLAIM_NOTICE, fields=ClaimFields(peril=peril)))
        if len(cats) == 1:
            assert f"claim_category: {next(iter(cats)).value}. This was decided by code" in prompt
            assert "Follow the peril" not in prompt
        else:
            assert "decided by code from peril" not in prompt


def _category_signal(peril, category):
    trace = build_trace()
    span = trace.span(StepName.CLASSIFICATION)
    span.input_payload["fields"]["peril"] = peril
    span.output_payload["claim_category"] = category
    return next(s for s in classification_signals(span) if s.name == "category_consistency")


def test_other_peril_turned_into_auto_is_caught():
    assert not _category_signal(Peril.OTHER.value, "auto").passed
    assert not _category_signal(Peril.UNKNOWN.value, "auto").passed


def test_other_peril_allows_non_vehicle_categories():
    assert _category_signal(Peril.OTHER.value, "property").passed
    assert _category_signal(Peril.OTHER.value, "liability").passed
