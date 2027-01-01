"""Severity and routing must follow the amount bands stated in the classification prompt.

Motivated by doc_002: a $9,800 claim classified "low" / fast_track with the rationale
"under 5,000". A one-band miss used to be a warning, which left classification above the
failure threshold, so the diagnosis called the step healthy.
"""

import pytest

from ffx.analyzer.diagnose import Analyzer
from ffx.analyzer.signals import classification_signals, expected_severity
from ffx.analyzer.truth import label
from ffx.models import AnswerKey, FailureCategory, StepName
from ffx.tracing.span import SignalSeverity
from ffx.tracing.store import TraceStore

from tests.test_diagnose import GOOD_FIELDS, build_trace


@pytest.mark.parametrize(
    "amount, band",
    [
        ("4999.99", "low"),
        ("5000.00", "medium"),
        ("24999.99", "medium"),
        ("25000.00", "high"),
        ("99999.99", "high"),
        ("100000.00", "critical"),
        ("$9,800.00", "medium"),
    ],
)
def test_band_edges_match_the_corpus(amount, band):
    # Same edges as ClaimFacts.severity in ffx/corpus/failure_modes.py.
    assert expected_severity(amount) == band


@pytest.mark.parametrize("amount", ["", "not stated", None])
def test_missing_or_unparseable_amount_has_no_band(amount):
    assert expected_severity(amount) is None


def _signal(trace, name):
    span = trace.span(StepName.CLASSIFICATION)
    return next((s for s in classification_signals(span) if s.name == name), None)


def test_one_band_miss_is_critical():
    # 4,500 is low; "medium" is one band off.
    sig = _signal(build_trace(severity="medium", routing="standard"), "severity_consistency")
    assert not sig.passed
    assert sig.severity == SignalSeverity.CRITICAL
    assert sig.proposed_correction == {"severity": "low"}


def test_no_severity_signal_without_an_amount():
    trace = build_trace(fields={"reported_amount": ""})
    assert _signal(trace, "severity_consistency") is None


def test_fast_track_is_judged_against_the_amount_not_the_steps_own_severity():
    # The doc_002 shape: wrong severity, and routing that follows the wrong severity.
    trace = build_trace(fields={"reported_amount": "9800.00"}, severity="low", routing="fast_track")
    sig = _signal(trace, "routing_consistency")
    assert not sig.passed
    assert sig.proposed_correction == {"routing_queue": "standard"}


def test_fast_track_for_a_low_amount_still_passes():
    assert _signal(build_trace(), "routing_consistency").passed


def test_severity_miss_is_diagnosed_as_misclassification(tmp_path):
    analyzer = Analyzer(TraceStore(db_path=tmp_path / "t.db", trace_dir=tmp_path / "traces"), runner=None, judge=None)
    d = analyzer.analyze(build_trace(severity="medium", routing="standard"))
    assert d.is_failure, d.explanation
    assert d.root_step == StepName.CLASSIFICATION
    assert d.category == FailureCategory.MISCLASSIFICATION


def _key(**kw) -> AnswerKey:
    return AnswerKey(**{**GOOD_FIELDS, "claim_category": "property", "severity": "low", "routing_queue": "fast_track", **kw})


def test_truth_counts_a_wrong_severity_as_a_classification_failure():
    t = label(build_trace(severity="medium", routing="standard"), _key())
    assert t.is_failure
    assert t.root_step == StepName.CLASSIFICATION
    assert StepName.CLASSIFICATION in t.failed_steps


def test_truth_does_not_blame_classification_for_extractions_wrong_amount():
    # Extraction got the amount wrong; a severity that follows it is propagation.
    trace = build_trace(fields={"reported_amount": "45000.00"}, severity="high", routing="complex")
    t = label(trace, _key())
    assert t.root_step == StepName.EXTRACTION
    assert StepName.CLASSIFICATION not in t.failed_steps


def test_prompt_carries_the_code_computed_band():
    from ffx.models import ClaimFields, DocType
    from ffx.pipeline.steps import ClassificationInput, classification_prompt

    with_amount = classification_prompt(
        ClassificationInput(doc_type=DocType.CLAIM_NOTICE, fields=ClaimFields(reported_amount="9800.00"))
    )
    assert "severity: medium." in with_amount
    without = classification_prompt(ClassificationInput(doc_type=DocType.CLAIM_NOTICE, fields=ClaimFields()))
    assert "no amount was extracted" in without


def test_clean_trace_is_still_clean_for_truth():
    assert not label(build_trace(), _key()).is_failure


def test_truth_labels_summary_only_hallucination():
    trace = build_trace(summary_body="Maria Okafor reports a fire on 2024-03-14 under policy POL-44821, claiming $4,500.00. Reference POL-99999.")
    truth = label(trace, _key())
    assert truth.root_step == StepName.SUMMARIZATION
    assert truth.category == FailureCategory.SUMMARY_HALLUCINATION
    assert StepName.SUMMARIZATION in truth.failed_steps


def test_truth_labels_summary_only_omission():
    trace = build_trace(summary_body="Maria Okafor reports a fire on 2024-03-14, claiming $4,500.00.")
    truth = label(trace, _key())
    assert truth.root_step == StepName.SUMMARIZATION
    assert truth.category == FailureCategory.CONTEXT_LOSS


def test_truth_does_not_count_propagated_wrong_policy_as_summary_failure():
    trace = build_trace(fields={"policy_number": "POL-99999"})
    truth = label(trace, _key())
    assert truth.root_step == StepName.EXTRACTION
    assert StepName.SUMMARIZATION not in truth.failed_steps
