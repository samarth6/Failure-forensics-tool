"""The non_english quality flag must be backed by a real non-English sentence.

Motivated by doc_002: an all-English email signed "Samuel Kowalski" with a dd/mm/yyyy
date was flagged non_english. The check is informational (weight 0): it measures how
often the model mis-flags without ever turning a healthy step red.
"""

from ffx.analyzer.diagnose import Analyzer, local_quality
from ffx.analyzer.signals import foreign_language_evidence, intake_signals, non_english_flag_signal
from ffx.models import StepName
from ffx.pipeline.steps import intake_prompt
from ffx.models import Channel, RawDocument
from ffx.tracing.span import SignalSeverity
from ffx.tracing.store import TraceStore

from tests.test_diagnose import build_trace

ENGLISH_WITH_FOREIGN_NAME = (
    "Dear Claims Team,\nOn 21/10/2024 the insured vehicle collided with a van at 41 Orchard "
    "Close, Norwich. My policy number is POL-41994 and I am claiming $9,800.00.\n\n"
    "Thanks,\nSamuel Kowalski"
)
SPANISH_FRAGMENT = (
    "Subject: Claim CLM-11728\n\nHello, I am writing partly in Spanish, sorry.\n\n"
    "Me llamo Ana Garcia. Mi numero de poliza es POL-41994. El 3 de marzo de 2024 tuvimos "
    "un siniestro en 12 High Street: a pipe burst. Reclamo 4.500,00 dolares por los danos.\n\n"
    "Thank you.\n"
)


def test_foreign_name_and_date_format_are_not_evidence():
    language, _ = foreign_language_evidence(ENGLISH_WITH_FOREIGN_NAME)
    assert language is None


def test_spanish_sentence_is_evidence():
    language, words = foreign_language_evidence(SPANISH_FRAGMENT)
    assert language == "Spanish"
    assert len(words) >= 3


def test_false_non_english_flag_is_reported():
    sig = non_english_flag_signal(ENGLISH_WITH_FOREIGN_NAME, ["non_english"])
    assert sig is not None and not sig.passed
    assert "no sentence in another language" in sig.detail


def test_justified_flag_passes():
    sig = non_english_flag_signal(SPANISH_FRAGMENT, ["non_english"])
    assert sig is not None and sig.passed


def test_missed_flag_is_reported():
    sig = non_english_flag_signal(SPANISH_FRAGMENT, [])
    assert sig is not None and not sig.passed
    assert "not flagged" in sig.detail


def test_no_flag_and_english_text_emits_nothing():
    assert non_english_flag_signal(ENGLISH_WITH_FOREIGN_NAME, []) is None
    assert non_english_flag_signal(ENGLISH_WITH_FOREIGN_NAME, ["ocr_noise"]) is None


def test_signal_is_informational_only():
    sig = non_english_flag_signal(ENGLISH_WITH_FOREIGN_NAME, ["non_english"])
    assert sig.weight == 0
    assert sig.severity == SignalSeverity.INFO
    assert sig.implicates is None


def test_false_flag_does_not_change_quality_or_diagnosis(tmp_path):
    clean = build_trace()
    flagged = build_trace()
    flagged.spans[0].output_payload["quality_flags"] = ["non_english"]

    clean_signals = intake_signals(clean.span(StepName.INTAKE))
    flagged_signals = intake_signals(flagged.span(StepName.INTAKE))
    assert any(s.name == "non_english_flag" and not s.passed for s in flagged_signals)
    assert local_quality(flagged_signals) == local_quality(clean_signals)

    store = TraceStore(db_path=tmp_path / "t.db", trace_dir=tmp_path / "traces")
    analyzer = Analyzer(store, runner=None, judge=None)
    a, b = analyzer.analyze(flagged), analyzer.analyze(clean)
    assert (a.root_step, a.category) == (b.root_step, b.category)


def test_prompt_defines_non_english_and_excludes_names():
    doc = RawDocument(doc_id="d", source_text="x", channel=Channel.EMAIL, received_at="2025-01-01T00:00:00Z")
    prompt = intake_prompt(doc)
    assert "non_english: at least one whole sentence" in prompt
    assert "Names of people or places from other countries" in prompt
