"""A model that loops until Ollama aborts it is a model failure, not an infrastructure one.

Motivated by doc_011 and doc_020 (verbose_padding, ~18,800 characters): the prompt
overflowed the 4,096-token context window, the model started repeating itself, and
Ollama returned HTTP 500 "token repeat limit reached". That used to be filed as an
infrastructure error, which hid the planted intake / context_loss failure.
"""

from ffx.analyzer.diagnose import Analyzer
from ffx.analyzer.signals import prompt_overflowed, schema_signal
from ffx.models import FailureCategory, StepName
from ffx.tracing.span import SpanError, SpanStatus, is_infrastructure_error, is_model_abort
from ffx.tracing.store import TraceStore

from tests.test_diagnose import build_trace

REPEAT = SpanError(
    type="LLMTransportError",
    message='ollama returned 500: {"error":"prediction aborted, token repeat limit reached"}',
)
OUTAGE = SpanError(type="LLMTransportError", message="Ollama unreachable at http://127.0.0.1:11434")


def _abort_intake(*, long_prompt: bool):
    """A trace whose intake was aborted, like doc_011: no output, no _meta, 0 tokens."""
    trace = build_trace()
    trace.spans = trace.spans[:1]
    span = trace.spans[0]
    span.status = SpanStatus.ERROR
    span.error = REPEAT
    span.output_payload = None
    span.tokens_in = span.tokens_out = 0
    span.self_confidence = None
    span.input_payload.pop("_meta", None)
    span.prompt = "x" * (20_662 if long_prompt else 2_000)
    return trace


def test_repeat_limit_is_a_model_abort_not_infrastructure():
    assert is_model_abort(REPEAT)
    assert not is_infrastructure_error(REPEAT)


def test_real_outage_is_still_infrastructure():
    assert is_infrastructure_error(OUTAGE)
    assert not is_model_abort(OUTAGE)


def test_errored_span_without_meta_still_detects_overflow():
    assert prompt_overflowed(_abort_intake(long_prompt=True).spans[0])
    assert not prompt_overflowed(_abort_intake(long_prompt=False).spans[0])


def test_abort_signal_is_a_critical_model_failure():
    sig = schema_signal(_abort_intake(long_prompt=True).spans[0])
    assert sig.name == "degenerate_output"
    assert not sig.passed
    assert sig.implicates == FailureCategory.PROMPT_FAILURE


def _analyzer(tmp_path):
    return Analyzer(TraceStore(db_path=tmp_path / "t.db", trace_dir=tmp_path / "traces"), runner=None, judge=None)


def test_abort_on_overflowed_prompt_is_intake_context_loss(tmp_path):
    d = _analyzer(tmp_path).analyze(_abort_intake(long_prompt=True))
    assert d.is_failure
    assert d.root_step == StepName.INTAKE
    assert d.category == FailureCategory.CONTEXT_LOSS


def test_abort_without_overflow_is_prompt_failure(tmp_path):
    d = _analyzer(tmp_path).analyze(_abort_intake(long_prompt=False))
    assert d.root_step == StepName.INTAKE
    assert d.category == FailureCategory.PROMPT_FAILURE
