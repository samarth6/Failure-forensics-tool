"""The four pipeline steps: Intake -> Extraction -> Classification -> Summarization.

Each step is declared, not hand-wired: an input model, a prompt builder, an output model
and a token budget. One generic executor (:mod:`ffx.pipeline.runner`) runs any of them
under tracing. That separation is what lets the counterfactual analyzer re-run *any*
downstream step from a spliced input without special cases.

Information flow is deliberately narrow. Classification sees extracted fields, not the
raw document; summarization sees fields and classification, not the document. So if a
fact is wrong at the end, it was wrong in a structured payload somewhere upstream - which
is exactly what makes the backward walk able to locate it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, Field

from ffx.analyzer.signals import expected_severity
from ffx.llm.schema import describe, strict_schema
from ffx.models import (
    PERIL_CATEGORIES,
    PERIL_DEFINITIONS,
    ClaimFields,
    ClassificationResult,
    DocType,
    ExtractionResult,
    IntakeResult,
    QualityFlag,
    RawDocument,
    StepName,
    SummaryResult,
)

SYSTEM_PROMPT = (
    "You are one step in an automated insurance claims processing pipeline. "
    "Follow the instructions exactly and respond with JSON only."
)




class ClassificationInput(BaseModel):
    doc_type: DocType
    quality_flags: list[QualityFlag] = Field(default_factory=list)
    fields: ClaimFields


class SummarizationInput(BaseModel):
    fields: ClaimFields
    missing_fields: list[str] = Field(default_factory=list)
    classification: ClassificationResult




def intake_prompt(doc: RawDocument) -> str:
    return (
        "TASK: You are the INTAKE step. Prepare the document below for data extraction.\n"
        "1. normalized_text: rewrite the document with obvious OCR errors fixed and legal "
        "boilerplate or email disclaimers removed. Keep EVERY claim-relevant sentence, "
        "including names, policy numbers, reference numbers, dates, amounts, addresses and "
        "the description of what happened. Do not summarise or invent anything.\n"
        "   Keep the subject line and the sign-off (the name under 'Kind regards' or similar): "
        "they are often the only place the claimant's name appears. They are not boilerplate.\n"
        "2. detected_doc_type: claim_notice if someone is reporting an insurance loss, "
        "otherwise the closest other type, or unknown.\n"
        "3. quality_flags: only flag a problem you can point to in the text; otherwise leave "
        "the list empty.\n"
        "   ocr_noise: garbled characters or broken words from scanning.\n"
        "   truncated: the document stops mid-sentence or is visibly cut off.\n"
        "   multi_document: more than one claim or letter in the same document.\n"
        "   non_english: at least one whole sentence written in a language other than English. "
        "Names of people or places from other countries, and date or currency formats, are "
        "NOT a reason to use this flag.\n"
        "   very_short: too little text to identify the claim.\n"
        "   verbose: long padding or unrelated text around the claim.\n"
        "4. confidence: 1-5.\n\n"
        f"OUTPUT FIELDS:\n{describe(strict_schema(IntakeResult))}\n\n"
        f"DOCUMENT (received via {doc.channel.value}):\n<<<\n{doc.source_text}\n>>>\n"
    )


def restore_dropped_lines(source: str, normalized: str) -> str:
    """Copy back the subject line and the signature if intake dropped them."""
    # doc_004, doc_012: the prompt says to keep both, and llama3.2:3b dropped the only
    # line naming the claimant.
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    if not lines:
        return normalized
    if lines[0].startswith("Subject:") and lines[0] not in normalized:
        normalized = f"{lines[0]}\n{normalized}"
    # A short last line is a signature; a long one is body text (a cut-off paragraph).
    if len(lines[-1].split()) <= 4 and lines[-1] not in normalized:
        normalized = f"{normalized}\n{lines[-1]}"
    return normalized


def _peril_rule() -> str:
    """The peril definitions from the shared taxonomy, worded neutrally: no example is
    taken from the corpus, so the ambiguous_peril documents still test the rule."""
    lines = "".join(f"  {peril.value}: {text}.\n" for peril, text in PERIL_DEFINITIONS.items())
    return (
        "- peril: choose the one definition below that matches. If more than one seems to "
        "fit, decide by who is claiming: a claim by someone other than the insured is "
        "liability.\n" + lines
    )


def extraction_prompt(intake: IntakeResult) -> str:
    return (
        "TASK: You are the EXTRACTION step. Extract the insurance claim fields from the "
        "document below.\n"
        "Rules:\n"
        "- Use an empty string for any field the document does not state. Never guess.\n"
        "- policy_number is the policy covering THIS loss.\n"
        "- date_of_loss is when the loss happened, formatted YYYY-MM-DD.\n"
        "- reported_amount is the amount being claimed, digits only with two decimals, e.g. 4500.00.\n"
        # doc_003, doc_009: a customer injured in the insured's shop was given peril
        # "other" - the prompt named the perils but never said what they mean.
        f"{_peril_rule()}"
        "- For every field you fill in, add an evidence entry with the same value and a "
        "source_quote copied EXACTLY, character for character, from the document.\n"
        "- List any field you could not find in missing_fields.\n\n"
        f"OUTPUT FIELDS:\n{describe(strict_schema(ExtractionResult))}\n\n"
        f"DOCUMENT:\n<<<\n{intake.normalized_text}\n>>>\n"
    )


def _category_rule() -> str:
    """peril -> allowed claim_category, grouped, from the shared taxonomy."""
    groups: dict[frozenset, list[str]] = {}
    for peril, cats in PERIL_CATEGORIES.items():
        groups.setdefault(frozenset(c.value for c in cats), []).append(peril.value)
    rules = "; ".join(f"{', '.join(perils)} -> {' or '.join(sorted(cats))}" for cats, perils in groups.items())
    return f"   Follow the peril: {rules}.\n"


def classification_prompt(inp: ClassificationInput) -> str:
    # The severity band is a pure number comparison, so code does it. llama3.2:3b got
    # 4 of 10 amounts wrong at the band edges however the rule was worded (doc_002:
    # 9,800 -> "low, under 5,000"). The same rule is the severity_consistency check.
    band = expected_severity(inp.fields.reported_amount or "")
    if band:
        severity_rule = (
            f"severity: {band}. This was computed by code from reported_amount "
            f"({inp.fields.reported_amount}) using the bands low below 5,000; medium 5,000 to "
            "below 25,000; high 25,000 to below 100,000; critical 100,000 or more. Use it as given.\n"
        )
    else:
        severity_rule = (
            "severity: no amount was extracted, so judge it from the description: low for "
            "minor losses, medium for typical ones, high or critical for major damage or injury.\n"
        )
    # doc_003: peril "liability" was classified auto although the prompt said
    # "liability -> liability". Where the peril allows one category it is a lookup, so
    # code does it, like the severity band. Same table as the category_consistency check.
    allowed = PERIL_CATEGORIES.get(inp.fields.peril, set())
    if len(allowed) == 1:
        (category,) = allowed
        category_rule = (
            f"claim_category: {category.value}. This was decided by code from peril "
            f"({inp.fields.peril.value}). Use it as given.\n"
        )
    else:
        category_rule = (
            "claim_category: auto for vehicle damage; property for damage to buildings or "
            "belongings; liability when a third party was injured or suffered loss and is "
            "claiming against the insured; health for medical treatment; unknown if this is "
            "not an insurance claim.\n"
            # doc_001, doc_005: peril "theft" was classified auto although nothing in the
            # input mentions a vehicle.
            f"{_category_rule()}"
        )
    return (
        "TASK: You are the CLASSIFICATION step. Decide how this claim should be handled, "
        "using ONLY the extracted data below.\n"
        f"{category_rule}"
        f"{severity_rule}"
        "routing_queue: fast_track only for low severity with complete information; standard "
        "for medium severity; complex for high or critical severity; siu_referral if the "
        "information is inconsistent or suspicious.\n\n"
        f"OUTPUT FIELDS:\n{describe(strict_schema(ClassificationResult))}\n\n"
        f"EXTRACTED DATA:\n{inp.model_dump_json(indent=2)}\n"
    )


def summarization_prompt(inp: SummarizationInput) -> str:
    return (
        "TASK: You are the SUMMARIZATION step. Write a brief for the claims adjuster using "
        "ONLY the data below. Do not add facts that are not present. Mention the claimant, "
        "policy number, date of loss, amount and cause where known. Put anything missing "
        "into open_questions.\n\n"
        f"OUTPUT FIELDS:\n{describe(strict_schema(SummaryResult))}\n\n"
        f"CLAIM DATA:\n{inp.model_dump_json(indent=2)}\n"
    )


# --------------------------------------------------------------------------
# Step registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StepSpec:
    name: StepName
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    build_prompt: Callable[[BaseModel], str]
    max_tokens: int

    @property
    def schema(self) -> dict:
        return strict_schema(self.output_model)


STEPS: dict[StepName, StepSpec] = {
    StepName.INTAKE: StepSpec(StepName.INTAKE, RawDocument, IntakeResult, intake_prompt, 1400),
    StepName.EXTRACTION: StepSpec(StepName.EXTRACTION, IntakeResult, ExtractionResult, extraction_prompt, 1000),
    StepName.CLASSIFICATION: StepSpec(
        StepName.CLASSIFICATION, ClassificationInput, ClassificationResult, classification_prompt, 300
    ),
    StepName.SUMMARIZATION: StepSpec(
        StepName.SUMMARIZATION, SummarizationInput, SummaryResult, summarization_prompt, 700
    ),
}


def build_input(step: StepName, doc: RawDocument, outputs: dict[StepName, BaseModel]) -> BaseModel:
    """Assemble a step's input from the document and upstream outputs."""
    if step == StepName.INTAKE:
        return doc
    if step == StepName.EXTRACTION:
        return outputs[StepName.INTAKE]
    if step == StepName.CLASSIFICATION:
        intake: IntakeResult = outputs[StepName.INTAKE]  # type: ignore[assignment]
        extraction: ExtractionResult = outputs[StepName.EXTRACTION]  # type: ignore[assignment]
        return ClassificationInput(
            doc_type=intake.detected_doc_type,
            quality_flags=intake.quality_flags,
            fields=extraction.fields,
        )
    if step == StepName.SUMMARIZATION:
        extraction = outputs[StepName.EXTRACTION]  # type: ignore[assignment]
        return SummarizationInput(
            fields=extraction.fields,  # type: ignore[attr-defined]
            missing_fields=extraction.missing_fields,  # type: ignore[attr-defined]
            classification=outputs[StepName.CLASSIFICATION],  # type: ignore[arg-type]
        )
    raise ValueError(step)


def pipeline_version() -> str:
    """Fingerprint of every prompt template and schema.

    Stored on each trace so eval regression runs can tell whether a pass/fail change came
    from a prompt edit or from something else.
    """
    probe_doc = RawDocument(doc_id="probe", source_text="{DOC}")
    probe_intake = IntakeResult(normalized_text="{DOC}", detected_doc_type=DocType.UNKNOWN, confidence=3)
    probe_fields = ClaimFields()
    probe_cls = ClassificationResult(
        claim_category="unknown", severity="low", routing_queue="standard", confidence=3
    )
    material = "|".join(
        [
            SYSTEM_PROMPT,
            intake_prompt(probe_doc),
            extraction_prompt(probe_intake),
            classification_prompt(ClassificationInput(doc_type=DocType.UNKNOWN, fields=probe_fields)),
            # The prompt has a second branch when an amount is present, and a third when the
            # peril fixes the category; fingerprint them too.
            classification_prompt(
                ClassificationInput(
                    doc_type=DocType.UNKNOWN, fields=ClaimFields(reported_amount="1000.00", peril="liability")
                )
            ),
            summarization_prompt(SummarizationInput(fields=probe_fields, classification=probe_cls)),
            *[str(spec.max_tokens) for spec in STEPS.values()],
        ]
    )
    return "pv_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:10]
