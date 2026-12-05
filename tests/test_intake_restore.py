"""doc_004: intake dropped the subject line naming the claimant, and extraction wrote the
word "empty" into the fields it could not fill."""

from ffx.models import ClaimFields
from ffx.pipeline.steps import restore_dropped_lines

SOURCE = "Subject: New claim - Aisha Whitfield\n\nDear Claims Team,\n\nI am writing to report a loss. I would like to cl"


def test_dropped_subject_line_comes_back():
    assert "Aisha Whitfield" in restore_dropped_lines(SOURCE, "I am writing to report a loss.")


def test_dropped_signature_comes_back():
    source = "To whom it may concern,\n\nA customer slipped.\n\nMarcus Sharma"
    assert restore_dropped_lines(source, "A customer slipped.").endswith("Marcus Sharma")


def test_nothing_is_duplicated():
    assert restore_dropped_lines(SOURCE, SOURCE) == SOURCE


def test_literal_empty_is_blank():
    assert ClaimFields(claimant_name="empty").claimant_name == ""
