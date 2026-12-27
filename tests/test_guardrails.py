from app.platform.guardrails import redact_pii


def test_redacts_aadhaar_and_phone_written_with_devanagari_digits() -> None:
    text = "मेरा आधार १२३४ ५६७८ ९०१२, फोन ९८७६५४३२१० और OTP १२३४"

    redacted = redact_pii(text)

    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "OTP १२३४" in redacted


def test_redacts_ascii_pan_and_email_inside_hindi_text() -> None:
    text = "पैन ABCDE1234F और ईमेल user@example.com कृपया सुरक्षित रखें"

    redacted = redact_pii(text)

    assert "[REDACTED_PAN]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
