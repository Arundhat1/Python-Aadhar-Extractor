# Synthetic Indian Passport Fixtures (`data/synthetic/passport/`)

Frozen Prompt 23 synthetic Indian Passport fixtures with independently computed ICAO 9303 TD3 check digits, image-only OCR PDF, missing MRZ, expired passport, corrupted check-digit MRZ, and explicit VIZ issue/place/address metadata.

Generated once via `scripts/generate_passport_fixtures.py` and frozen in `CHECKSUMS.sha256` before evaluation.

| Fixture | Kind | Format |
|---|---|---|
| `passport_valid_mrz_text.pdf` | `valid_mrz_text` | `pdf_text` |
| `passport_valid_mrz_image.pdf` | `valid_mrz_image_ocr` | `pdf_image` |
| `passport_no_mrz_text.pdf` | `visual_only_no_mrz` | `pdf_text` |
| `passport_expired_text.pdf` | `expired_passport_valid_mrz` | `pdf_text` |
| `passport_invalid_mrz_check_text.pdf` | `invalid_mrz_check_digit` | `pdf_text` |
| `passport_issue_place_address_text.pdf` | `issue_place_multiline_address` | `pdf_text` |
