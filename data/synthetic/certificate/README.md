# Synthetic Certificate PDF Fixtures (`data/synthetic/certificate/`)

Frozen Prompt 22 synthetic certificate fixtures covering educational degrees, diploma/marksheets, professional course certificates, with/without department, with/without serial numbers, text-layer PDFs, image-only OCR PDFs, and date/signatory guardrails.

Generated via `scripts/generate_certificate_fixtures.py` and frozen in `CHECKSUMS.sha256` before evaluation.

| Fixture | Kind | Format |
|---|---|---|
| `cert_degree_text.pdf` | `educational_degree` | `pdf_text` |
| `cert_diploma_text.pdf` | `diploma_marksheet` | `pdf_text` |
| `cert_course_text.pdf` | `professional_course` | `pdf_text` |
| `cert_degree_image.pdf` | `educational_degree_ocr` | `pdf_image` |
| `cert_course_image.pdf` | `professional_course_ocr` | `pdf_image` |
| `cert_guardrail_unlabelled_date.pdf` | `date_and_signatory_guardrail` | `pdf_text` |
