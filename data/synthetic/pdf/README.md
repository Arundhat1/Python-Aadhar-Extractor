# Synthetic PDF Fixtures (`data/synthetic/pdf/`)

Deterministic, strictly synthetic single-page, multi-page, mixed, encrypted, corrupt, and zero-page PDF fixtures.
Generated via `scripts/generate_pdf_fixtures.py` using fictional values and existing synthetic PNGs only.

| Fixture | Kind | Expected Route / Result |
|---|---|---|
| `pdf_text_aadhaar.pdf` | `text_layer` | HTTP 200 / `pdf_text` |
| `pdf_text_pan.pdf` | `text_layer` | HTTP 200 / `pdf_text` |
| `pdf_text_resume.pdf` | `text_layer` | HTTP 200 / `pdf_text` |
| `pdf_image_aadhaar.pdf` | `image_only` | HTTP 200 / `pdf_image` |
| `pdf_image_pan.pdf` | `image_only` | HTTP 200 / `pdf_image` |
| `pdf_image_resume.pdf` | `image_only` | HTTP 200 / `pdf_image` |
| `pdf_multipage_aadhaar.pdf` | `text_layer_multipage` | HTTP 200 / `pdf_text` |
| `pdf_mixed_text_and_image.pdf` | `mixed_text_and_image` | HTTP 200 / `pdf_image` |
| `pdf_encrypted.pdf` | `encrypted_reject` | HTTP 422 / `invalid_pdf` |
| `pdf_corrupt.pdf` | `corrupt_reject` | HTTP 422 / `invalid_pdf` |
| `pdf_zeropage.pdf` | `zeropage_reject` | HTTP 422 / `invalid_pdf` |
