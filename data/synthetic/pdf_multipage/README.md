# Multi-Page Synthetic PDF Fixtures (`data/synthetic/pdf_multipage/`)

Frozen Prompt 21 deterministic synthetic fixtures covering 2-page/3-page Resumes, distributed fields, duplicate/conflicting fields across pages, 2-page Aadhaar & PAN (page 1 only), blank page, deterministic page-2 render failure (`MediaBox [0 0 0 0]`), and irrelevant-text appendix page.

Generated once via `scripts/generate_multipage_pdf_fixtures.py` and frozen with `CHECKSUMS.sha256` before evaluation.

| Fixture | Scenario | Expected Type | Pages (Processed/Total) |
|---|---|---|---|
| `mp_resume_2page.pdf` | `two_page_resume` | `resume` | 2/2 |
| `mp_resume_3page.pdf` | `three_page_resume` | `resume` | 3/3 |
| `mp_resume_distributed.pdf` | `resume_fields_distributed_across_pages` | `resume` | 3/3 |
| `mp_resume_conflict.pdf` | `resume_repeated_and_conflicting_fields` | `resume` | 2/2 |
| `mp_aadhaar_2page.pdf` | `two_page_aadhaar_page1_only` | `aadhaar` | 1/2 |
| `mp_pan_2page.pdf` | `two_page_pan_page1_only` | `pan` | 1/2 |
| `mp_resume_with_empty_page.pdf` | `multipage_resume_with_empty_page` | `resume` | 2/3 |
| `mp_resume_with_page2_render_failure.pdf` | `multipage_resume_with_page2_render_failure` | `resume` | 2/3 |
| `mp_resume_with_irrelevant_page.pdf` | `multipage_resume_with_irrelevant_text_page` | `resume` | 2/2 |
