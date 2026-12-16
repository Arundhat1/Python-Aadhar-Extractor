# Synthetic Image-Only Passport MRZ Scan Diversity Fixtures (`data/synthetic/passport_mrz_scans/`)

Prompt 25 Phase A frozen synthetic scan-variation suite sharing fixed identity & TD3 MRZ ground truth with `data/synthetic/passport/files/passport_valid_mrz_image.pdf`.

| Doc ID | Variation |
|---|---|
| `passport_valid_mrz_image` | `clean_baseline` |
| `passport_mrz_skew_4deg` | `skew_3.8deg_counterclockwise` |
| `passport_mrz_lowres` | `low_resolution_70pct_110dpi` |
| `passport_mrz_blur_jpeg` | `gaussian_blur_0.8_jpeg_q62` |
| `passport_mrz_perspective` | `mild_perspective_keystone_warp` |
