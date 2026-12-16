"""Per-image pipeline + CLI. Writes normalized CSV and raw OCR JSONL (both PII: keep in
gitignored output/). Terminal output never contains extracted values."""
import argparse
import csv
import json
import os

import cv2

from . import config
from .extractors.aadhaar import find_digit_runs, vote
from .extractors.dob import select_dob
from .extractors.gender import extract_gender
from .extractors.name import extract_name
from .layout import build_lines
from .ocr_engine import TesseractEngine
from .preprocessing import digit_variants, upscale_to_width

COLUMNS = ["filename", "name", "dob", "aadhaar", "gender", "aadhaar_status", "dob_kind"]


def _crop(img, bbox, pad_x_frac=0.15, pad_y_frac=0.5):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = int((x2 - x1) * pad_x_frac) + 6, int((y2 - y1) * pad_y_frac) + 6
    return img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


def _readings_from_crop(engine, crop) -> list:
    out = []
    if crop.size == 0:
        return out
    for _, proc in digit_variants(crop).items():
        d, _c = engine.digits(proc, psm=7)
        out.append(d)
    return out


def extract_aadhaar(engine, img, lines) -> dict:
    readings = []
    for run in find_digit_runs(lines):
        if len(run["digits"]) == 12:
            readings.append(run["digits"])
        readings += _readings_from_crop(engine, _crop(img, run["bbox"]))
    res = vote(readings)
    if res["status"] in ("not_found", "invalid_only"):   # fallback: bottom strip, digit-only OCR
        h = img.shape[0]
        strip = img[int(h * 0.60):, :]
        for _, proc in digit_variants(strip).items():
            d, _c = engine.digits(proc, psm=6)
            readings.append(d)
            # also catch 12-digit windows inside a longer digit stream
            readings += [d[i:i + 12] for i in range(max(0, len(d) - 11)) if len(d) >= 12]
        res = vote(readings)
    return res


def process_image(engine, path: str) -> tuple:
    """Returns (row_dict, raw_dict) or (None, None) if unreadable."""
    img = cv2.imread(path)
    if img is None:
        return None, None
    img = upscale_to_width(img)
    lines = build_lines(engine.image_data(img))
    texts = [l.text for l in lines]
    confs = [l.mean_conf for l in lines]

    dob = select_dob(texts)
    name = extract_name(texts, dob.line_idx if dob else None, confs)
    gender = extract_gender(texts)
    aad = extract_aadhaar(engine, img, lines)

    row = {"filename": os.path.basename(path), "name": name or "", "dob": dob.value if dob else "",
           "aadhaar": aad["value"] or "", "gender": gender or "",
           "aadhaar_status": aad["status"], "dob_kind": dob.kind if dob else ""}
    raw = {"filename": row["filename"], "engine": engine.name,
           "lines": [{"text": l.text, "conf": l.mean_conf,
                      "words": [[w.text, w.conf, w.left, w.top, w.width, w.height] for w in l.words]}
                     for l in lines],
           "aadhaar_votes": aad["votes"]}
    return row, raw


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="aadhar")
    ap.add_argument("--out", default="output/extracted_v2.csv")
    ap.add_argument("--raw-out", default="output/raw_ocr_v2.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)

    for p in (a.out, a.raw_out):
        if os.path.basename(p) in config.PROTECTED_OUTPUTS:
            raise SystemExit(f"Refusing to write to protected file name: {os.path.basename(p)}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    engine = TesseractEngine()
    print(f"Tesseract {engine.version()}")
    files = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if a.limit:
        files = files[:a.limit]
    rows = []
    with open(a.raw_out, "w", encoding="utf-8") as rawf:
        for i, f in enumerate(files, 1):
            row, raw = process_image(engine, os.path.join(a.images, f))
            if row is None:
                print(f"[{i}/{len(files)}] {f}: unreadable image")
                continue
            rows.append(row)
            rawf.write(json.dumps(raw, ensure_ascii=False) + "\n")
            filled = sum(bool(row[k]) for k in ("name", "dob", "aadhaar", "gender"))
            print(f"[{i}/{len(files)}] {f}: {filled}/4 fields, aadhaar={row['aadhaar_status']}")
    with open(a.out, "w", encoding="utf-8", newline="") as outf:
        writer = csv.DictWriter(outf, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else str(row.get(k)) for k in COLUMNS})
    print(f"Saved {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
