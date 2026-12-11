from pathlib import Path
import re
import pandas as pd

GT_FILE = Path("Aadhar autofulfill.csv")
PRED_FILE = Path("output/extracted_data_historical.csv")

FIELDS = ["name", "dob", "aadhaar", "gender"]


def normalize_filename(value):
    value = str(value).strip().replace("\\", "/")
    return Path(value).stem.lower()


def normalize_text(value):
    value = str(value).strip().lower()
    return re.sub(r"\s+", " ", value)


def normalize_aadhaar(value):
    # Remove whitespace only. Do not remove masking characters
    # or silently repair malformed identifiers.
    return re.sub(r"\s+", "", str(value).strip())


def normalize_gender(value):
    value = normalize_text(value)
    if value in {"m", "male"}:
        return "male"
    if value in {"f", "female"}:
        return "female"
    return value


def normalize_dob(value):
    value = normalize_text(value)

    # Preserve year-only values as years.
    if re.fullmatch(r"\d{4}", value):
        return value

    # Standardize separators without changing date interpretation.
    value = value.replace("-", "/").replace(".", "/")
    return value


NORMALIZERS = {
    "name": normalize_text,
    "dob": normalize_dob,
    "aadhaar": normalize_aadhaar,
    "gender": normalize_gender,
}


def main():
    gt = pd.read_csv(GT_FILE, dtype=str, keep_default_na=False)
    pred = pd.read_csv(PRED_FILE, dtype=str, keep_default_na=False)

    required = {"filename", *FIELDS}

    for label, df in [("Ground truth", gt), ("Predictions", pred)]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{label} is missing columns: {sorted(missing)}")

    gt["match_key"] = gt["filename"].apply(normalize_filename)
    pred["match_key"] = pred["filename"].apply(normalize_filename)

    print("\n========== BASELINE DATASET ALIGNMENT ==========")
    print("Ground-truth rows:", len(gt))
    print("Prediction rows:", len(pred))
    print("Duplicate GT filenames:", gt["match_key"].duplicated().sum())
    print("Duplicate prediction filenames:", pred["match_key"].duplicated().sum())

    if gt["match_key"].duplicated().any():
        raise ValueError("Duplicate ground-truth filenames; resolve before evaluation.")

    if pred["match_key"].duplicated().any():
        raise ValueError("Duplicate prediction filenames; resolve before evaluation.")

    gt_keys = set(gt["match_key"])
    pred_keys = set(pred["match_key"])

    print("Ground truth without predictions:", len(gt_keys - pred_keys))
    print("Predictions without ground truth:", len(pred_keys - gt_keys))

    matched = gt.merge(
        pred,
        on="match_key",
        how="inner",
        suffixes=("_gt", "_pred"),
        validate="one_to_one"
    )

    print("Matched documents:", len(matched))

    if matched.empty:
        raise ValueError("No documents matched. Check filename conventions.")

    print("\n========== FIELD-LEVEL RESULTS ==========")

    field_results = {}

    for field in FIELDS:
        gt_values = matched[f"{field}_gt"].map(NORMALIZERS[field])
        pred_values = matched[f"{field}_pred"].map(NORMALIZERS[field])

        gt_present = gt_values.ne("")
        pred_present = pred_values.ne("")

        correct = gt_present & pred_present & gt_values.eq(pred_values)

        total = len(matched)
        correct_count = int(correct.sum())
        coverage = int(pred_present.sum())

        accuracy = correct_count / total * 100 if total else 0
        coverage_pct = coverage / total * 100 if total else 0

        field_results[field] = correct

        print(f"\n{field.upper()}")
        print(f"Correct: {correct_count}/{total}")
        print(f"Exact-match accuracy: {accuracy:.2f}%")
        print(f"Non-empty predictions: {coverage}/{total}")
        print(f"Coverage: {coverage_pct:.2f}%")
        print(f"Incorrect or empty: {total - correct_count}")

    # A document is exact-match correct only if all fields match.
    document_correct = pd.concat(field_results, axis=1).all(axis=1)

    print("\n========== DOCUMENT-LEVEL RESULTS ==========")
    print(
        f"Exact-match documents: "
        f"{document_correct.sum()}/{len(matched)}"
    )
    print(
        f"Document exact-match accuracy: "
        f"{document_correct.mean() * 100:.2f}%"
    )

    print("\nEvaluation completed. No personal values displayed.")


if __name__ == "__main__":
    main()