from pathlib import Path
import re
import pandas as pd

GT_FILE = Path("Aadhar autofulfill.csv")

# Verhoeff algorithm tables
D = [
    [0,1,2,3,4,5,6,7,8,9],
    [1,2,3,4,0,6,7,8,9,5],
    [2,3,4,0,1,7,8,9,5,6],
    [3,4,0,1,2,8,9,5,6,7],
    [4,0,1,2,3,9,5,6,7,8],
    [5,9,8,7,6,0,4,3,2,1],
    [6,5,9,8,7,1,0,4,3,2],
    [7,6,5,9,8,2,1,0,4,3],
    [8,7,6,5,9,3,2,1,0,4],
    [9,8,7,6,5,4,3,2,1,0]
]

P = [
    [0,1,2,3,4,5,6,7,8,9],
    [1,5,7,6,2,8,3,0,9,4],
    [5,8,0,3,7,9,6,1,4,2],
    [8,9,1,6,0,4,3,5,2,7],
    [9,4,5,3,1,2,6,8,7,0],
    [4,2,8,6,5,7,3,9,0,1],
    [2,7,9,3,8,0,6,4,1,5],
    [7,0,4,6,9,1,3,2,5,8]
]

def verhoeff_valid(number):
    if not number.isdigit() or len(number) != 12:
        return False

    checksum = 0
    for i, digit in enumerate(reversed(number)):
        checksum = D[checksum][P[i % 8][int(digit)]]

    return checksum == 0


def main():
    if not GT_FILE.exists():
        print("Ground-truth CSV not found.")
        return

    df = pd.read_csv(GT_FILE, dtype=str, keep_default_na=False)

    required = ["filename", "name", "dob", "aadhaar", "gender"]
    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        print("Missing required columns:", missing_columns)
        return

    print("\n========== DATA QUALITY AUDIT ==========")
    print(f"Total records: {len(df)}")

    # 1. Missing fields
    print("\n--- Missing values ---")
    for col in required:
        count = (df[col].str.strip() == "").sum()
        print(f"{col}: {count}")

    # 2. Aadhaar format and checksum
    aadhaar = df["aadhaar"].str.replace(r"\s+", "", regex=True)

    correct_length = aadhaar.str.fullmatch(r"\d{12}").fillna(False)

    checksum_valid = aadhaar.apply(verhoeff_valid)

    print("\n--- Aadhaar validation ---")
    print(f"12-digit numeric identifiers: {correct_length.sum()}")
    print(f"Invalid format: {(~correct_length).sum()}")
    print(f"Valid Verhoeff checksums: {checksum_valid.sum()}")
    print(f"Invalid Verhoeff checksums: {(~checksum_valid).sum()}")

    # 3. Duplicate identifiers
    valid_ids = aadhaar[correct_length]

    print("\n--- Duplicate identifiers ---")
    print(f"Duplicate identifier rows: {valid_ids.duplicated(keep=False).sum()}")
    print(f"Unique identifiers: {valid_ids.nunique()}")

    # 4. Name normalization and possible duplicate entities
    names = (
        df["name"]
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

    dates = df["dob"].str.strip()

    entity_keys = pd.DataFrame({
        "name": names,
        "dob": dates
    })

    duplicate_entity_rows = entity_keys.duplicated(
        keep=False
    ).sum()

    print("\n--- Possible duplicate entities ---")
    print(f"Duplicate normalized name-DOB rows: {duplicate_entity_rows}")

    # 5. DOB parsing
    parsed_dates = pd.to_datetime(
        dates,
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    year_only = dates.str.fullmatch(r"\d{4}").fillna(False)

    print("\n--- DOB quality ---")
    print(f"Parseable full dates: {parsed_dates.notna().sum()}")
    print(f"Year-only DOB entries: {year_only.sum()}")
    print(f"Unparseable DOB entries: {(parsed_dates.isna() & ~year_only).sum()}")

    # 6. Gender consistency
    normalized_gender = df["gender"].str.strip().str.lower()

    print("\n--- Gender labels ---")
    print(f"Male: {(normalized_gender == 'male').sum()}")
    print(f"Female: {(normalized_gender == 'female').sum()}")
    print(f"Other/unrecognized: "
          f"{(~normalized_gender.isin(['male', 'female'])).sum()}")

    print("\nAudit complete. No personal values were displayed.")


if __name__ == "__main__":
    main()