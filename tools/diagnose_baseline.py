import pandas as pd
import re
from collections import Counter

GT_FILE = "Aadhar autofulfill.csv"
PRED_FILE = "output/extracted_data_historical.csv"

gt = pd.read_csv(GT_FILE, dtype=str, keep_default_na=False)
pred = pd.read_csv(PRED_FILE, dtype=str, keep_default_na=False)

def normalize_filename(x):
    return str(x).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()

gt["key"] = gt["filename"].apply(normalize_filename)
pred["key"] = pred["filename"].apply(normalize_filename)

df = gt.merge(pred, on="key", suffixes=("_gt", "_pred"))

print("\n========== BASELINE DIAGNOSTICS ==========")
print("Matched records:", len(df))

# Gender distributions
print("\n--- GENDER DISTRIBUTION ---")

for col in ["gender_gt", "gender_pred"]:
    values = df[col].str.strip().str.lower()
    print(f"\n{col}:")
    print(values.value_counts().head(15).to_string())

# Gender correctness by expected class
print("\n--- GENDER CONFUSION ---")

g = pd.crosstab(
    df["gender_gt"].str.strip().str.lower(),
    df["gender_pred"].str.strip().str.lower(),
    dropna=False
)
print(g.to_string())

# Name prediction characteristics
print("\n--- NAME PREDICTION CHARACTERISTICS ---")

names = df["name_pred"].str.strip()

print("Empty:", (names == "").sum())
print("Single-token:", names[names != ""].str.split().str.len().eq(1).sum())
print("Two-or-more tokens:",
      names[names != ""].str.split().str.len().ge(2).sum())
print("Contains digits:",
      names.str.contains(r"\d", regex=True).sum())
print("Contains punctuation:",
      names.str.contains(r"[^\w\s]", regex=True).sum())

# DOB formats
print("\n--- DOB FORMAT DISTRIBUTION ---")

dobs = df["dob_pred"].str.strip()

patterns = {
    "DD/MM/YYYY": r"\d{1,2}/\d{1,2}/\d{4}",
    "DD-MM-YYYY": r"\d{1,2}-\d{1,2}-\d{4}",
    "YYYY": r"\d{4}",
    "Contains date-like digits": r"\d",
}

for label, pattern in patterns.items():
    print(f"{label}: {dobs.str.fullmatch(pattern).sum() if label != 'Contains date-like digits' else dobs.str.contains(pattern).sum()}")

# Aadhaar characteristics
print("\n--- AADHAAR PREDICTION CHARACTERISTICS ---")

ids = df["aadhaar_pred"].str.strip()
digits_only = ids.str.replace(r"\D", "", regex=True)

print("Empty:", (ids == "").sum())
print("Exactly 12 digits after removing separators:",
      digits_only.str.fullmatch(r"\d{12}").sum())
print("11 digits:", digits_only.str.fullmatch(r"\d{11}").sum())
print("13+ digits:", digits_only.str.fullmatch(r"\d{13,}").sum())
print("Other non-empty formats:",
      ((ids != "") & ~digits_only.str.fullmatch(r"\d{12}")).sum())

print("\nDiagnostic completed. No personal values displayed.")