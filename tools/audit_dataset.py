from pathlib import Path
import pandas as pd

IMAGE_DIR = Path("aadhar")
GT_FILE = Path("Aadhar autofulfill.csv")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def main():
    if not IMAGE_DIR.exists():
        print(f"Missing image directory: {IMAGE_DIR}")
        return

    if not GT_FILE.exists():
        print(f"Missing ground-truth file: {GT_FILE}")
        return

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    # Preserve identifiers such as 000123456789.
    df = pd.read_csv(GT_FILE, dtype=str, keep_default_na=False)

    print("\n========== DATASET INVENTORY ==========")
    print(f"Image count: {len(images)}")
    print(f"Ground-truth row count: {len(df)}")
    print(f"Ground-truth columns: {list(df.columns)}")

    image_stems = {p.stem.lower() for p in images}

    print("\n========== IMAGE FILES ==========")
    print(f"Unique image filenames: {len(image_stems)}")

    # Identify a likely image/document identifier column.
    candidates = [
        col for col in df.columns
        if any(word in col.lower() for word in
               ["image", "filename", "file_name", "document", "doc_id"])
    ]

    if not candidates:
        print("\nNo obvious image identifier column found.")
        print("We need to inspect the CSV schema before matching records.")
        return

    for col in candidates:
        values = df[col].str.strip()
        normalized = values.str.replace(
            r"\.(jpg|jpeg|png|tif|tiff|bmp)$",
            "",
            regex=True
        ).str.lower()

        gt_stems = set(normalized[normalized != ""])

        print(f"\nIdentifier column: {col}")
        print(f"Non-empty identifiers: {(values != '').sum()}")
        print(f"Unique identifiers: {len(gt_stems)}")
        print(f"Images without ground truth: {len(image_stems - gt_stems)}")
        print(f"Ground-truth identifiers without images: {len(gt_stems - image_stems)}")
        print(f"Duplicate identifier rows: {len(normalized) - normalized.nunique()}")

        print("Unmatched image filenames:",
              sorted(image_stems - gt_stems)[:30])

        print("Unmatched ground-truth count:",
              len(gt_stems - image_stems))

    print("\n========== FIELD COMPLETENESS ==========")
    for col in df.columns:
        if col not in candidates:
            empty = (df[col].str.strip() == "").sum()
            print(f"{col}: {len(df) - empty}/{len(df)} non-empty")

    print("\nAudit completed. No personal field values were printed.")

if __name__ == "__main__":
    main()