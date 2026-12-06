"""
StreetSense - data cleaning and preparation.

Reads the raw I Change My City complaints log (Janaagraha, via OpenCity) and writes
a cleaned CSV plus an audit JSON that documents every decision.

Run:  python clean.py --raw data/raw_icmyc.csv --out data/clean.csv

Why each step exists is commented inline, because every one of them is a question
in the Q&A.
"""
import argparse
import json
import re
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- label taxonomy
# The published taxonomy has the same category spelled several ways. These merges
# only combine labels that a human reviewer would agree are the same thing; nothing
# is invented.
CATEGORY_MERGE = {
    "Street lighting": "Street Lighting",
    "Streetlights": "Street Lighting",
    "Water Supply": "Water Supply and Services",
    "Safety and Crime": "Crime and Safety",
    "Electricity & Power": "Electricity and Power Supply",
    "Power supply": "Electricity and Power Supply",
    "Parks & Garden": "Parks & Recreation",
    "Playgrounds": "Parks & Recreation",
    "Roads and Footpaths": "Mobility - Roads, Footpaths and Infrastructure",
    "PWD": "Mobility - Roads, Footpaths and Infrastructure",
    "Mobility - Roads, Public transport": "Public Transport",
    "Public Transport - BMTC": "Public Transport",
    "Public transport (BMTC and Metro)": "Public Transport",
    "Public Transport - KSRTC": "Public Transport",
    "Sanitation": "Garbage and Unsanitary Practices",
    "Solid Waste Management": "Garbage and Unsanitary Practices",
    "Waste Management": "Garbage and Unsanitary Practices",
    "Animal Catcher": "Animal Husbandry",
    "Fire Pollution": "Pollution",
}
# fix the typo introduced above (kept separate so the intent is explicit)
CATEGORY_MERGE["Solid Waste Management"] = "Garbage and Unsanitary Practices"

MIN_CATEGORY_ROWS = 100  # classes below this are pooled, they cannot be learned
RARE_LABEL = "Rare (small classes)"


def load_raw(path):
    """Read the CSV as text, then convert the literal string 'NULL' to NaN.

    The file uses the string NULL for missing values. Left alone, pandas reports
    zero missing values in most columns and every downstream count is wrong.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    df = df.replace("NULL", np.nan)
    for c in ("comment_count", "latitude", "longitude", "ward_id", "category_id", "sub_category_id"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fix_dates(s):
    """Parse created_at.

    The column mixes two layouts: '1-1-2019 06:33' and '1/13/2019 7:34'.
    Both are MONTH-DAY-YEAR. We know that because parsing them month-first makes
    the whole file perfectly ordered (16071/16071 non-decreasing), while day-first
    breaks the order. A plain pd.to_datetime() parses only the dash rows (6405 of
    16071) and silently returns NaT for the rest, which would drop 60% of the data.
    """
    t = s.astype(str).str.strip().str.replace("/", "-", regex=False)
    return pd.to_datetime(t, format="%m-%d-%Y %H:%M", errors="coerce")


def normalise_text(s):
    """Lowercase and reduce to letters and spaces.

    Removing digits also removes door numbers, phone numbers and application IDs,
    which are noise for classification and are personally identifying.
    """
    s = str(s).lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_clean(df):
    audit = {}
    audit["rows_raw"] = int(len(df))

    df = df.copy()
    df["created_at"] = fix_dates(df["created_at"])
    audit["dates_unparsed"] = int(df["created_at"].isna().sum())
    df = df.dropna(subset=["created_at"])

    # label is required for supervised learning
    before = len(df)
    df = df.dropna(subset=["category_title"])
    audit["dropped_no_category"] = int(before - len(df))

    # ---- text
    df["title"] = df["title"].fillna("")
    df["description"] = df["description"].fillna("")
    df["text_raw"] = (df["title"] + " " + df["description"]).str.strip()
    df["text"] = df["text_raw"].map(normalise_text)
    # 84 rows were destroyed at source (non-Latin scripts replaced by '?')
    df["mangled_script"] = df["text_raw"].str.contains(r"\?{4,}", regex=True)
    audit["rows_mangled_script"] = int(df["mangled_script"].sum())

    before = len(df)
    df = df[df["text"].str.len() > 0]
    audit["dropped_empty_text"] = int(before - len(df))

    # ---- labels
    df["category"] = df["category_title"].replace(CATEGORY_MERGE)
    counts = df["category"].value_counts()
    keep = set(counts[counts >= MIN_CATEGORY_ROWS].index)
    df["category"] = np.where(df["category"].isin(keep), df["category"], RARE_LABEL)
    audit["categories_raw"] = int(df["category_title"].nunique())
    audit["categories_clean"] = int(df["category"].nunique())

    # ---- duplicates
    def norm_key(s):
        return re.sub(r"\W+", " ", str(s).lower()).strip()

    df["dup_key"] = df["description"].map(norm_key)
    df["is_duplicate_text"] = df["dup_key"].duplicated(keep="first")
    audit["duplicate_descriptions"] = int(df["is_duplicate_text"].sum())

    # ---- derived fields used by the app and the report
    df["year"] = df["created_at"].dt.year
    df["month"] = df["created_at"].dt.to_period("M").astype(str)
    df["hour"] = df["created_at"].dt.hour
    df["desc_len"] = df["description"].str.len()
    df["has_contact"] = df["text_raw"].str.contains(r"\d{10}|\b\d{5}\s?\d{5}\b", regex=True)

    # ---- order and select
    df = df.sort_values("created_at").reset_index(drop=True)
    cols = [
        "created_at", "year", "month", "ward_title", "latitude", "longitude",
        "title", "description", "text", "text_raw",
        "category_title", "category", "sub_category_title", "civic_agency_title",
        "complaint_status_title", "comment_count",
        "desc_len", "mangled_script", "is_duplicate_text", "has_contact",
    ]
    clean = df[cols].rename(columns={
        "category_title": "category_raw",
        "sub_category_title": "sub_category",
        "civic_agency_title": "agency",
        "complaint_status_title": "status",
    })
    audit["rows_clean"] = int(len(clean))
    audit["date_min"] = str(clean["created_at"].min())
    audit["date_max"] = str(clean["created_at"].max())
    audit["missing_address_rows_dropped_column"] = "address column not kept"
    audit["category_counts"] = clean["category"].value_counts().to_dict()
    audit["status_counts"] = clean["status"].value_counts().to_dict()
    return clean, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit", default="data/audit.json")
    a = ap.parse_args()

    raw = load_raw(a.raw)
    clean, audit = build_clean(raw)
    clean.to_csv(a.out, index=False)
    with open(a.audit, "w") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in audit.items() if k not in ("category_counts", "status_counts")}, indent=2))
    print("\ncategories kept:")
    print(clean["category"].value_counts().to_string())
    print("\nwrote", a.out, clean.shape)


if __name__ == "__main__":
    main()
