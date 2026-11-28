"""Load and clean student engagement data for EduRisk Insight."""
import pandas as pd

ID_COL = "Student_ID"
TARGET = "At_Risk"          # 1 = at risk (fails / drops out), 0 = not at risk
REQUIRED_COLUMNS = [ID_COL, TARGET]


def load_data(file):
    """Read a CSV (path or uploaded file) and tidy the column names."""
    df = pd.read_csv(file)
    df.columns = [c.strip() for c in df.columns]
    return df


def missing_required_columns(df):
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def clean_data(df):
    """Return (clean_df, report).

    1. Drop duplicate rows and duplicate Student_IDs.
    2. Convert all non-ID columns to numbers.
    3. Keep only rows whose At_Risk value is 0 or 1.
    4. Fill missing feature values with the column median.
    """
    report = {"rows_in": len(df)}
    out = df.copy()

    before = len(out)
    out = out.drop_duplicates().drop_duplicates(subset=ID_COL, keep="first")
    report["duplicates_removed"] = before - len(out)

    for col in out.columns:
        if col != ID_COL:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    before = len(out)
    out = out[out[TARGET].isin([0, 1])]
    report["rows_dropped_bad_target"] = before - len(out)

    feature_cols = [c for c in out.columns if c not in (ID_COL, TARGET)]
    report["missing_values_filled"] = int(out[feature_cols].isna().sum().sum())
    out[feature_cols] = out[feature_cols].fillna(out[feature_cols].median())

    out[TARGET] = out[TARGET].astype(int)
    out = out.reset_index(drop=True)
    report["rows_out"] = len(out)
    return out, report


def feature_candidates(df):
    """Numeric columns usable as model inputs, with a list of 'leaky' ones.

    Columns such as Final_Exam or Final_Result are known only AFTER the outcome,
    so using them as features would be cheating (data leakage).
    """
    cols = [c for c in df.select_dtypes("number").columns if c != TARGET]
    leaky = [c for c in cols if c.lower().startswith("final") or "result" in c.lower()]
    safe = [c for c in cols if c not in leaky]
    return safe, leaky
