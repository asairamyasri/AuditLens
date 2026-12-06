import re
import pandas as pd

REQUIRED_COLUMNS = [
    "transaction_id", "invoice_id", "vendor_id", "vendor_name",
    "amount", "transaction_date", "approval_limit", "purchase_order_id"
]
GROUND_TRUTH_COLUMNS = [
    "ground_truth_duplicate", "ground_truth_splitting", "ground_truth_anomaly"
]

def normalize_text(value):
    if pd.isna(value):
        return ""
    value = str(value).lower().strip()
    value = re.sub(r"[^a-z0-9]", " ", value)
    return re.sub(r"\s+", " ", value).strip()

def normalize_invoice(value):
    if pd.isna(value):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())

def load_transactions(source):
    name = getattr(source, "name", str(source)).lower()
    if name.endswith(".csv"):
        return pd.read_csv(source)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(source)
    raise ValueError("Upload a CSV or Excel (.xlsx/.xls) file.")

def preprocess_transactions(df):
    if df is None or df.empty:
        raise ValueError("The uploaded dataset is empty.")
    df = df.copy()
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    rows_received = len(df)
    text_cols = ["transaction_id", "invoice_id", "vendor_id",
                 "vendor_name", "purchase_order_id"]
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)

    for col in ["amount", "approval_limit"]:
        df[col] = (df[col].astype("string")
                   .str.replace(",", "", regex=False)
                   .str.replace("₹", "", regex=False).str.strip())
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce", format="mixed")

    missing_required = df[REQUIRED_COLUMNS].isna().any(axis=1)
    invalid_amount = df["amount"].isna() | (df["amount"] <= 0)
    invalid_limit = df["approval_limit"].isna() | (df["approval_limit"] <= 0)
    invalid_date = df["transaction_date"].isna()
    invalid_mask = missing_required | invalid_amount | invalid_limit | invalid_date

    report = {
        "rows_received": int(rows_received),
        "missing_required_records": int(missing_required.sum()),
        "invalid_amount_records": int(invalid_amount.sum()),
        "invalid_approval_records": int(invalid_limit.sum()),
        "invalid_date_records": int(invalid_date.sum()),
    }

    clean = df.loc[~invalid_mask].copy()
    duplicate_ids = int(clean["transaction_id"].duplicated().sum())
    clean = clean.drop_duplicates(subset=["transaction_id"], keep="first").copy()

    clean["vendor_name_normalized"] = clean["vendor_name"].apply(normalize_text)
    clean["invoice_key"] = clean["invoice_id"].apply(normalize_invoice)
    clean["transaction_month"] = clean["transaction_date"].dt.month
    clean["transaction_day"] = clean["transaction_date"].dt.day

    for col in ["employee_id", "bank_account", "department"]:
        if col not in clean.columns:
            clean[col] = "UNKNOWN"
        clean[col] = clean[col].fillna("UNKNOWN").astype(str)

    report.update({
        "duplicate_transaction_ids": duplicate_ids,
        "valid_rows": int(len(clean)),
        "rows_removed": int(rows_received - len(clean)),
    })
    return clean.reset_index(drop=True), report

def get_analysis_data(clean_df):
    return clean_df.drop(columns=GROUND_TRUTH_COLUMNS, errors="ignore").copy()

def get_ground_truth(clean_df):
    cols = [c for c in GROUND_TRUTH_COLUMNS if c in clean_df.columns]
    return clean_df[cols].copy()
