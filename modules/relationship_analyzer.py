
import pandas as pd


def analyze_shared_bank_accounts(df):
    """Identify bank accounts linked to multiple vendor IDs."""

    required = ["vendor_id", "vendor_name", "bank_account"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df.copy()

    data["bank_account"] = (
        data["bank_account"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
    )

    data = data[
        data["bank_account"].str.upper() != "UNKNOWN"
    ]

    findings = []

    for account, group in data.groupby("bank_account"):

        vendors = group[
            ["vendor_id", "vendor_name"]
        ].drop_duplicates()

        if len(vendors) > 1:
            findings.append({
                "bank_account": account,
                "vendor_ids": vendors["vendor_id"].astype(str).tolist(),
                "vendor_names": vendors["vendor_name"].astype(str).tolist(),
                "vendor_count": int(len(vendors)),
                "reason": (
                    f"Bank account is associated with "
                    f"{len(vendors)} distinct vendor IDs; "
                    "verify whether this is an approved shared account."
                )
            })

    return pd.DataFrame(findings)
