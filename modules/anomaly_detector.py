import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def _robust_z(values):
    values = pd.Series(values, dtype=float)
    median = values.median()
    mad = (values - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return 0.6745 * (values - median) / mad

def detect_behavioural_anomalies(df, contamination=0.02, random_state=42):
    """
    Isolation Forest on engineered numeric features plus a robust MAD score.
    Ground-truth labels are not used.
    """
    required = ["transaction_id", "vendor_id", "vendor_name", "amount", "transaction_date"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df.copy()
    data["transaction_date"] = pd.to_datetime(data["transaction_date"], format="mixed")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data = data.dropna(subset=["amount", "transaction_date"]).copy()

    vendor_stats = data.groupby("vendor_id")["amount"].agg(
        vendor_avg_amount="mean",
        vendor_median_amount="median",
        vendor_std_amount="std",
        vendor_transaction_count="count"
    )
    data = data.join(vendor_stats, on="vendor_id")
    data["vendor_std_amount"] = data["vendor_std_amount"].fillna(0)
    data["amount_to_vendor_median"] = (
        data["amount"] / data["vendor_median_amount"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    data["amount_deviation"] = data["amount"] - data["vendor_median_amount"]
    data["transaction_dayofweek"] = data["transaction_date"].dt.dayofweek

    # Count vendor transactions in the trailing 7-day period per transaction.
    recent_counts = []
    for _, row in data.iterrows():
        mask = (
            (data["vendor_id"] == row["vendor_id"]) &
            (data["transaction_date"] <= row["transaction_date"]) &
            (data["transaction_date"] >= row["transaction_date"] - pd.Timedelta(days=7))
        )
        recent_counts.append(int(mask.sum()))
    data["vendor_recent_7d_count"] = recent_counts

    features = [
        "amount", "vendor_avg_amount", "vendor_median_amount",
        "vendor_transaction_count", "amount_to_vendor_median",
        "amount_deviation", "transaction_dayofweek", "vendor_recent_7d_count"
    ]
    X = data[features].replace([np.inf, -np.inf], np.nan).fillna(0)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state
    )
    model.fit(X)
    data["iforest_prediction"] = model.predict(X)
    raw_score = -model.decision_function(X)
    score_min, score_max = float(raw_score.min()), float(raw_score.max())
    if score_max > score_min:
        data["iforest_score"] = 100 * (raw_score - score_min) / (score_max - score_min)
    else:
        data["iforest_score"] = 0.0

    data["robust_z_score"] = data.groupby("vendor_id")["amount"].transform(_robust_z)
    data["robust_outlier"] = data["robust_z_score"].abs() >= 3.5

    findings = data[
        (data["iforest_prediction"] == -1) | data["robust_outlier"]
    ].copy()

    findings["anomaly_score"] = findings["iforest_score"].clip(0, 100)
    findings["reason"] = findings.apply(
        lambda r: (
            f"Payment {r['amount']:,.2f}; vendor median "
            f"{r['vendor_median_amount']:,.2f}; amount/median ratio "
            f"{r['amount_to_vendor_median']:.2f}. "
            f"Isolation Forest score {r['iforest_score']:.1f}/100; "
            f"robust Z-score {r['robust_z_score']:.2f}."
        ),
        axis=1
    )

    columns = [
        "transaction_id", "vendor_id", "vendor_name", "amount",
        "transaction_date", "vendor_median_amount", "amount_to_vendor_median",
        "iforest_prediction", "iforest_score", "robust_z_score",
        "robust_outlier", "anomaly_score", "reason"
    ]
    findings = findings[columns].sort_values(
        "anomaly_score", ascending=False
    ).reset_index(drop=True)
    if not findings.empty:
        findings.insert(0, "finding_id", [f"ANM-{i+1:03d}" for i in range(len(findings))])
    return findings
