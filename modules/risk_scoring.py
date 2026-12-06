import pandas as pd

def build_risk_scores(duplicates, splitting, anomalies):
    """Create a transparent heuristic score for transaction-level prioritization."""
    components = {}

    if not duplicates.empty:
        for _, row in duplicates.iterrows():
            for txn in [row["transaction_id_1"], row["transaction_id_2"]]:
                components.setdefault(str(txn), {})
                components[str(txn)]["duplicate"] = max(
                    components[str(txn)].get("duplicate", 0),
                    float(row["duplicate_score"]) / 100
                )

    if not splitting.empty:
        for _, row in splitting.iterrows():
            for txn in row["transaction_ids"]:
                components.setdefault(str(txn), {})
                components[str(txn)]["splitting"] = max(
                    components[str(txn)].get("splitting", 0),
                    float(row["splitting_score"]) / 100
                )

    if not anomalies.empty:
        for _, row in anomalies.iterrows():
            txn = str(row["transaction_id"])
            components.setdefault(txn, {})
            components[txn]["anomaly"] = max(
                components[txn].get("anomaly", 0),
                float(row["anomaly_score"]) / 100
            )

    rows = []
    for txn, c in components.items():
        d, s, a = c.get("duplicate", 0), c.get("splitting", 0), c.get("anomaly", 0)
        # Heuristic weights, not calibrated fraud probabilities.
        score = 100 * (0.35*d + 0.35*s + 0.30*a)
        priority = "High" if score >= 70 else "Medium" if score >= 35 else "Low"
        rows.append({
            "transaction_id": txn,
            "duplicate_signal": round(d, 3),
            "splitting_signal": round(s, 3),
            "anomaly_signal": round(a, 3),
            "risk_priority_score": round(score, 2),
            "priority": priority
        })
    return pd.DataFrame(rows).sort_values(
        "risk_priority_score", ascending=False
    ).reset_index(drop=True) if rows else pd.DataFrame(
        columns=["transaction_id", "duplicate_signal", "splitting_signal",
                 "anomaly_signal", "risk_priority_score", "priority"]
    )
