from itertools import combinations
import pandas as pd
from rapidfuzz import fuzz

def detect_duplicate_payments(df, minimum_score=85, amount_tolerance=0.01, max_days_apart=30):
    """Return possible duplicate pairs; flags are review leads, not fraud conclusions."""
    required = ["transaction_id", "invoice_id", "vendor_id", "vendor_name_normalized",
                "amount", "transaction_date", "vendor_name"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df.copy()
    data["transaction_date"] = pd.to_datetime(data["transaction_date"], format="mixed")
    data["invoice_key"] = data["invoice_id"].astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    findings = []

    for invoice_key, group in data.groupby("invoice_key"):
        if not invoice_key or len(group) < 2:
            continue
        for (_, a), (_, b) in combinations(group.iterrows(), 2):
            if a["transaction_id"] == b["transaction_id"]:
                continue

            same_vendor_id = str(a["vendor_id"]) == str(b["vendor_id"])
            name_similarity = fuzz.ratio(
                str(a["vendor_name_normalized"]), str(b["vendor_name_normalized"])
            ) / 100.0
            if not same_vendor_id and name_similarity < 0.90:
                continue

            amount_a, amount_b = float(a["amount"]), float(b["amount"])
            amount_diff = abs(amount_a - amount_b)
            if amount_diff > amount_tolerance:
                continue

            days = abs((a["transaction_date"] - b["transaction_date"]).total_seconds()) / 86400
            if days > max_days_apart:
                continue

            vendor_score = 1.0 if same_vendor_id else name_similarity
            amount_score = max(0.0, 1.0 - amount_diff / max(amount_a, amount_b, 1.0))
            date_score = max(0.0, 1.0 - days / max_days_apart) if max_days_apart else 1.0
            score = 100 * (0.40 + 0.30 * vendor_score + 0.20 * amount_score + 0.10 * date_score)

            if score >= minimum_score:
                findings.append({
                    "transaction_id_1": a["transaction_id"],
                    "transaction_id_2": b["transaction_id"],
                    "invoice_id": a["invoice_id"],
                    "vendor_id": a["vendor_id"],
                    "vendor_name": a["vendor_name"],
                    "amount": min(amount_a, amount_b),
                    "days_apart": round(days, 2),
                    "vendor_similarity": round(name_similarity * 100, 2),
                    "duplicate_score": round(score, 2),
                    "reason": "Same normalized invoice, consistent vendor identity, matching amount and nearby dates."
                })

    result = pd.DataFrame(findings)
    if not result.empty:
        result = result.sort_values("duplicate_score", ascending=False).reset_index(drop=True)
        result.insert(0, "finding_id", [f"DUP-{i+1:03d}" for i in range(len(result))])
    return result
