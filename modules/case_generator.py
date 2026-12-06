import pandas as pd

def generate_investigation_cases(duplicates, splitting, anomalies, risk_scores):
    """Group related findings by vendor into reviewable investigation cases."""
    evidence = {}

    def add(vendor_id, vendor_name, kind, details, score):
        key = str(vendor_id)
        if key not in evidence:
            evidence[key] = {
                "vendor_id": key,
                "vendor_name": str(vendor_name),
                "finding_types": set(),
                "evidence": [],
                "scores": []
            }
        evidence[key]["finding_types"].add(kind)
        evidence[key]["evidence"].append(details)
        evidence[key]["scores"].append(float(score))

    if not duplicates.empty:
        for _, r in duplicates.iterrows():
            add(r["vendor_id"], r["vendor_name"], "Possible duplicate",
                f"{r['finding_id']}: transactions {r['transaction_id_1']} and {r['transaction_id_2']}; invoice {r['invoice_id']}; amount {r['amount']:,.2f}.",
                r["duplicate_score"])

    if not splitting.empty:
        for _, r in splitting.iterrows():
            add(r["vendor_id"], r["vendor_name"], "Possible payment splitting",
                f"{r['finding_id']}: PO {r['purchase_order_id']}; {r['payment_count']} payments total {r['combined_amount']:,.2f} in {r['window_hours']} hours.",
                r["splitting_score"])

    if not anomalies.empty:
        for _, r in anomalies.iterrows():
            add(r["vendor_id"], r["vendor_name"], "Behavioural anomaly",
                f"{r['finding_id']}: transaction {r['transaction_id']}; amount {r['amount']:,.2f}; vendor median {r['vendor_median_amount']:,.2f}.",
                r["anomaly_score"])

    cases = []
    for i, item in enumerate(evidence.values(), 1):
        types = sorted(item["finding_types"])
        avg_score = sum(item["scores"]) / len(item["scores"])
        # Case score rewards multiple independent finding categories, capped at 100.
        combined = min(100.0, avg_score + 8 * (len(types) - 1))
        priority = "High" if combined >= 70 else "Medium" if combined >= 35 else "Low"
        cases.append({
            "case_id": f"CASE-{i:03d}",
            "vendor_id": item["vendor_id"],
            "vendor_name": item["vendor_name"],
            "finding_count": len(item["evidence"]),
            "finding_types": ", ".join(types),
            "case_priority_score": round(combined, 2),
            "priority": priority,
            "evidence": item["evidence"],
            "recommended_checks": [
                "Verify original invoices and supporting documents.",
                "Match payments against purchase orders and goods-receipt records.",
                "Review approval history and applicable authorization limits.",
                "Confirm vendor identity and bank-account details."
            ]
        })

    return pd.DataFrame(cases).sort_values(
        "case_priority_score", ascending=False
    ).reset_index(drop=True) if cases else pd.DataFrame()
