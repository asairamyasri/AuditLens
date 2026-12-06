import pandas as pd

def detect_payment_splitting(df, window_hours=24, minimum_payments=2, near_threshold_ratio=0.90):
    """
    Find groups of individually sub-threshold payments whose rolling sum
    exceeds the applicable approval threshold. These are indicators only.
    """
    required = ["transaction_id", "vendor_id", "vendor_name", "amount",
                "approval_limit", "transaction_date", "purchase_order_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df.copy()
    data["transaction_date"] = pd.to_datetime(data["transaction_date"], format="mixed")
    findings = []

    group_cols = ["vendor_id", "purchase_order_id"]
    for (vendor_id, po_id), group in data.groupby(group_cols, dropna=False):
        group = group.sort_values("transaction_date").reset_index(drop=True)
        times = group["transaction_date"]

        for i in range(len(group)):
            start = times.iloc[i]
            end = start + pd.Timedelta(hours=window_hours)
            window = group[(group["transaction_date"] >= start) &
                           (group["transaction_date"] <= end)]
            if len(window) < minimum_payments:
                continue

            amounts = window["amount"].astype(float)
            limits = window["approval_limit"].astype(float)
            threshold = float(limits.min())
            total = float(amounts.sum())

            # Every payment must be individually below the lowest applicable threshold.
            all_below = bool((amounts < limits).all())
            near_threshold = bool((amounts >= limits * near_threshold_ratio).any())

            if all_below and total > threshold:
                ids = tuple(sorted(window["transaction_id"].astype(str).tolist()))
                key = (str(vendor_id), str(po_id), ids)
                if any(x["dedupe_key"] == key for x in findings):
                    continue

                findings.append({
                    "vendor_id": vendor_id,
                    "vendor_name": window["vendor_name"].iloc[0],
                    "purchase_order_id": po_id,
                    "transaction_ids": list(ids),
                    "payment_count": int(len(window)),
                    "combined_amount": round(total, 2),
                    "approval_threshold": round(threshold, 2),
                    "window_hours": window_hours,
                    "near_threshold_payment_present": near_threshold,
                    "splitting_score": round(
                        min(100.0, 60 + 20 * near_threshold + 5 * (len(window) - 2)), 2
                    ),
                    "reason": (
                        f"{len(window)} payments to the same vendor / purchase order "
                        f"within {window_hours} hours total {total:,.2f}, exceeding "
                        f"the {threshold:,.2f} approval threshold, while each payment "
                        "is individually below its applicable threshold."
                    ),
                    "dedupe_key": key
                })

    for item in findings:
        item.pop("dedupe_key", None)

    result = pd.DataFrame(findings)
    if not result.empty:
        result = result.sort_values("splitting_score", ascending=False).reset_index(drop=True)
        result.insert(0, "finding_id", [f"SPL-{i+1:03d}" for i in range(len(result))])
    return result
