import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

rng = np.random.default_rng(42)
vendors = {
    f"V{i:03d}": {
        "name": f"Vendor {i:03d} Supplies",
        "bank": f"ACC{i:05d}",
        "average": int(rng.integers(15000, 55000))
    } for i in range(1, 31)
}
employees = [f"E{i:03d}" for i in range(1, 101)]
departments = ["Procurement", "IT", "Finance", "Operations", "HR"]
start = datetime(2026, 8, 1)
end = datetime(2026, 11, 10)
records = []

def make_txn(txn_id, invoice, vendor_id, amount, date, po=None,
             dup=False, split=False, anomaly=False, vendor_name=None):
    v = vendors[vendor_id]
    return {
        "transaction_id": txn_id,
        "invoice_id": invoice,
        "vendor_id": vendor_id,
        "vendor_name": vendor_name or v["name"],
        "employee_id": str(rng.choice(employees)),
        "amount": round(float(amount), 2),
        "transaction_date": date.strftime("%Y-%m-%d"),
        "bank_account": v["bank"],
        "department": str(rng.choice(departments)),
        "approval_limit": 100000.0,
        "purchase_order_id": po or f"PO-{txn_id}",
        "ground_truth_duplicate": dup,
        "ground_truth_splitting": split,
        "ground_truth_anomaly": anomaly
    }

# Normal records
for i in range(5000):
    vid = str(rng.choice(list(vendors)))
    avg = vendors[vid]["average"]
    amount = rng.lognormal(mean=np.log(avg), sigma=0.35)
    date = start + timedelta(days=int(rng.integers(0, (end-start).days + 1)))
    records.append(make_txn(f"TXN{i+1:05d}", f"INV{i+1:05d}", vid, amount, date))

# Ten deliberately duplicated invoices, two payment records per invoice.
for i in range(10):
    vid = f"V{i+1:03d}"
    invoice = f"DUP-INV-{i+1:03d}"
    amount = int(rng.integers(20000, 60000))
    date = datetime(2026, 11, 1) + timedelta(days=i)
    records.append(make_txn(f"DUP-A-{i:03d}", invoice, vid, amount, date, dup=True))
    records.append(make_txn(f"DUP-B-{i:03d}", invoice, vid, amount, date + timedelta(days=1),
                            dup=True, vendor_name=vendors[vid]["name"] + " Pvt Ltd"))

# Ten splitting scenarios, three payments sharing a PO within one day.
for i in range(10):
    vid = f"V{i+11:03d}"
    po = f"SPLIT-PO-{i:03d}"
    date = datetime(2026, 11, 5) + timedelta(days=i)
    for j in range(3):
        records.append(make_txn(f"SPLIT-{i:03d}-{j:02d}",
                                f"SPLIT-INV-{i:03d}-{j:02d}",
                                vid, 85000, date + timedelta(hours=j),
                                po=po, split=True))

# Ten large payments to create behavioural-anomaly test cases.
for i in range(10):
    vid = f"V{i+1:03d}"
    date = datetime(2026, 11, 10)
    records.append(make_txn(f"ANOM-{i:03d}", f"ANOM-INV-{i:03d}",
                            vid, 450000 + i*10000, date, anomaly=True))

df = pd.DataFrame(records)
df["transaction_date"] = pd.to_datetime(df["transaction_date"])
df = df.sort_values("transaction_date").reset_index(drop=True)
out = Path(__file__).resolve().parent / "synthetic_transactions.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} transactions to {out}")
print("Ground-truth duplicate records:", int(df["ground_truth_duplicate"].sum()))
print("Ground-truth splitting records:", int(df["ground_truth_splitting"].sum()))
print("Ground-truth anomaly records:", int(df["ground_truth_anomaly"].sum()))
