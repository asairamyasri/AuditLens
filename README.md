# AuditLens
**Intelligent Financial Audit & Investigation Assistant**

A demonstration MVP that analyzes financial transaction records and turns potential risk indicators into evidence-backed investigation cases.

## Features
- CSV / Excel upload and data-quality validation
- Potential duplicate-payment detection (invoice blocking, vendor identity, RapidFuzz)
- Potential payment-splitting detection (vendor / purchase-order grouping and rolling time windows)
- Unsupervised behavioural anomaly ranking (Isolation Forest)
- Robust statistical outlier comparison (median absolute deviation)
- Optional shared-bank-account relationship analysis (NetworkX)
- Explainable heuristic prioritization and grouped investigation cases
- Streamlit dashboard, transaction explorer and CSV exports

**Important:** This is an educational prototype. It does not determine fraud, wrongdoing or intent. Flags are leads for human review. The score is a prioritization heuristic, not a probability of fraud. Synthetic test performance is not evidence of real-world detection accuracy.

## Run on Ubuntu
```bash
cd AuditLens_Complete
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Regenerate synthetic data
```bash
python data/generate_data.py
```

## Run tests
```bash
python -m unittest discover -s tests -v
```

## Required input columns
`transaction_id`, `invoice_id`, `vendor_id`, `vendor_name`, `amount`, `transaction_date`, `approval_limit`, `purchase_order_id`

Optional columns: `employee_id`, `bank_account`, `department`.

Ground-truth columns in the included synthetic data are for evaluation only and are excluded from detector/model inputs.

## Modules
- `data_processor.py`: schema checks, cleaning, normalization
- `duplicate_detector.py`: blocked candidate generation and fuzzy evidence scoring
- `splitting_detector.py`: rolling-window aggregation by vendor / PO
- `anomaly_detector.py`: Isolation Forest and robust MAD outlier scores
- `relationship_analyzer.py`: shared bank-account graph indicators
- `risk_scoring.py`: transparent heuristic scoring
- `case_generator.py`: group findings into vendor-level cases
- `ai_explainer.py`: deterministic evidence-based explanations (no API key required)

## Limitations
- Duplicate candidate generation currently blocks on normalized invoice ID; invoice typos may be missed.
- Splitting patterns are indicators, not proof of intentional threshold avoidance.
- Isolation Forest depends on feature design and dataset composition.
- Shared bank accounts can be legitimate.
- Validate on representative, authorized data before real-world use.
