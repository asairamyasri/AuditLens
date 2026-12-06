
import pandas as pd

from modules.data_processor import (
    preprocess_transactions,
    get_analysis_data
)
from modules.duplicate_detector import detect_duplicate_payments
from modules.splitting_detector import detect_payment_splitting
from modules.anomaly_detector import detect_behavioural_anomalies
from modules.relationship_analyzer import analyze_shared_bank_accounts
from modules.risk_scoring import build_risk_scores
from modules.case_generator import generate_investigation_cases


# 1. Load and preprocess data
raw = pd.read_csv("data/synthetic_transactions.csv")

clean, quality = preprocess_transactions(raw)
analysis = get_analysis_data(clean)

print("\n========== DATA PREPROCESSING ==========")
print(quality)


# 2. Duplicate detection
duplicates = detect_duplicate_payments(analysis)

planted_duplicates = set(
    clean.loc[
        clean["ground_truth_duplicate"],
        "transaction_id"
    ]
)

detected_duplicates = set()

if not duplicates.empty:
    detected_duplicates.update(
        duplicates["transaction_id_1"]
    )
    detected_duplicates.update(
        duplicates["transaction_id_2"]
    )

duplicate_hits = len(planted_duplicates & detected_duplicates)

print("\n========== DUPLICATE DETECTOR ==========")
print("Candidate pairs:", len(duplicates))
print("Planted records:", len(planted_duplicates))
print("Planted records detected:", duplicate_hits)
print("Recall:", round(
    duplicate_hits / len(planted_duplicates) * 100, 2
), "%")


# 3. Payment splitting detection
splitting = detect_payment_splitting(
    analysis,
    window_hours=24
)

planted_splitting = set(
    clean.loc[
        clean["ground_truth_splitting"],
        "transaction_id"
    ]
)

detected_splitting = set()

if not splitting.empty:
    for ids in splitting["transaction_ids"]:
        detected_splitting.update(ids)

splitting_hits = len(
    planted_splitting & detected_splitting
)

print("\n========== SPLITTING DETECTOR ==========")
print("Patterns found:", len(splitting))
print("Planted records:", len(planted_splitting))
print("Planted records detected:", splitting_hits)
print("Recall:", round(
    splitting_hits / len(planted_splitting) * 100, 2
), "%")


# 4. Isolation Forest + Robust Z-score
anomalies = detect_behavioural_anomalies(
    analysis,
    contamination=0.02
)

planted_anomalies = set(
    clean.loc[
        clean["ground_truth_anomaly"],
        "transaction_id"
    ]
)

detected_anomalies = set()

if not anomalies.empty:
    detected_anomalies = set(
        anomalies["transaction_id"]
    )

anomaly_hits = len(
    planted_anomalies & detected_anomalies
)

print("\n========== ANOMALY DETECTOR ==========")
print("Anomalies flagged:", len(anomalies))
print("Planted anomalies:", len(planted_anomalies))
print("Planted anomalies detected:", anomaly_hits)
print("Recall:", round(
    anomaly_hits / len(planted_anomalies) * 100, 2
), "%")


# 5. Relationship analysis
# First test the original dataset.
graph, shared = analyze_shared_bank_accounts(analysis)

print("\n========== RELATIONSHIP ANALYSIS ==========")
print("Graph nodes:", graph.number_of_nodes())
print("Graph edges:", graph.number_of_edges())
print("Shared bank accounts:", len(shared))

# Create a controlled shared-account test.
relationship_test = analysis.copy()

vendor_a = relationship_test["vendor_id"].iloc[0]
vendor_b = relationship_test[
    relationship_test["vendor_id"] != vendor_a
]["vendor_id"].iloc[0]

account_a = relationship_test.loc[
    relationship_test["vendor_id"] == vendor_a,
    "bank_account"
].iloc[0]

relationship_test.loc[
    relationship_test["vendor_id"] == vendor_b,
    "bank_account"
] = account_a

test_graph, test_shared = analyze_shared_bank_accounts(
    relationship_test
)

print("Controlled shared-account test findings:", len(test_shared))


# 6. Risk scoring
risk_scores = build_risk_scores(
    duplicates,
    splitting,
    anomalies
)

print("\n========== RISK SCORING ==========")
print("Transactions receiving scores:", len(risk_scores))

if not risk_scores.empty:
    print(risk_scores.head(10).to_string(index=False))


# 7. Investigation case generation
cases = generate_investigation_cases(
    duplicates,
    splitting,
    anomalies,
    risk_scores
)

print("\n========== INVESTIGATION CASES ==========")
print("Total cases generated:", len(cases))

if not cases.empty:
    print(
        cases[
            [
                "case_id",
                "vendor_name",
                "finding_types",
                "case_priority_score",
                "priority"
            ]
        ].to_string(index=False)
    )

    print("\nCases containing splitting findings:")
    print(
        cases[
            cases["finding_types"].str.contains(
                "splitting",
                case=False
            )
        ][["case_id", "vendor_name", "finding_types"]]
    )


# 8. Basic pipeline checks
assert len(clean) == 5060
assert duplicate_hits == 20
assert splitting_hits == 30
assert len(splitting) == 10
assert len(test_shared) >= 1
assert not cases.empty

print("\nALL CORE PIPELINE CHECKS PASSED!")
