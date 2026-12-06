import unittest
import pandas as pd

from modules.data_processor import preprocess_transactions, get_analysis_data
from modules.duplicate_detector import detect_duplicate_payments
from modules.splitting_detector import detect_payment_splitting

class AuditLensTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            {"transaction_id":"A1","invoice_id":"INV-1","vendor_id":"V1",
             "vendor_name":"ABC Traders","vendor_name_normalized":"abc traders",
             "amount":50000,"transaction_date":"2026-11-01",
             "approval_limit":100000,"purchase_order_id":"PO1"},
            {"transaction_id":"A2","invoice_id":"INV-1","vendor_id":"V1",
             "vendor_name":"ABC Traders Pvt Ltd","vendor_name_normalized":"abc traders pvt ltd",
             "amount":50000,"transaction_date":"2026-11-02",
             "approval_limit":100000,"purchase_order_id":"PO1"},
            {"transaction_id":"S1","invoice_id":"SINV1","vendor_id":"V2",
             "vendor_name":"XYZ Services","vendor_name_normalized":"xyz services",
             "amount":85000,"transaction_date":"2026-11-03",
             "approval_limit":100000,"purchase_order_id":"SPO"},
            {"transaction_id":"S2","invoice_id":"SINV2","vendor_id":"V2",
             "vendor_name":"XYZ Services","vendor_name_normalized":"xyz services",
             "amount":85000,"transaction_date":pd.Timestamp("2026-11-03 02:00"),
             "approval_limit":100000,"purchase_order_id":"SPO"},
        ])

    def test_duplicate_detector(self):
        result = detect_duplicate_payments(self.df)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["transaction_id_1"], "A1")

    def test_splitting_detector(self):
        result = detect_payment_splitting(self.df, window_hours=24)
        self.assertGreaterEqual(len(result), 1)
        self.assertEqual(float(result.iloc[0]["combined_amount"]), 170000.0)

if __name__ == "__main__":
    unittest.main()
