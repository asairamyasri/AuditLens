def explain_case(case):
    """Deterministic, evidence-grounded explanation; no external LLM required."""
    evidence = case.get("evidence", [])
    types = case.get("finding_types", "risk indicators")
    lines = [
        f"AuditLens grouped {len(evidence)} finding(s) for {case.get('vendor_name', 'this vendor')}.",
        f"Detected indicator categories: {types}.",
        "These indicators are review leads and do not establish fraud or intent.",
        "Evidence recorded by the system:"
    ]
    lines.extend([f"- {item}" for item in evidence])
    lines.append("Suggested next step: verify invoices, purchase orders, delivery evidence, approval records and vendor master data.")
    return "\n".join(lines)
