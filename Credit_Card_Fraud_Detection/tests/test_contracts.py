from __future__ import annotations

from src.schemas import TransactionInput


def test_risk_level_boundaries() -> None:
    pytest = __import__("pytest")
    try:
        from src.model import risk_level
    except ModuleNotFoundError:
        pytest.skip("imblearn not installed in test environment")

    assert risk_level(0.0) == "Low"
    assert risk_level(0.2999) == "Low"
    assert risk_level(0.3) == "Medium"
    assert risk_level(0.6999) == "Medium"
    assert risk_level(0.7) == "High"


def test_transaction_schema_valid() -> None:
    payload = {
        "step": 1,
        "type": "PAYMENT",
        "amount": 10.0,
        "nameOrig": "C1234567890",
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 90.0,
        "nameDest": "M1234567890",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "isFlaggedFraud": 0,
    }
    tx = TransactionInput(**payload)
    assert tx.amount == 10.0
