from __future__ import annotations

import json
import random
from typing import Any, Dict

import streamlit as st

from src.schemas import TransactionInput
from src.service import FraudService

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon=":credit_card:", layout="wide")
st.title("Fraud Detector (PaySim/Fraud.csv)")
st.caption("Real-time fraud scoring for step/type/balance transaction data.")


@st.cache_resource
def get_service() -> FraudService:
    service = FraudService()
    _ = service.bundle
    return service


def default_payload() -> Dict[str, Any]:
    return {
        "step": 1,
        "type": "PAYMENT",
        "amount": 9839.64,
        "nameOrig": "C1231006815",
        "oldbalanceOrg": 170136.0,
        "newbalanceOrig": 160296.36,
        "nameDest": "M1979787155",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "isFlaggedFraud": 0,
    }


def risk_color(risk: str) -> str:
    return {"Low": "#166534", "Medium": "#92400e", "High": "#991b1b"}.get(risk, "#1f2937")


def render_manual_input() -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    col1, col2, col3 = st.columns(3)
    with col1:
        payload["step"] = st.number_input("step (0-743)", min_value=0, max_value=743, value=1)
    with col2:
        payload["type"] = st.selectbox("type", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], index=0)
    with col3:
        payload["amount"] = st.number_input("amount", min_value=0.0, value=1000.0, step=100.0)

    col4, col5 = st.columns(2)
    with col4:
        payload["nameOrig"] = st.text_input("nameOrig", value="C1231006815")
        payload["oldbalanceOrg"] = st.number_input("oldbalanceOrg", min_value=0.0, value=10000.0)
        payload["newbalanceOrig"] = st.number_input("newbalanceOrig", min_value=0.0, value=9000.0)
    with col5:
        payload["nameDest"] = st.text_input("nameDest", value="M1979787155")
        payload["oldbalanceDest"] = st.number_input("oldbalanceDest", min_value=0.0, value=0.0)
        payload["newbalanceDest"] = st.number_input("newbalanceDest", min_value=0.0, value=0.0)

    payload["isFlaggedFraud"] = st.selectbox("isFlaggedFraud", [0, 1], index=0)
    return payload


def render_json_input():
    raw = st.text_area("Transaction JSON", value=json.dumps(default_payload(), indent=2), height=340)
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"


def render_prediction(service: FraudService, payload: Dict[str, Any]) -> None:
    tx = TransactionInput(**payload)
    result = service.predict(tx)
    color = risk_color(result.risk_level)
    st.markdown(f"<h3 style='color:{color};'>Risk Level: {result.risk_level}</h3>", unsafe_allow_html=True)
    st.json(result.model_dump())


def _random_tx(idx: int) -> Dict[str, Any]:
    tx = default_payload()
    tx["step"] = int(idx % 744)
    tx["type"] = random.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"])
    tx["amount"] = round(random.uniform(1, 300000), 2)
    tx["nameOrig"] = f"C{random.randint(1000000000, 1999999999)}"
    tx["nameDest"] = random.choice(
        [f"C{random.randint(1000000000, 1999999999)}", f"M{random.randint(1000000000, 1999999999)}"]
    )
    tx["oldbalanceOrg"] = round(random.uniform(0, 3000000), 2)
    tx["newbalanceOrig"] = max(0.0, round(tx["oldbalanceOrg"] - tx["amount"] + random.uniform(-2000, 2000), 2))
    tx["oldbalanceDest"] = round(random.uniform(0, 5000000), 2)
    tx["newbalanceDest"] = max(0.0, round(tx["oldbalanceDest"] + tx["amount"] + random.uniform(-2000, 2000), 2))
    tx["isFlaggedFraud"] = 1 if tx["amount"] > 200000 else 0
    return tx


def simulation_panel(service: FraudService) -> None:
    st.subheader("Realtime Simulation")
    transactions = st.slider("Number of simulated transactions", min_value=10, max_value=200, value=30)
    if st.button("Run Simulation"):
        rows = []
        for i in range(transactions):
            tx = _random_tx(i)
            prediction = service.predict(TransactionInput(**tx))
            rows.append(
                {
                    "idx": i + 1,
                    "type": tx["type"],
                    "amount": tx["amount"],
                    "probability": prediction.probability,
                    "risk": prediction.risk_level,
                    "label": prediction.prediction_label,
                }
            )
        st.dataframe(rows, use_container_width=True)


def main() -> None:
    try:
        service = get_service()
    except FileNotFoundError:
        st.error("Model artifacts are missing. Run `python train.py --data-path data/Fraud.csv` first.")
        st.stop()

    bundle = service.bundle
    st.info(
        f"Model: `{bundle.selected_model_name}` | Threshold: `{bundle.decision_threshold:.4f}` | "
        f"Trained at: `{bundle.trained_at_utc}`"
    )
    with st.expander("Model Metrics & Hyperparameters"):
        st.json({"metrics": bundle.all_metrics, "best_params": bundle.best_params})

    tab_score, tab_sim = st.tabs(["Single Transaction", "Realtime Simulation"])
    with tab_score:
        mode = st.radio("Input Mode", ["Manual Form", "JSON"], horizontal=True)
        if mode == "Manual Form":
            payload = render_manual_input()
            error = None
        else:
            payload, error = render_json_input()
        if error:
            st.error(error)
            st.stop()
        if st.button("Check Fraud", type="primary"):
            try:
                render_prediction(service, payload)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    with tab_sim:
        simulation_panel(service)


if __name__ == "__main__":
    main()

