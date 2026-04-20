# Fraud Detection Project (PaySim `Fraud.csv`)

This project predicts transaction fraud using:
- `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFlaggedFraud`
- Output: class (`Fraud/Not Fraud`), probability, risk level.

## 1. Version Fix (important)

Your Colab model was trained with `scikit-learn 1.6.1`.  
Install matching versions locally to avoid `InconsistentVersionWarning`:

```bash
python -m pip install --upgrade scikit-learn==1.6.1 imbalanced-learn==0.12.4
```

Or install all pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

## 2. Project Setup

Put dataset in:
- `data/Fraud.csv`

Train model:

```bash
python train.py --data-path data/Fraud.csv --max-rows 800000 --legit-to-fraud-ratio 20
```

Output artifacts:
- `artifacts/fraud_model.joblib`
- `artifacts/metrics.json`

If you trained in Colab, copy your downloaded artifacts into the same `artifacts/` folder.

## 3. Run Locally

Streamlit UI:

```bash
streamlit run app.py
```

FastAPI service:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

## 4. API Example

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
  -ContentType "application/json" `
  -InFile .\examples\sample_transaction.json
```

## 5. Easy Streamlit Deployment

1. Push this folder to GitHub.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create new app:
   - Repository: your repo
   - Branch: main
   - Main file path: `app.py`
4. Ensure these files are committed:
   - `requirements.txt`
   - `runtime.txt`
   - `.streamlit/config.toml`
5. Add your model files:
   - Best option: commit `artifacts/fraud_model.joblib` and `artifacts/metrics.json` (if size permits), or download from cloud storage at startup.
6. Deploy.

## 6. Docker (optional)

```bash
docker compose up --build
```

UI: `http://localhost:8501`  
API docs: `http://localhost:8000/docs`

