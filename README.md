
# Real-Time Loan Risk MLOps (DVC + MLflow + Feature Store)

## 1) Setup
```bash
python -m venv .venv
# Windows: .venv\Scriptsctivate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2) (Optional) Initialize Git & DVC
```bash
git init
dvc init
```

## 3) Build Offline Features (training snapshot)
```bash
python -m src.build_offline_features
```

## 4) Split data (persisted & DVC-tracked)
```bash
python -m src.split_data
```

## 5) Train (MLflow experiment `loan_risk`)
```bash
python -m src.train
```

## 6) Register best & promote to Production
```bash
python -m src.register_best
```

## 7) Build Online Feature Store (SQLite)
```bash
python -m src.build_online_store
```

## 8) Real-time Inference
```bash
python -m src.predict --applicant_id A001
```

## 9) Drift Detection (Offline vs Live)
```bash
python -m src.drift_check
```

## 10) MLflow UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root mlartifacts --port 5000
# open http://127.0.0.1:5000
```

Notes:
- Experiment: `loan_risk`, registered model: `loan_risk_model`.
- Online inference uses SQLite features, not raw events.
