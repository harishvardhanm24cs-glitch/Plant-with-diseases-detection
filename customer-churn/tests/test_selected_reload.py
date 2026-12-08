"""Phase 5 verification of selected ConnectTel XGBoost pipeline reload and predictions."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def test_selected_churn_pipeline_fresh_process_reload():
    root = Path(__file__).resolve().parents[1]
    model_path = root / "models" / "selected_churn_model.joblib"
    meta_path = root / "reports" / "model_selection_metadata.json"
    assert model_path.exists() and model_path.stat().st_size > 0
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    thr = float(meta["selected_threshold"])

    script = (
        "import joblib, pandas as pd, numpy as np; "
        "from src.train_baselines import get_train_test_data; "
        f"pipe = joblib.load(r'{model_path}'); "
        f"_, _, X_test, y_test = get_train_test_data(r'{root / 'data' / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'}'); "
        "probs = pipe.predict_proba(X_test.iloc[:5])[:, 1]; "
        "assert probs.shape == (5,) and np.all((probs >= 0) & (probs <= 1)); "
        f"preds = (probs >= {thr}).astype(int); "
        "print('CHURN_RELOAD_OK', probs.round(4).tolist(), preds.tolist())"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(root), capture_output=True, text=True, check=True)
    assert "CHURN_RELOAD_OK" in proc.stdout
