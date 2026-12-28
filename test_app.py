"""Run with: python -m pytest -q"""
import subprocess
import sys
from pathlib import Path

from sklearn.datasets import load_digits

import app as app_module


def client():
    if not Path("model.joblib").exists():
        subprocess.run([sys.executable, "train.py"], check=True)
    return app_module.app.test_client()


def test_predict_accuracy_on_dataset_samples():
    c = client()
    d = load_digits()
    right = 0
    n = 100
    for i in range(n):
        r = c.post("/predict", json={"pixels": d.data[i].tolist()})
        assert r.status_code == 200
        right += r.get_json()["digit"] == int(d.target[i])
    assert right / n > 0.95


def test_bad_inputs_rejected():
    c = client()
    assert c.post("/predict", json={"pixels": [0] * 10}).status_code == 400
    assert c.post("/predict", json={"pixels": [99] * 64}).status_code == 400
    assert c.post("/predict", data="nope").status_code == 400


def test_index_page():
    assert b"canvas" in client().get("/").data
