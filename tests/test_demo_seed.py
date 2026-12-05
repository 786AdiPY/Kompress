"""Verify demo_seed populates showcase runs when the tracking store is empty."""
from fastapi.testclient import TestClient


def test_demo_seed_populates_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("API_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("KOMPRESS_SEED_DEMO", "1")

    import importlib
    import kompress.services.cloud.worker.executor as ex
    import kompress.services.cloud.api.app as app_mod

    importlib.reload(ex)
    importlib.reload(app_mod)

    with TestClient(app_mod.app) as client:
        runs = client.get("/api/runs").json()["runs"]
        models = {r["model"] for r in runs}
        assert {
            "resnet50",
            "house_price",
            "churn",
            "fraud_anomaly_lgbm",
            "yolov8n_vision",
            "distilbert_intent",
        }.issubset(models)
        for r in runs:
            rep = client.get(f"/api/runs/{r['run_id']}/report")
            assert rep.status_code == 200
