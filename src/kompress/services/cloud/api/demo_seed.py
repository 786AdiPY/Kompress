"""Seed showcase runs into an empty local MLflow store for demo/preview deployments."""
from __future__ import annotations

import json
import os
from typing import Any

from kompress.engine.registry import mlflow_state


_DEMO_REPORTS: list[dict[str, Any]] = [
    {
        "status": mlflow_state.APPROVED,
        "report": {
            "model": "resnet50",
            "framework": "pytorch",
            "task": "multiclass_classification",
            "target_hardware": "cpu-generic",
            "base_model": {
                "path": "artifacts/resnet50/model.pt",
                "hash": "9e82f4a7c103b8d21e6a5d4f7b90c3124e8a7f6b5d4c3b2a1f0e9d8c7b6a5f4e",
                "size_kb": 100147.2,
                "mlflow_run_id": None,
            },
            "best_variant": {
                "name": "onnx_int8_static",
                "kind": "onnx",
                "format": "onnx-int8",
                "size_kb": 26214.4,
                "note": "static INT8 calibration",
            },
            "deltas": {
                "size_delta_pct": -73.82,
                "latency_ms_delta": -29.41,
                "speedup_vs_native": 3.42,
                "accuracy_delta": -0.004,
                "auc_delta": -0.001,
                "f1_delta": -0.003,
                "rmse_delta": None,
            },
            "variants": [
                {
                    "model": "native_pytorch",
                    "kind": "native",
                    "latency_ms": 41.58,
                    "model_size_kb": 100147.2,
                    "note": "uncompressed reference",
                    "accuracy": 0.761,
                    "f1": 0.758,
                    "auc": 0.942,
                    "speedup_vs_native": 1.0,
                },
                {
                    "model": "onnx_fp32",
                    "kind": "onnx",
                    "latency_ms": 28.94,
                    "model_size_kb": 99840.0,
                    "note": "baseline ONNX export",
                    "accuracy": 0.761,
                    "f1": 0.758,
                    "auc": 0.942,
                    "speedup_vs_native": 1.44,
                },
                {
                    "model": "onnx_int8_static",
                    "kind": "onnx",
                    "latency_ms": 12.17,
                    "model_size_kb": 26214.4,
                    "note": "static INT8 calibration",
                    "accuracy": 0.757,
                    "f1": 0.755,
                    "auc": 0.941,
                    "speedup_vs_native": 3.42,
                },
            ],
            "gate_passed": True,
            "gate_report": {
                "model": "resnet50",
                "baseline": "native_pytorch",
                "task": "multiclass_classification",
                "checks": [
                    {
                        "variant": "onnx_fp32",
                        "latency_ms": 28.94,
                        "speedup": 1.44,
                        "passed": True,
                        "acc_drop": 0.0,
                        "auc_drop": 0.0,
                    },
                    {
                        "variant": "onnx_int8_static",
                        "latency_ms": 12.17,
                        "speedup": 3.42,
                        "passed": True,
                        "acc_drop": 0.004,
                        "auc_drop": 0.001,
                    },
                ],
                "passed": True,
            },
        },
    },
    {
        "status": mlflow_state.APPROVED,
        "report": {
            "model": "house_price",
            "framework": "sklearn",
            "task": "regression",
            "target_hardware": "cpu-generic",
            "base_model": {
                "path": "artifacts/house_price/model.pkl",
                "hash": "a65e17f034c260a3f60a0b7411fbbdcde610346d11100eef0db96e8053208e40",
                "size_kb": 53888.8,
                "mlflow_run_id": None,
            },
            "best_variant": {
                "name": "onnx_fp32",
                "kind": "onnx",
                "format": "onnx-fp32",
                "size_kb": 29506.0,
                "note": "baseline (no compression)",
            },
            "deltas": {
                "size_delta_pct": -45.25,
                "latency_ms_delta": -115.507,
                "speedup_vs_native": 14.41,
                "accuracy_delta": None,
                "auc_delta": None,
                "f1_delta": None,
                "rmse_delta": -0.0031,
            },
            "variants": [
                {
                    "model": "native_sklearn",
                    "kind": "native",
                    "latency_ms": 124.118,
                    "model_size_kb": 53888.8,
                    "note": "uncompressed reference",
                    "rmse": 16600.1652,
                    "mae": 13211.4142,
                    "speedup_vs_native": 1.0,
                },
                {
                    "model": "onnx_fp32",
                    "kind": "onnx",
                    "latency_ms": 8.611,
                    "model_size_kb": 29506.0,
                    "note": "baseline (no compression)",
                    "rmse": 16600.1621,
                    "mae": 13211.4106,
                    "speedup_vs_native": 14.41,
                },
            ],
            "gate_passed": True,
            "gate_report": {
                "model": "house_price",
                "baseline": "native_sklearn",
                "task": "regression",
                "checks": [
                    {
                        "variant": "onnx_fp32",
                        "latency_ms": 8.611,
                        "speedup": 14.41,
                        "passed": True,
                        "rmse_rise": -0.0031,
                    },
                ],
                "passed": True,
            },
        },
    },
    {
        "status": mlflow_state.PENDING_APPROVAL,
        "report": {
            "model": "churn",
            "framework": "xgboost",
            "task": "binary_classification",
            "target_hardware": "cpu-generic",
            "base_model": {
                "path": "artifacts/churn/model.pkl",
                "hash": "4c230923387ab5a1766ba829943d467c8c31cce6f10a4a14694bea64142777af",
                "size_kb": 880.6,
                "mlflow_run_id": None,
            },
            "best_variant": {
                "name": "onnx_fp32",
                "kind": "onnx",
                "format": "onnx-fp32",
                "size_kb": 638.8,
                "note": "baseline (no compression)",
            },
            "deltas": {
                "size_delta_pct": -27.46,
                "latency_ms_delta": -0.92,
                "speedup_vs_native": 1.38,
                "accuracy_delta": 0.0,
                "auc_delta": 0.0,
                "f1_delta": 0.0,
                "rmse_delta": None,
            },
            "variants": [
                {
                    "model": "native_xgboost",
                    "kind": "native",
                    "latency_ms": 3.35,
                    "model_size_kb": 880.6,
                    "note": "uncompressed reference",
                    "accuracy": 0.97,
                    "f1": 0.8378,
                    "auc": 0.9902,
                    "speedup_vs_native": 1.0,
                },
                {
                    "model": "onnx_fp32",
                    "kind": "onnx",
                    "latency_ms": 2.43,
                    "model_size_kb": 638.8,
                    "note": "baseline (no compression)",
                    "accuracy": 0.97,
                    "f1": 0.8378,
                    "auc": 0.9902,
                    "speedup_vs_native": 1.38,
                },
            ],
            "gate_passed": True,
            "gate_report": {
                "model": "churn",
                "baseline": "native_xgboost",
                "task": "binary_classification",
                "checks": [
                    {
                        "variant": "onnx_fp32",
                        "latency_ms": 2.43,
                        "speedup": 1.38,
                        "passed": True,
                        "acc_drop": 0.0,
                        "auc_drop": 0.0,
                    },
                ],
                "passed": True,
            },
        },
    },
]


def seed_demo_runs_if_empty(tracking_uri: str, experiment: str, runs_dir: str) -> int:
    """Populate showcase runs when the tracking store has no UI runs yet."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    existing = mlflow_state.list_by_tag(
        source=mlflow_state.SOURCE_UI,
        experiment=experiment,
        tracking_uri=tracking_uri,
    )
    if existing:
        return 0

    seeded = 0
    for item in _DEMO_REPORTS:
        report = item["report"]
        model_name = report["model"]
        with mlflow.start_run(run_name=f"job-{model_name}") as run:
            run_id = run.info.run_id

        report_dir = os.path.join(runs_dir, run_id, "artifacts", model_name)
        os.makedirs(report_dir, exist_ok=True)
        with open(os.path.join(report_dir, "compression_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        mlflow_state.tag_run(
            run_id,
            source=mlflow_state.SOURCE_UI,
            status=item["status"],
            extra={
                "model": model_name,
                "framework": report["framework"],
                "target_hardware": report["target_hardware"],
                "best_variant": report["best_variant"]["name"],
                "size_delta_pct": str(report["deltas"]["size_delta_pct"]),
                "latency_ms_delta": str(report["deltas"]["latency_ms_delta"]),
            },
            tracking_uri=tracking_uri,
        )
        seeded += 1
    return seeded
