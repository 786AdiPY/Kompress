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
    {
        "status": mlflow_state.APPROVED,
        "report": {
            "model": "fraud_anomaly_lgbm",
            "framework": "lightgbm",
            "task": "binary_classification",
            "target_hardware": "cpu-generic",
            "base_model": {
                "path": "artifacts/fraud_anomaly_lgbm/model.pkl",
                "hash": "7c41b8e2f0a193d4e5b6c7a890123456789abcdef0123456789abcdef0123456",
                "size_kb": 14200.0,
                "mlflow_run_id": None,
            },
            "best_variant": {
                "name": "onnx_int8_dynamic",
                "kind": "onnx",
                "format": "onnx-int8",
                "size_kb": 5907.2,
                "note": "dynamic INT8 quantization",
            },
            "deltas": {
                "size_delta_pct": -58.4,
                "latency_ms_delta": -3.12,
                "speedup_vs_native": 2.65,
                "accuracy_delta": -0.001,
                "auc_delta": -0.0005,
                "f1_delta": -0.002,
                "rmse_delta": None,
            },
            "variants": [
                {
                    "model": "native_lightgbm",
                    "kind": "native",
                    "latency_ms": 5.01,
                    "model_size_kb": 14200.0,
                    "note": "uncompressed reference",
                    "accuracy": 0.992,
                    "f1": 0.914,
                    "auc": 0.9965,
                    "speedup_vs_native": 1.0,
                },
                {
                    "model": "onnx_fp32",
                    "kind": "onnx",
                    "latency_ms": 2.84,
                    "model_size_kb": 13850.0,
                    "note": "baseline ONNX export",
                    "accuracy": 0.992,
                    "f1": 0.914,
                    "auc": 0.9965,
                    "speedup_vs_native": 1.76,
                },
                {
                    "model": "onnx_int8_dynamic",
                    "kind": "onnx",
                    "latency_ms": 1.89,
                    "model_size_kb": 5907.2,
                    "note": "dynamic INT8 quantization",
                    "accuracy": 0.991,
                    "f1": 0.912,
                    "auc": 0.996,
                    "speedup_vs_native": 2.65,
                },
            ],
            "gate_passed": True,
            "gate_report": {
                "model": "fraud_anomaly_lgbm",
                "baseline": "native_lightgbm",
                "task": "binary_classification",
                "checks": [
                    {
                        "variant": "onnx_fp32",
                        "latency_ms": 2.84,
                        "speedup": 1.76,
                        "passed": True,
                        "acc_drop": 0.0,
                        "auc_drop": 0.0,
                    },
                    {
                        "variant": "onnx_int8_dynamic",
                        "latency_ms": 1.89,
                        "speedup": 2.65,
                        "passed": True,
                        "acc_drop": 0.001,
                        "auc_drop": 0.0005,
                    },
                ],
                "passed": True,
            },
        },
    },
    {
        "status": mlflow_state.APPROVED,
        "report": {
            "model": "yolov8n_vision",
            "framework": "pytorch",
            "task": "multiclass_classification",
            "target_hardware": "nvidia-gpu",
            "base_model": {
                "path": "artifacts/yolov8n_vision/model.pt",
                "hash": "3b91f2e4d6c8a0123456789abcdef0123456789abcdef0123456789abcdef012",
                "size_kb": 12800.0,
                "mlflow_run_id": None,
            },
            "best_variant": {
                "name": "trt_int8",
                "kind": "tensorrt",
                "format": "tensorrt",
                "size_kb": 4032.0,
                "note": "TensorRT INT8 engine",
            },
            "deltas": {
                "size_delta_pct": -68.5,
                "latency_ms_delta": -11.4,
                "speedup_vs_native": 3.85,
                "accuracy_delta": -0.005,
                "auc_delta": -0.002,
                "f1_delta": -0.004,
                "rmse_delta": None,
            },
            "variants": [
                {
                    "model": "native_pytorch",
                    "kind": "native",
                    "latency_ms": 15.4,
                    "model_size_kb": 12800.0,
                    "note": "uncompressed reference",
                    "accuracy": 0.884,
                    "f1": 0.879,
                    "auc": 0.968,
                    "speedup_vs_native": 1.0,
                },
                {
                    "model": "onnx_fp32",
                    "kind": "onnx",
                    "latency_ms": 9.8,
                    "model_size_kb": 12480.0,
                    "note": "baseline ONNX export",
                    "accuracy": 0.884,
                    "f1": 0.879,
                    "auc": 0.968,
                    "speedup_vs_native": 1.57,
                },
                {
                    "model": "trt_int8",
                    "kind": "tensorrt",
                    "latency_ms": 4.0,
                    "model_size_kb": 4032.0,
                    "note": "TensorRT INT8 engine",
                    "accuracy": 0.879,
                    "f1": 0.875,
                    "auc": 0.966,
                    "speedup_vs_native": 3.85,
                },
            ],
            "gate_passed": True,
            "gate_report": {
                "model": "yolov8n_vision",
                "baseline": "native_pytorch",
                "task": "multiclass_classification",
                "checks": [
                    {
                        "variant": "onnx_fp32",
                        "latency_ms": 9.8,
                        "speedup": 1.57,
                        "passed": True,
                        "acc_drop": 0.0,
                        "auc_drop": 0.0,
                    },
                    {
                        "variant": "trt_int8",
                        "latency_ms": 4.0,
                        "speedup": 3.85,
                        "passed": True,
                        "acc_drop": 0.005,
                        "auc_drop": 0.002,
                    },
                ],
                "passed": True,
            },
        },
    },
    {
        "status": mlflow_state.PENDING_APPROVAL,
        "report": {
            "model": "distilbert_intent",
            "framework": "pytorch",
            "task": "multiclass_classification",
            "target_hardware": "arm-npu",
            "base_model": {
                "path": "artifacts/distilbert_intent/model.pt",
                "hash": "5f8e7d6c5b4a392817263544536271809abcdef0123456789abcdef012345678",
                "size_kb": 268000.0,
                "mlflow_run_id": None,
            },
            "best_variant": {
                "name": "onnx_int8_static",
                "kind": "onnx",
                "format": "onnx-int8",
                "size_kb": 77184.0,
                "note": "static INT8 calibration",
            },
            "deltas": {
                "size_delta_pct": -71.2,
                "latency_ms_delta": -42.3,
                "speedup_vs_native": 2.94,
                "accuracy_delta": -0.006,
                "auc_delta": -0.002,
                "f1_delta": -0.005,
                "rmse_delta": None,
            },
            "variants": [
                {
                    "model": "native_pytorch",
                    "kind": "native",
                    "latency_ms": 64.1,
                    "model_size_kb": 268000.0,
                    "note": "uncompressed reference",
                    "accuracy": 0.931,
                    "f1": 0.928,
                    "auc": 0.985,
                    "speedup_vs_native": 1.0,
                },
                {
                    "model": "onnx_fp32",
                    "kind": "onnx",
                    "latency_ms": 44.8,
                    "model_size_kb": 264500.0,
                    "note": "baseline ONNX export",
                    "accuracy": 0.931,
                    "f1": 0.928,
                    "auc": 0.985,
                    "speedup_vs_native": 1.43,
                },
                {
                    "model": "onnx_int8_static",
                    "kind": "onnx",
                    "latency_ms": 21.8,
                    "model_size_kb": 77184.0,
                    "note": "static INT8 calibration",
                    "accuracy": 0.925,
                    "f1": 0.923,
                    "auc": 0.983,
                    "speedup_vs_native": 2.94,
                },
            ],
            "gate_passed": True,
            "gate_report": {
                "model": "distilbert_intent",
                "baseline": "native_pytorch",
                "task": "multiclass_classification",
                "checks": [
                    {
                        "variant": "onnx_fp32",
                        "latency_ms": 44.8,
                        "speedup": 1.43,
                        "passed": True,
                        "acc_drop": 0.0,
                        "auc_drop": 0.0,
                    },
                    {
                        "variant": "onnx_int8_static",
                        "latency_ms": 21.8,
                        "speedup": 2.94,
                        "passed": True,
                        "acc_drop": 0.006,
                        "auc_drop": 0.002,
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
