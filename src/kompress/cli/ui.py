"""Kompress CLI user interface rendering and interactive workflows."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Any

from kompress.cli.banner import (
    TAGLINE,
    TURQUOISE,
    get_plain_banner,
    render_rich_banner,
)

VERSION = "0.1.0"


def get_system_info() -> dict[str, str]:
    """Inspect environment, hardware accelerators, and storage configuration."""
    # PyTorch & Accelerators
    torch_info = "Not installed"
    accel_info = "CPU only"
    try:
        import torch
        torch_info = f"v{torch.__version__}"
        if torch.cuda.is_available():
            accel_info = f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            accel_info = "Apple MPS (Metal)"
    except ImportError:
        pass

    # ONNX Runtime
    ort_info = "Not installed"
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        prov_summary = ", ".join(p.replace("ExecutionProvider", "") for p in providers[:3])
        ort_info = f"v{ort.__version__} ({prov_summary})"
    except ImportError:
        pass

    # MLflow & Storage
    mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "local (./mlruns)")
    s3_url = os.environ.get("S3_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT_URL") or "local filesystem"
    queue_url = os.environ.get("KOMPRESS_QUEUE", "filesystem (./queue)")

    return {
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
        "torch": torch_info,
        "accel": accel_info,
        "onnxruntime": ort_info,
        "mlflow": mlflow_uri,
        "objstore": s3_url,
        "queue": queue_url,
    }


def render_ui(interactive: bool | None = None) -> None:
    """Render the full Kompress CLI UI."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        from rich.columns import Columns
        from rich.box import ROUNDED, SIMPLE_HEAVY

        console = Console()
        console.clear()
        console.print(render_rich_banner(VERSION))

        sys_info = get_system_info()

        # System & Platform Panel
        sys_table = Table(show_header=False, box=None, padding=(0, 1))
        sys_table.add_column("Key", style=f"bold {TURQUOISE}")
        sys_table.add_column("Value", style="white")

        sys_table.add_row("Operating System", sys_info["platform"])
        sys_table.add_row("Python Runtime", sys_info["python"])
        sys_table.add_row("Hardware Compute", sys_info["accel"])
        sys_table.add_row("PyTorch Engine", sys_info["torch"])
        sys_table.add_row("ONNX Runtime", sys_info["onnxruntime"])
        sys_table.add_row("MLflow Registry", sys_info["mlflow"])
        sys_table.add_row("Storage Backend", sys_info["objstore"])
        sys_table.add_row("Task Queue", sys_info["queue"])

        sys_panel = Panel(
            sys_table,
            title="[bold bright_green]Platform & Environment[/bold bright_green]",
            border_style="green",
            box=ROUNDED,
        )

        # Available Operations Panel
        ops_table = Table(show_header=False, box=None, padding=(0, 1))
        ops_table.add_column("Operation", style=f"bold {TURQUOISE}")
        ops_table.add_column("Details", style="white")

        ops_table.add_row(
            "Model Compression",
            "Quantize & compress models across frameworks\n"
            "[dim]FP16, INT8 Dynamic, INT8 Static Calibration, TensorRT[/dim]",
        )
        ops_table.add_row(
            "Hardware Benchmarking",
            "Measure latency (ms), size reduction & speedup\n"
            "[dim]Evaluates native vs compressed variants on target device[/dim]",
        )
        ops_table.add_row(
            "Device Export",
            "Produce deployable runtime formats\n"
            "[dim]ONNX Runtime (CPU/Edge), TensorRT (GPU), TFLite (ARM), CoreML[/dim]",
        )

        ops_panel = Panel(
            ops_table,
            title=f"[bold {TURQUOISE}]Available Operations[/bold {TURQUOISE}]",
            border_style=TURQUOISE,
            box=ROUNDED,
        )

        console.print(Columns([sys_panel, ops_panel], expand=True))

        # Hardware targets summary
        print_hardware_table(console)

        # Quick Actions or Menu
        is_tty = sys.stdin.isatty() if interactive is None else interactive
        if is_tty:
            run_interactive_loop(console)
        else:
            print_quick_commands(console)

    except ImportError:
        render_plain_ui()


def print_hardware_table(console: Any) -> None:
    """Print the table of hardware targets and mapped compression methods."""
    from rich.table import Table
    from rich.box import ROUNDED

    try:
        from kompress.engine.common.hardware import HARDWARE_COMPRESSORS
        from kompress.engine.export import HARDWARE_FORMAT
    except Exception:
        HARDWARE_COMPRESSORS = {
            "cpu-generic": ["onnx_fp32", "onnx_int8_dynamic", "onnx_int8_static"],
            "nvidia-gpu": ["onnx_fp32", "trt_int8"],
            "sony-imx500": ["onnx_fp32", "onnx_int8_static"],
            "arm-npu": ["onnx_fp32", "onnx_int8_static"],
        }
        HARDWARE_FORMAT = {
            "cpu-generic": "onnx",
            "arm-npu": "tflite",
            "sony-imx500": "onnx",
            "nvidia-gpu": "tensorrt",
        }

    table = Table(
        title="Hardware Deployment Targets & Automated Techniques",
        title_style=f"bold {TURQUOISE}",
        box=ROUNDED,
        border_style=TURQUOISE,
        header_style=f"bold white on dark_green",
    )
    table.add_column("Target ID", style=f"bold {TURQUOISE}", width=16)
    table.add_column("Applicable Compressors", style="white")
    table.add_column("Target Device Export", style="bright_yellow", width=18)
    table.add_column("Optimization Strategy", style="dim", width=28)

    descriptions = {
        "cpu-generic": "x86/ARM CPU without GPU; ONNX Runtime INT8 quantization",
        "nvidia-gpu": "NVIDIA TensorRT INT8 GPU engine with FP32 fallback",
        "sony-imx500": "Intelligent vision sensor NPU static quantization",
        "arm-npu": "Mobile & Edge accelerator static INT8 quantization",
    }

    for target, compressors in HARDWARE_COMPRESSORS.items():
        comp_str = " → ".join(f"[bold]{c}[/bold]" for c in compressors)
        export_fmt = HARDWARE_FORMAT.get(target, "onnx")
        desc = descriptions.get(target, "Automated hardware compression")
        table.add_row(target, comp_str, export_fmt.upper(), desc)

    console.print(table)


def print_quick_commands(console: Any) -> None:
    """Print non-interactive CLI usage help."""
    from rich.panel import Panel

    commands_md = (
        f"[bold {TURQUOISE}]Available CLI Operations:[/bold {TURQUOISE}]\n"
        "  • [yellow]kompress[/yellow]                     Open interactive CLI dashboard (/command mode)\n"
        "  • [yellow]kompress ops[/yellow]                 View all platform operations & /commands\n"
        "  • [yellow]kompress run --job <job.yaml>[/yellow] Execute a model compression job manifest\n"
        "  • [yellow]kompress targets[/yellow]             List supported hardware deployment targets & compressors\n"
        "  • [yellow]kompress check[/yellow]               Run platform diagnostics & health checks\n"
        "  • [yellow]kompress test[/yellow]                Run platform smoke verification test\n"
        "  • [yellow]kompress info[/yellow]                Inspect compute acceleration & environment\n"
    )
    console.print(Panel(commands_md, border_style=TURQUOISE, title="Operations Reference"))


def print_system_info_table(console: Any) -> None:
    """Print the system & platform environment table."""
    from rich.table import Table
    from rich.box import ROUNDED

    info = get_system_info()
    table = Table(
        title="System & Platform Environment",
        title_style=f"bold {TURQUOISE}",
        box=ROUNDED,
        border_style=TURQUOISE,
    )
    table.add_column("Property", style=f"bold {TURQUOISE}")
    table.add_column("Value", style="white")
    for k, v in info.items():
        table.add_row(k.replace("_", " ").title(), str(v))
    console.print(table)


SLASH_COMMANDS: list[tuple[str, str, str]] = [
    ("/ops", "View all platform operations & slash commands", "kompress ops"),
    ("/info", "Display system, hardware & runtime environment", "kompress info"),
    ("/targets", "List hardware deployment targets & compressors", "kompress targets"),
    ("/check", "Run platform diagnostics & dependency health check", "kompress check"),
    ("/test", "Run end-to-end platform smoke test", "kompress test"),
    ("/guide", "View sample compression job manifest (job.yaml)", "—"),
    ("/run <job.yaml>", "Execute a model compression job manifest", "kompress run -j <job.yaml>"),
    ("/refresh", "Clear screen and refresh the dashboard view", "—"),
    ("/quit", "Exit the Kompress interactive CLI (also /exit, q)", "—"),
]


def print_all_operations(console: Any) -> None:
    """Display all Kompress platform operations and /command reference."""
    from rich.table import Table
    from rich.box import ROUNDED

    cmd_table = Table(
        title="Kompress Interactive Commands (/command)",
        title_style=f"bold {TURQUOISE}",
        box=ROUNDED,
        border_style=TURQUOISE,
        header_style="bold white on dark_green",
    )
    cmd_table.add_column("Command", style=f"bold {TURQUOISE}", width=18)
    cmd_table.add_column("Description", style="white")
    cmd_table.add_column("CLI Equivalent", style="bright_yellow", width=26)

    for cmd, desc, cli_eq in SLASH_COMMANDS:
        cmd_table.add_row(cmd, desc, cli_eq)

    console.print(cmd_table)

    ops_table = Table(
        title="Platform Pipeline Operations",
        title_style=f"bold {TURQUOISE}",
        box=ROUNDED,
        border_style=TURQUOISE,
        header_style="bold white on dark_green",
    )
    ops_table.add_column("Stage", style=f"bold {TURQUOISE}", width=22)
    ops_table.add_column("Capabilities", style="white")

    ops_table.add_row(
        "1. Model Ingestion",
        "Load PyTorch, scikit-learn, or XGBoost models via pluggable adapters",
    )
    ops_table.add_row(
        "2. Compression",
        "ONNX FP32/FP16, INT8 Dynamic & Static Calibration, TensorRT INT8",
    )
    ops_table.add_row(
        "3. Benchmarking",
        "Measure inference latency (ms), model size reduction, and speedup",
    )
    ops_table.add_row(
        "4. Accuracy Gate",
        "Enforce metric drop thresholds (e.g. max_drop_pct) before promotion",
    )
    ops_table.add_row(
        "5. Device Export",
        "Export deployable artifacts for ONNX Runtime, TensorRT, TFLite, CoreML",
    )
    ops_table.add_row(
        "6. Registry & Cloud",
        "Track runs in MLflow, store artifacts in S3/R2, submit via REST API/worker",
    )

    console.print(ops_table)


def _run_job_interactive(console: Any, arg: str) -> None:
    """Run a compression job manifest from the interactive prompt."""
    from rich.prompt import Prompt

    job_path = arg.strip()
    if not job_path:
        job_path = Prompt.ask(
            f"[bold {TURQUOISE}]Path to job manifest YAML[/bold {TURQUOISE}]",
            default="src/kompress/services/plugin/job.example.yaml",
        ).strip()

    if not os.path.exists(job_path):
        console.print(f"[red]Job manifest not found:[/red] {job_path}")
        return

    try:
        from kompress.services.plugin import run_job
        console.print(f"[bold yellow]Running job:[/bold yellow] {job_path}")
        code = run_job.main(["--job", job_path, "--artifacts-dir", "artifacts"])
        if code == 0:
            console.print("[bold green]✓ Job completed successfully.[/bold green]")
        else:
            console.print(f"[bold red]✗ Job exited with code {code}.[/bold red]")
    except Exception as exc:
        console.print(f"[red]Failed to run job:[/red] {exc}")


def run_interactive_loop(console: Any) -> None:
    """Prompt user for /command actions in the interactive CLI."""
    from rich.prompt import Prompt

    def _refresh() -> None:
        console.clear()
        console.print(render_rich_banner(VERSION))
        print_hardware_table(console)

    # Map commands (and numeric legacy shortcuts) to handlers
    handlers: dict[str, Any] = {
        "/ops": lambda _arg: print_all_operations(console),
        "/operations": lambda _arg: print_all_operations(console),
        "/help": lambda _arg: print_all_operations(console),
        "/commands": lambda _arg: print_all_operations(console),
        "/info": lambda _arg: print_system_info_table(console),
        "/targets": lambda _arg: print_hardware_table(console),
        "/check": lambda _arg: run_diagnostics(console),
        "/test": lambda _arg: run_smoke_test(console),
        "/guide": lambda _arg: show_manifest_guide(console),
        "/manifest": lambda _arg: show_manifest_guide(console),
        "/run": lambda arg: _run_job_interactive(console, arg),
        "/refresh": lambda _arg: _refresh(),
        "/clear": lambda _arg: _refresh(),
    }

    aliases: dict[str, str] = {
        "1": "/check",
        "2": "/targets",
        "3": "/test",
        "4": "/guide",
        "5": "/refresh",
        "help": "/ops",
        "?": "/ops",
    }

    console.print(
        f"\n[bold bright_white]Commands:[/bold bright_white] "
        f"[bold {TURQUOISE}]/ops[/bold {TURQUOISE}] (all operations)  "
        f"[bold {TURQUOISE}]/check[/bold {TURQUOISE}]  "
        f"[bold {TURQUOISE}]/targets[/bold {TURQUOISE}]  "
        f"[bold {TURQUOISE}]/test[/bold {TURQUOISE}]  "
        f"[bold {TURQUOISE}]/guide[/bold {TURQUOISE}]  "
        f"[bold {TURQUOISE}]/info[/bold {TURQUOISE}]  "
        f"[bold {TURQUOISE}]/run[/bold {TURQUOISE}]  "
        f"[bold {TURQUOISE}]/refresh[/bold {TURQUOISE}]  "
        f"[bold red]/quit[/bold red]"
    )

    while True:
        raw = Prompt.ask(f"\n[bold {TURQUOISE}]Kompress[/bold {TURQUOISE}]", default="/ops").strip()
        if not raw:
            continue

        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        cmd = aliases.get(cmd, cmd)

        if cmd in ("/quit", "/exit", "q", "quit", "exit"):
            console.print("[dim]Exiting Kompress CLI. Happy compressing![/dim]\n")
            break

        handler = handlers.get(cmd)
        if handler is None:
            console.print(
                f"[red]Unknown command:[/red] {parts[0]}  "
                f"[dim](Type [bold {TURQUOISE}]/ops[/bold {TURQUOISE}] to view all commands)[/dim]"
            )
            continue

        handler(arg)


def run_diagnostics(console: Any) -> bool:
    """Run diagnostics check on platform modules and schemas."""
    from rich.table import Table

    table = Table(title="Kompress Diagnostics & Health Check", title_style=f"bold {TURQUOISE}", border_style=TURQUOISE)
    table.add_column("Component", style="bold white")
    table.add_column("Status", style="bold")
    table.add_column("Details", style="dim")

    all_ok = True

    checks = [
        ("Engine Adapters", "kompress.engine.adapters", "Framework model adapters (sklearn, xgboost, pytorch)"),
        ("Engine Compressors", "kompress.engine.compressors", "Pluggable quantization & FP16 engines"),
        ("Export Targets", "kompress.engine.export", "Hardware deployable formats (ONNX, TRT, TFLite, CoreML)"),
        ("Registry & State", "kompress.engine.registry", "MLflow tag states & model version promotion"),
        ("REST Services", "kompress.services.cloud.api", "FastAPI REST API backend"),
    ]

    for name, module_path, desc in checks:
        try:
            __import__(module_path)
            table.add_row(name, "[green]✓ READY[/green]", desc)
        except Exception as e:
            all_ok = False
            table.add_row(name, "[red]✗ ERROR[/red]", f"{desc} ({e})")

    # Schemas check
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    job_schema = os.path.join(repo_root, "src/kompress/services/plugin/job.schema.json")
    report_schema = os.path.join(repo_root, "src/kompress/engine/pipeline/report.schema.json")

    if os.path.exists(job_schema) and os.path.exists(report_schema):
        table.add_row("JSON Schemas", "[green]✓ VALID[/green]", "job.schema.json & report.schema.json located")
    else:
        table.add_row("JSON Schemas", "[yellow]! WARNING[/yellow]", "One or more schema files missing")

    console.print(table)
    return all_ok


def run_smoke_test(console: Any) -> None:
    """Execute smoke_test.py directly and show results."""
    from rich.panel import Panel

    console.print("[bold yellow]Executing platform smoke test...[/bold yellow]")
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    smoke_script = os.path.join(repo_root, "tests", "smoke_test.py")

    if not os.path.exists(smoke_script):
        console.print(f"[red]Smoke test script not found at {smoke_script}[/red]")
        return

    res = subprocess.run([sys.executable, smoke_script], capture_output=True, text=True)
    if res.returncode == 0:
        console.print(Panel("[bold green]✓ PLATFORM SMOKE TEST PASSED[/bold green]\nEngine compression, benchmarking, accuracy gate, and report generation verified.", border_style="green"))
    else:
        console.print(Panel(f"[bold red]✗ SMOKE TEST FAILED (exit code {res.returncode})[/bold red]\n{res.stderr or res.stdout}", border_style="red"))


def show_manifest_guide(console: Any) -> None:
    """Display model compression job manifest guide."""
    from rich.syntax import Syntax
    from rich.panel import Panel

    manifest_example = """# job.yaml — Kompress model compression job manifest
model:
  name: "churn-classifier"
  ref: "artifacts/models/churn.pkl"      # local path or object store pointer
  framework: "xgboost"                   # xgboost | sklearn | pytorch | lightgbm
  task: "binary_classification"
  target: "churn"

test_data:
  ref: "data/churn_test.csv"

target_hardware: "cpu-generic"             # cpu-generic | nvidia-gpu | arm-npu | sony-imx500

gate:
  metric: "f1"
  max_drop_pct: 2.0                       # fail gate if metric drops > 2%
"""
    syntax = Syntax(manifest_example, "yaml", theme="monokai", line_numbers=True)
    console.print(Panel(syntax, title="Sample Model Compression Manifest (job.yaml)", border_style=TURQUOISE))
    console.print("[bold]Run with:[/bold] [yellow]kompress run --job job.yaml --artifacts-dir artifacts[/yellow]\n")


def render_plain_ui() -> None:
    """Plain-text fallback when rich is not available."""
    print(get_plain_banner(VERSION))
    info = get_system_info()
    print("\n--- Platform & Environment ---")
    for k, v in info.items():
        print(f"  {k:15}: {v}")
    print("\n--- Available Operations ---")
    print("  kompress                     Run interactive CLI dashboard (/command mode)")
    print("  kompress ops                 View all platform operations & /commands")
    print("  kompress run --job <file>    Execute model compression job")
    print("  kompress targets             List hardware deployment targets")
    print("  kompress check               Run platform health checks")
    print("  kompress test                Run platform smoke test")
    print("  kompress info                Inspect compute acceleration")
