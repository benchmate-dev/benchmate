"""CLI entry point for Benchmate.

Provides `benchmate run`, `benchmate report`, and `benchmate submit` commands.
"""

import json
import sys
import argparse

import requests

from benchmate import __version__

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn
    from rich.text import Text
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


_LOGO = r"""
   ____                  _ _   ____
  | __ )  __ _ _ __   __| | | | __ )  __ _ _ __   __ _ _ __ ___   __ _ _ __
  |  _ \ / _` | '_ \ / _` | | |  _ \ / _` | '_ \ / _` | '_ ` _ \ / _` | '_ \
  | |_) | (_| | | | | (_| | | | |_) | (_| | | | | (_| | | | | | | (_| | | | |
  |____/ \__,_|_| |_|\__,_|_| |____/ \__,_|_| |_|\__, |_| |_| |_|\__,_|_| |_|
                                                  |___/
"""


def _print_logo(console: "Console") -> None:
    """Print the Benchmate ASCII-art logo with gradient colours."""
    lines = _LOGO.strip().splitlines()
    gradients = ["cyan", "cyan", "bright_cyan", "bright_cyan",
                 "bright_magenta", "bright_magenta", "magenta", "magenta"]
    text = Text()
    for i, line in enumerate(lines):
        colour = gradients[i % len(gradients)]
        text.append(line + "\n", style=f"bold {colour}")
    console.print(text)


def cmd_run(args: argparse.Namespace) -> None:
    """Execute the benchmark run for a given model.

    Args:
        args: Parsed CLI arguments containing --model.
    """
    from benchmate.runner import detect_hardware

    model = args.model
    console = Console()

    # --- Logo ---
    _print_logo(console)
    console.print()

    # --- Hardware panel (detected once) ---
    hw = detect_hardware()
    hw_lines = [
        f"[bold]OS:[/bold]   {hw.os_name} {hw.os_version}",
        f"[bold]CPU:[/bold]  {hw.cpu_name} ({hw.cpu_cores} cores)",
        f"[bold]RAM:[/bold]  {hw.ram_total_gb:.1f} GB",
    ]
    if hw.gpu:
        hw_lines.append(
            f"[bold]GPU:[/bold]  {hw.gpu.name} ({hw.gpu.memory_total_mb:.0f} MB)"
        )
    else:
        hw_lines.append("[bold]GPU:[/bold]  not detected (CPU-only)")
    console.print(Panel("\n".join(hw_lines), title="[bold cyan]Hardware[/bold cyan]",
                        border_style="cyan", padding=(0, 2)))
    console.print()

    # --- Run benchmark ---
    _run_single(model, console)


def _print_summary_table(console: "Console", summary: dict) -> None:
    """Print a per-model summary table with coloured metrics."""
    avg_tps = summary.get("avg_tokens_per_sec", 0)
    avg_ttft = summary.get("avg_ttft_sec", 0)
    accuracy = summary.get("accuracy_percent", 0)
    q_passed = summary.get("quality_passed", 0)
    q_total = summary.get("quality_total", 0)

    tps_style = "bold green" if avg_tps > 50 else "bold yellow" if avg_tps > 20 else "bold red"
    acc_style = "bold green" if accuracy >= 80 else "bold yellow" if accuracy >= 50 else "bold red"

    t = Table(box=box.ROUNDED, border_style="green")
    t.add_column("Metric", style="bold")
    t.add_column("Value", justify="right")
    t.add_row("Avg tokens/sec", f"[{tps_style}]{avg_tps}[/{tps_style}]")
    t.add_row("Avg TTFT", f"[yellow]{avg_ttft}s[/yellow]")
    t.add_row("Accuracy", f"[{acc_style}]{accuracy}% ({q_passed}/{q_total})[/{acc_style}]")
    ru = summary.get("resource_usage") or {}
    if ru.get("ram_peak_mb"):
        t.add_row("RAM peak", f"{ru['ram_peak_mb']} MB")
    if ru.get("vram_peak_mb"):
        t.add_row("VRAM peak", f"{ru['vram_peak_mb']} MB")
    console.print()
    console.print(t)


def _run_single(model: str, console: "Console") -> "dict | None":
    """Run one benchmark with rich progress bars and print a summary table.

    Returns the result dict, or ``None`` on failure / skip.
    """
    from benchmate.runner import run_benchmark, save_result, SPEED_PROMPTS, QUALITY_PROMPTS

    console.print(f"\n[bold cyan]>>> Benchmarking: {model}[/bold cyan]")

    with Progress(
        TextColumn("[bold blue]{task.description}[/bold blue]"),
        BarColumn(bar_width=40),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("({task.completed}/{task.total})"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        speed_task = progress.add_task("Speed benchmarks", total=len(SPEED_PROMPTS))
        quality_task = progress.add_task("Quality benchmarks", total=len(QUALITY_PROMPTS),
                                         visible=False)

        def _on_progress(task_id, completed, total, detail):
            if task_id == "speed":
                progress.update(speed_task, completed=completed, description=detail or "Speed benchmarks")
                if completed >= total:
                    progress.update(quality_task, visible=True)
            elif task_id == "quality":
                progress.update(quality_task, completed=completed, description=detail or "Quality benchmarks")

        try:
            result = run_benchmark(model, on_hw=lambda _: None, on_progress=_on_progress)
        except SystemExit:
            console.print(f"[yellow]    Skipping '{model}' (Ollama error).[/yellow]")
            return None
        except Exception as e:
            console.print(f"[red][!] Benchmark failed:[/red] {e}")
            return None

    filepath = save_result(result, model)
    console.print(f"[green][+] Saved to:[/green] {filepath}")

    summary = result.get("summary", {})
    if summary:
        _print_summary_table(console, {**summary, "resource_usage": result.get("resource_usage", {})})

    return result


def _fetch_ollama_models() -> list[str]:
    """Fetch the list of models installed in Ollama.

    Returns:
        List of model name strings.

    Raises:
        ConnectionError: If Ollama is not reachable.
    """
    base = "http://localhost:11434"
    try:
        resp = requests.get(f"{base}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.ConnectionError:
        raise ConnectionError(
            "Ollama not found. Install it from https://ollama.com "
            "and run 'ollama serve'"
        )
    except requests.RequestException as e:
        raise ConnectionError(f"Ollama not found. Install it from https://ollama.com "
                              f"and run 'ollama serve' (details: {e})")

    data = resp.json()
    return [m["name"] for m in data.get("models", []) if "name" in m]


def cmd_run_all(args: argparse.Namespace) -> None:
    """Benchmark every model installed in Ollama sequentially.

    Fetches the model list from the Ollama API, runs the full benchmark
    for each one with rich progress bars, saves results to individual JSON
    files, and prints a rich comparison table at the end.
    """
    from benchmate.runner import detect_hardware

    console = Console()

    # --- Logo ---
    _print_logo(console)
    console.print()

    # --- Hardware panel (once — hardware doesn't change between models) ---
    hw = detect_hardware()
    hw_lines = [
        f"[bold]OS:[/bold]   {hw.os_name} {hw.os_version}",
        f"[bold]CPU:[/bold]  {hw.cpu_name} ({hw.cpu_cores} cores)",
        f"[bold]RAM:[/bold]  {hw.ram_total_gb:.1f} GB",
    ]
    if hw.gpu:
        hw_lines.append(
            f"[bold]GPU:[/bold]  {hw.gpu.name} ({hw.gpu.memory_total_mb:.0f} MB)"
        )
    else:
        hw_lines.append("[bold]GPU:[/bold]  not detected (CPU-only)")
    console.print(Panel("\n".join(hw_lines), title="[bold cyan]Hardware[/bold cyan]",
                        border_style="cyan", padding=(0, 2)))
    console.print()

    # --- Fetch model list ---
    try:
        models = _fetch_ollama_models()
    except ConnectionError as e:
        console.print(f"[red][!] {e}[/red]")
        sys.exit(1)

    if not models:
        console.print("[red][!] No models found in Ollama. Pull one with: ollama pull <model>[/red]")
        sys.exit(1)

    console.print(f"[bold]Found {len(models)} model(s) in Ollama:[/bold]")
    for m in models:
        console.print(f"  [cyan]•[/cyan] {m}")
    console.print()

    # --- Benchmark each model ---
    all_results: list[dict] = []

    for idx, model in enumerate(models, 1):
        console.rule(f"[bold cyan][{idx}/{len(models)}] {model}[/bold cyan]")
        console.print()

        result = _run_single(model, console)
        if result is not None:
            all_results.append(result)

    if not all_results:
        console.print("\n[red][!] No models were benchmarked successfully.[/red]")
        sys.exit(1)

    # --- Final comparison table ---
    console.print()
    console.rule("[bold cyan]COMPARISON SUMMARY[/bold cyan]")
    console.print()

    table = Table(title="Model Comparison", box=box.ROUNDED, border_style="cyan")
    table.add_column("#", style="dim", justify="right")
    table.add_column("Model", style="bold cyan")
    table.add_column("Avg Tok/s", justify="right", style="green")
    table.add_column("Avg TTFT", justify="right", style="yellow")
    table.add_column("Accuracy", justify="right")
    table.add_column("Tokens", justify="right")

    for i, r in enumerate(all_results, 1):
        s = r.get("summary", {})
        avg_tps = s.get("avg_tokens_per_sec", "N/A")
        tps_val = float(avg_tps) if avg_tps != "N/A" else 0
        tps_style = "green" if tps_val > 50 else "yellow" if tps_val > 20 else "red"
        acc = s.get("accuracy_percent", 0)
        acc_style = "green" if acc >= 80 else "yellow" if acc >= 50 else "red"
        table.add_row(
            str(i),
            r.get("model", "unknown"),
            f"[{tps_style}]{avg_tps}[/{tps_style}]",
            f"[yellow]{s.get('avg_ttft_sec', 'N/A')}s[/yellow]",
            f"[{acc_style}]{acc}%[/{acc_style}]",
            str(s.get("total_eval_tokens", "N/A")),
        )

    console.print(table)


def cmd_report(args: argparse.Namespace) -> None:
    """Display a formatted report from a saved JSON result file.

    Args:
        args: Parsed CLI arguments containing <file>.
    """
    filepath = args.file

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[!] File not found: {filepath}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[!] Invalid JSON in {filepath}: {e}")
        sys.exit(1)

    if HAS_RICH:
        _print_rich_report(data)
    else:
        _print_plain_report(data)


def cmd_submit(args: argparse.Namespace) -> None:
    """Submit a benchmark result JSON to the remote leaderboard server.

    Asks for user consent, optionally collects a display name,
    and sends the result via HTTP POST. On failure the result is
    saved locally in a pending queue for automatic retry later.

    Args:
        args: Parsed CLI arguments containing <file>.
    """
    from benchmate.submitter import submit_result

    success = submit_result(args.file, server=getattr(args, "server", None))
    if not success and not args.file.startswith("results/pending/"):
        # Only warn; don't exit(1) for pending saves — that's expected behaviour
        pass


def _print_rich_report(data: dict) -> None:
    """Print a beautiful report using rich.

    Args:
        data: The benchmark result dictionary.
    """
    console = Console()

    # Header
    console.print()
    console.print(
        Panel.fit(
            f"[bold cyan]Benchmate Report[/bold cyan]\n"
            f"Model: [green]{data.get('model', 'unknown')}[/green]\n"
            f"Time:  {data.get('timestamp', 'unknown')}",
            border_style="cyan",
        )
    )

    # Hardware info
    hw = data.get("hardware", {})
    hw_table = Table(title="Hardware", box=box.ROUNDED, show_lines=False)
    hw_table.add_column("Component", style="bold")
    hw_table.add_column("Details")
    hw_table.add_row("OS", hw.get("os", "unknown"))
    hw_table.add_row("CPU", f"{hw.get('cpu', 'unknown')} ({hw.get('cpu_cores', '?')} cores)")
    hw_table.add_row("RAM", f"{hw.get('ram_total_gb', 0):.1f} GB")
    gpu = hw.get("gpu")
    if gpu:
        hw_table.add_row("GPU", f"{gpu['name']} ({gpu['memory_total_mb']:.0f} MB)")
    else:
        hw_table.add_row("GPU", "not detected (CPU-only)")
    console.print(hw_table)
    console.print()

    # Summary
    summary = data.get("summary", {})
    if summary:
        console.print(
            Panel(
                f"Average tokens/sec: [green]{summary.get('avg_tokens_per_sec', 'N/A')}[/green]\n"
                f"Average TTFT:       [yellow]{summary.get('avg_ttft_sec', 'N/A')}s[/yellow]",
                title="[bold]Summary[/bold]",
                border_style="green",
            )
        )
        console.print()

    # Speed benchmarks
    speed = data.get("speed_benchmarks", [])
    if speed:
        speed_table = Table(title="Speed Benchmarks", box=box.ROUNDED)
        speed_table.add_column("#", style="dim")
        speed_table.add_column("Prompt", justify="right")
        speed_table.add_column("Output", justify="right")
        speed_table.add_column("TTFT (s)", justify="right")
        speed_table.add_column("Tok/s", justify="right", style="green")
        speed_table.add_column("Tokens", justify="right")
        speed_table.add_column("Gen (s)", justify="right")
        speed_table.add_column("Prompt (s)", justify="right")

        for i, s in enumerate(speed, 1):
            if "error" in s:
                speed_table.add_row(
                    str(i),
                    str(s.get("prompt_length", "?")),
                    "-", "-", "-",
                    f"[red]{s['error']}[/red]", "-", "-",
                )
            else:
                speed_table.add_row(
                    str(i),
                    str(s.get("prompt_length", "")),
                    str(s.get("output_length", "")),
                    f"{s.get('time_to_first_token_sec', 0):.3f}",
                    f"{s.get('tokens_per_sec', 0):.1f}",
                    str(s.get("eval_count", "")),
                    f"{s.get('eval_duration_sec', 0):.2f}",
                    f"{s.get('prompt_eval_duration_sec', 0):.2f}",
                )
        console.print(speed_table)
        console.print()

    # Quality benchmarks
    quality = data.get("quality_benchmarks", [])
    if quality:
        q_table = Table(title="Quality Benchmarks", box=box.ROUNDED)
        q_table.add_column("#", style="dim")
        q_table.add_column("Category", style="cyan")
        q_table.add_column("Prompt", max_width=40)
        q_table.add_column("Response", max_width=50)
        q_table.add_column("TTFT (s)", justify="right")

        for i, q in enumerate(quality, 1):
            prompt = q.get("prompt", "")
            resp = q.get("response", q.get("error", ""))
            if len(prompt) > 37:
                prompt = prompt[:37] + "..."
            if len(resp) > 47:
                resp = resp[:47] + "..."
            q_table.add_row(
                str(i),
                q.get("category", ""),
                prompt,
                resp,
                f"{q.get('time_to_first_token_sec', 0):.2f}" if "response" in q else "-",
            )
        console.print(q_table)
        console.print()

    # Resource usage
    ru = data.get("resource_usage", {})
    if ru:
        ru_table = Table(title="Resource Usage", box=box.ROUNDED, show_lines=False)
        ru_table.add_column("Metric", style="bold")
        ru_table.add_column("Value", justify="right")
        ru_table.add_row("RAM avg", f"{ru.get('ram_avg_mb', 0):.1f} MB")
        ru_table.add_row("RAM peak", f"{ru.get('ram_peak_mb', 0):.1f} MB")
        if "vram_avg_mb" in ru:
            ru_table.add_row("VRAM avg", f"{ru['vram_avg_mb']:.1f} MB")
        if "vram_peak_mb" in ru:
            ru_table.add_row("VRAM peak", f"{ru['vram_peak_mb']:.1f} MB")
        console.print(ru_table)


def _print_plain_report(data: dict) -> None:
    """Print a plain text report (fallback when rich is not installed).

    Args:
        data: The benchmark result dictionary.
    """
    print("\n" + "=" * 60)
    print("  BENCHMATE REPORT")
    print("=" * 60)
    print(f"  Model: {data.get('model', 'unknown')}")
    print(f"  Time:  {data.get('timestamp', 'unknown')}")

    hw = data.get("hardware", {})
    print(f"\n  Hardware:")
    print(f"    OS:   {hw.get('os', 'unknown')}")
    print(f"    CPU:  {hw.get('cpu', 'unknown')} ({hw.get('cpu_cores', '?')} cores)")
    print(f"    RAM:  {hw.get('ram_total_gb', 0):.1f} GB")
    gpu = hw.get("gpu")
    if gpu:
        print(f"    GPU:  {gpu['name']} ({gpu['memory_total_mb']:.0f} MB)")
    else:
        print(f"    GPU:  not detected (CPU-only)")

    summary = data.get("summary", {})
    if summary:
        print(f"\n  Summary:")
        print(f"    Avg tokens/sec: {summary.get('avg_tokens_per_sec', 'N/A')}")
        print(f"    Avg TTFT:       {summary.get('avg_ttft_sec', 'N/A')}s")

    speed = data.get("speed_benchmarks", [])
    if speed:
        print(f"\n  Speed Benchmarks:")
        for i, s in enumerate(speed, 1):
            if "error" in s:
                print(f"    #{i}: ERROR - {s['error']}")
            else:
                print(
                    f"    #{i}: prompt={s.get('prompt_length', '?')}ch, "
                    f"TTFT={s.get('time_to_first_token_sec', 0):.3f}s, "
                    f"tok/s={s.get('tokens_per_sec', 0):.1f}, "
                    f"tokens={s.get('eval_count', '?')}, "
                    f"gen={s.get('eval_duration_sec', 0):.2f}s, "
                    f"prompt={s.get('prompt_eval_duration_sec', 0):.2f}s"
                )

    quality = data.get("quality_benchmarks", [])
    if quality:
        print(f"\n  Quality Benchmarks:")
        for i, q in enumerate(quality, 1):
            status = "OK" if "response" in q else f"ERROR: {q.get('error', '')}"
            print(f"    #{i} [{q.get('category', '')}] {status}")

    ru = data.get("resource_usage", {})
    if ru:
        print(f"\n  Resource Usage:")
        print(f"    RAM avg:  {ru.get('ram_avg_mb', 0):.1f} MB")
        print(f"    RAM peak: {ru.get('ram_peak_mb', 0):.1f} MB")
        if "vram_avg_mb" in ru:
            print(f"    VRAM avg:  {ru['vram_avg_mb']:.1f} MB")
        if "vram_peak_mb" in ru:
            print(f"    VRAM peak: {ru['vram_peak_mb']:.1f} MB")

    print("\n" + "=" * 60)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="benchmate",
        description="Benchmate CLI - Benchmark local LLMs via Ollama",
    )
    parser.add_argument(
        "--version", "-V",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # benchmate run
    run_parser = subparsers.add_parser("run", help="Run benchmark on a model")
    run_parser.add_argument(
        "--model", "-m",
        required=False,
        help="Ollama model name or path (e.g. llama3, mistral, phi3)",
    )
    run_parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Benchmark all models installed in Ollama",
    )
    run_parser.set_defaults(func=cmd_run)

    # benchmate report
    report_parser = subparsers.add_parser("report", help="Display results from a saved JSON file")
    report_parser.add_argument(
        "file",
        help="Path to a benchmark result JSON file",
    )
    report_parser.set_defaults(func=cmd_report)

    # benchmate submit
    submit_parser = subparsers.add_parser(
        "submit",
        help="Submit benchmark results to the remote leaderboard server",
    )
    submit_parser.add_argument(
        "file",
        help="Path to a benchmark result JSON file",
    )
    submit_parser.add_argument(
        "--server",
        help="Leaderboard API URL, e.g. https://benchmate.dev/api/submit "
        "(overrides the BENCHMATE_API_URL env var)",
    )
    submit_parser.set_defaults(func=cmd_submit)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "run":
        if args.all and args.model:
            print("[!] Cannot use --all and --model together. Choose one.")
            sys.exit(1)
        if not args.all and not args.model:
            print("[!] Must specify either --model <name> or --all.")
            sys.exit(1)
        try:
            if args.all:
                cmd_run_all(args)
            else:
                cmd_run(args)
        except KeyboardInterrupt:
            console = Console()
            console.print("\n[yellow][!] Interrupted by user. Stopping benchmark...[/yellow]")
            sys.exit(130)
    else:
        try:
            args.func(args)
        except KeyboardInterrupt:
            console = Console()
            console.print("\n[yellow][!] Interrupted by user.[/yellow]")
            sys.exit(130)


if __name__ == "__main__":
    main()
