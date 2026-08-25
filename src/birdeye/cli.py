"""Typer-based CLI: `birdeye check` and `birdeye config show`.

This module is intentionally thin: it parses args, builds a `Config`, dispatches
to `check_focus`, hands the result to a renderer, and maps known exceptions to
documented exit codes. Stack traces stay off stdout/stderr unless `-vv`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import typer

from . import __version__
from .config import DEFAULT_CONFIG_PATH, Config, load
from .core.check import check_focus
from .errors import (
    BirdeyeError,
    ConfigError,
    ExifToolMissingError,
    RawDecodeError,
    UnsupportedCameraError,
)
from .output.csv_writer import append_result
from .output.pretty import render_result

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_RAW = 3
EXIT_EXIFTOOL = 4
EXIT_UNSUPPORTED = 5

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="birdeye — per-image bird-eye focus check.",
)
config_app = typer.Typer(help="Inspect resolved configuration.", no_args_is_help=True)
app.add_typer(config_app, name="config")


# Exposed so tests can patch this if needed.
log = logging.getLogger("birdeye")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"birdeye {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
    verbose: int = typer.Option(
        0,
        "-v",
        "--verbose",
        count=True,
        help="Increase logging verbosity (repeatable: -v INFO, -vv DEBUG).",
    ),
) -> None:
    """Configure global logging from -v / -vv flags."""
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )


def _resolve_config_or_die(
    cli_overrides: dict, config_path: Path | None
) -> tuple[Config, dict[str, str]]:
    try:
        return load(cli_overrides=cli_overrides, config_path=config_path)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc


@app.command("check")
def check_cmd(
    file: Path = typer.Argument(..., help="RAW image to check (.CR3 / .ARW)."),
    output: Optional[str] = typer.Option(
        None,
        "--output",
        help="Output format: pretty (default) or csv.",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", help="Destination CSV path (required when --output csv)."
    ),
    crop_radius: Optional[int] = typer.Option(
        None, "--crop-radius", help="Half-side of square eye crop (px)."
    ),
    search_radius: Optional[int] = typer.Option(
        None, "--search-radius", help="Search radius around AF point for sharpest peak (px, 0=disable)."
    ),
    detection_crop: Optional[int] = typer.Option(
        None, "--detection-crop", help="Half-side of crop around AF point for YOLO detection (px, default 1024)."
    ),
    surround_inner: Optional[int] = typer.Option(
        None, "--surround-inner", help="Inner radius of surround annulus (px)."
    ),
    surround_outer: Optional[int] = typer.Option(
        None, "--surround-outer", help="Outer radius of surround annulus (px)."
    ),
    af_trust: Optional[str] = typer.Option(
        None,
        "--af-trust",
        help="trust | cross-check (cross-check degrades to trust in Phase 1).",
    ),
    strategy: Optional[str] = typer.Option(
        None, "--strategy", help="Strategy: af-first, hybrid, or detector-always."
    ),
    device: Optional[str] = typer.Option(
        None, "--device", help="Compute device for ML: auto, cuda, mps, or cpu."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="YOLO model name or path (default: yolov8n.pt)."
    ),
    imgsz: Optional[int] = typer.Option(
        None, "--imgsz", help="YOLO input resolution (default: 640)."
    ),
    conf: Optional[float] = typer.Option(
        None, "--conf", help="YOLO confidence threshold (default: 0.25)."
    ),
    threshold_perfect: Optional[float] = typer.Option(
        None, "--threshold-perfect", help="focus_score cutoff for verdict=perfect."
    ),
    threshold_good: Optional[float] = typer.Option(
        None, "--threshold-good", help="focus_score cutoff for verdict=good."
    ),
    threshold_soft: Optional[float] = typer.Option(
        None, "--threshold-soft", help="focus_score cutoff for verdict=soft."
    ),
    config: Optional[Path] = typer.Option(
        None, "--config", help="Override path to config.toml."
    ),
) -> None:
    """Check focus on a single RAW file and print or append a verdict."""

    cli_overrides = {
        "crop_radius": crop_radius,
        "search_radius": search_radius,
        "detection_crop": detection_crop,
        "surround_inner": surround_inner,
        "surround_outer": surround_outer,
        "af_trust": af_trust,
        "strategy": strategy,
        "output": output,
        "out": out,
        "threshold_perfect": threshold_perfect,
        "threshold_good": threshold_good,
        "threshold_soft": threshold_soft,
        "device": device,
        "model": model,
        "imgsz": imgsz,
        "conf": conf,
    }
    cfg, _provenance = _resolve_config_or_die(cli_overrides, config)

    # Flag-combination validation (cannot live in config.load because it's
    # specifically a CLI-level constraint).
    if cfg.output == "csv" and cfg.out is None:
        typer.echo("error: --output csv requires --out PATH", err=True)
        raise typer.Exit(EXIT_USAGE)
    if cfg.out is not None and cfg.output != "csv":
        typer.echo("error: --out requires --output csv", err=True)
        raise typer.Exit(EXIT_USAGE)

    if not file.exists():
        typer.echo(f"error: file does not exist: {file}", err=True)
        raise typer.Exit(EXIT_USAGE)
    if not file.is_file():
        typer.echo(f"error: not a regular file: {file}", err=True)
        raise typer.Exit(EXIT_USAGE)

    # Note: the `af_trust=cross-check` degrade note is appended to
    # `result.notes` inside `check_focus`; the renderer (pretty) prints it
    # and the CSV path re-echoes notes to stderr below, so we do NOT emit
    # the note here — that produced duplicate prints in iteration 1.

    try:
        result = check_focus(file, cfg)
    except RawDecodeError as exc:
        typer.echo(f"error: could not decode RAW {file}: {exc}", err=True)
        raise typer.Exit(EXIT_RAW) from exc
    except ExifToolMissingError as exc:
        typer.echo(
            f"error: exiftool unavailable: {exc}", err=True
        )
        raise typer.Exit(EXIT_EXIFTOOL) from exc
    except UnsupportedCameraError as exc:
        typer.echo(f"error: unsupported camera: {exc}", err=True)
        raise typer.Exit(EXIT_UNSUPPORTED) from exc
    except BirdeyeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_USAGE) from exc

    if cfg.output == "csv":
        assert cfg.out is not None  # validated above
        try:
            append_result(result, cfg.out)
        except ConfigError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(EXIT_USAGE) from exc
        # Emit notes (including the degraded-to-trust marker) to stderr so
        # csv consumers see them out-of-band.
        for note in result.notes:
            typer.echo(f"note: {note}", err=True)
    else:
        render_result(result, sys.stdout)

    raise typer.Exit(EXIT_OK)


@app.command("batch")
def batch_cmd(
    directory: Path = typer.Argument(
        ..., help="Directory to scan for .CR3 / .ARW files."
    ),
    output: Optional[str] = typer.Option(
        None,
        "--output",
        help=(
            "Comma-separated subset of {html,csv,json,sqlite}. "
            "Repeat to override; last wins. Default: html,csv."
        ),
    ),
    out_dir: Optional[Path] = typer.Option(
        None, "--out-dir", help="Destination directory (default: DIR/.birdeye/)."
    ),
    workers: Optional[int] = typer.Option(
        None, "--workers", help="Worker process count (>= 1; default cpu_count-1)."
    ),
    force: bool = typer.Option(
        False, "--force", help="Re-process every file even if already in results.csv."
    ),
    recursive: Optional[bool] = typer.Option(
        None,
        "--recursive/--no-recursive",
        help="Walk subdirectories (default: yes).",
    ),
    strategy: Optional[str] = typer.Option(
        None, "--strategy", help="Strategy: af-first, hybrid, or detector-always."
    ),
    device: Optional[str] = typer.Option(
        None, "--device", help="Compute device for ML: auto, cuda, mps, or cpu."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="YOLO model name or path."
    ),
    imgsz: Optional[int] = typer.Option(
        None, "--imgsz", help="YOLO input resolution."
    ),
    conf: Optional[float] = typer.Option(
        None, "--conf", help="YOLO confidence threshold."
    ),
    crop_radius: Optional[int] = typer.Option(
        None, "--crop-radius", help="Half-side of square eye crop (px)."
    ),
    surround_inner: Optional[int] = typer.Option(
        None, "--surround-inner", help="Inner radius of surround annulus (px)."
    ),
    surround_outer: Optional[int] = typer.Option(
        None, "--surround-outer", help="Outer radius of surround annulus (px)."
    ),
    af_trust: Optional[str] = typer.Option(
        None, "--af-trust", help="trust | cross-check."
    ),
    threshold_perfect: Optional[float] = typer.Option(
        None, "--threshold-perfect", help="focus_score cutoff for verdict=perfect."
    ),
    threshold_good: Optional[float] = typer.Option(
        None, "--threshold-good", help="focus_score cutoff for verdict=good."
    ),
    threshold_soft: Optional[float] = typer.Option(
        None, "--threshold-soft", help="focus_score cutoff for verdict=soft."
    ),
    suggest_enable: Optional[bool] = typer.Option(
        None,
        "--suggest-enable/--no-suggest-enable",
        help="Toggle conservative crop/exposure suggestions (default on).",
    ),
    profile_stages: Optional[bool] = typer.Option(
        None,
        "--profile-stages/--no-profile-stages",
        help=(
            "Per-image pipeline stage timings: stderr summary + "
            "out_dir/profile.csv (default off)."
        ),
    ),
    triage: Optional[bool] = typer.Option(
        None,
        "--triage/--no-triage",
        help=(
            "Run embedded-JPEG triage YOLO before libraw demosaic; skip "
            "bird-empty files. Default off."
        ),
    ),
    triage_imgsz: Optional[int] = typer.Option(
        None, "--triage-imgsz", help="YOLO input size for triage pass (multiple of 32, 320..1280)."
    ),
    triage_conf: Optional[float] = typer.Option(
        None, "--triage-conf", help="Confidence threshold below which triage declares no bird."
    ),
    triage_near_miss_log: Optional[float] = typer.Option(
        None,
        "--triage-near-miss-log",
        help="Log triage-skipped files whose max_conf is >= this floor.",
    ),
    mode: Optional[str] = typer.Option(
        None,
        "--mode",
        help=(
            "Batch read mode: 'full' (default) reads each RAW fully; "
            "'fast' reads only the embedded JPEG preview (Mode B). "
            "Mutually exclusive with --triage."
        ),
    ),
    fast: bool = typer.Option(
        False,
        "--fast",
        help="Shorthand for --mode fast.",
    ),
    config: Optional[Path] = typer.Option(
        None, "--config", help="Override path to config.toml."
    ),
) -> None:
    """Batch-process a directory of RAW files into CSV / HTML / JSON / SQLite."""

    if not directory.exists():
        typer.echo(f"error: directory does not exist: {directory}", err=True)
        raise typer.Exit(EXIT_USAGE)
    if not directory.is_dir():
        typer.echo(f"error: not a directory: {directory}", err=True)
        raise typer.Exit(EXIT_USAGE)

    # Pre-validate --workers before config load so we get the documented
    # error message even when the user also supplied other invalid flags.
    if workers is not None and workers < 1:
        typer.echo(
            f"error: workers must be >= 1, got {workers}", err=True
        )
        raise typer.Exit(EXIT_USAGE)

    parsed_formats: Optional[tuple[str, ...]] = None
    if output is not None:
        from .config import parse_output_formats
        try:
            parsed_formats = parse_output_formats(output)
        except ConfigError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(EXIT_USAGE) from exc

    # --fast is an alias for --mode fast; --mode wins when both passed.
    effective_mode: Optional[str] = mode
    if effective_mode is None and fast:
        effective_mode = "fast"

    cli_overrides: dict = {
        "workers": workers,
        "out_dir": out_dir,
        "force": force if force else None,  # only override when explicitly set True
        "recursive": recursive,
        "output_formats": parsed_formats,
        "strategy": strategy,
        "device": device,
        "model": model,
        "imgsz": imgsz,
        "conf": conf,
        "crop_radius": crop_radius,
        "surround_inner": surround_inner,
        "surround_outer": surround_outer,
        "af_trust": af_trust,
        "threshold_perfect": threshold_perfect,
        "threshold_good": threshold_good,
        "threshold_soft": threshold_soft,
        "suggest_enable": suggest_enable,
        "profile_stages": profile_stages,
        "triage": triage,
        "triage_imgsz": triage_imgsz,
        "triage_conf": triage_conf,
        "triage_near_miss_log": triage_near_miss_log,
        "mode": effective_mode,
    }
    cfg, _provenance = _resolve_config_or_die(cli_overrides, config)

    from .pipeline.batch import run_batch
    rc = run_batch(directory, cfg)
    raise typer.Exit(rc)


@config_app.command("show")
def config_show_cmd(
    config: Optional[Path] = typer.Option(
        None, "--config", help="Override path to config.toml."
    ),
    af_trust: Optional[str] = typer.Option(
        None, "--af-trust", help="Show effect of this CLI override."
    ),
) -> None:
    """Print the resolved config (key, value, source) sorted by key."""

    cli_overrides: dict = {"af_trust": af_trust}
    cfg, provenance = _resolve_config_or_die(cli_overrides, config)

    if cfg.af_trust == "cross-check":
        typer.echo(
            "note: af_trust=cross-check; degraded to trust "
            "(no detector in phase 1)",
            err=True,
        )

    rows: list[tuple[str, str, str]] = []
    for key in sorted(provenance):
        value = getattr(cfg, key)
        rows.append((key, "" if value is None else str(value), provenance[key]))

    key_w = max((len(r[0]) for r in rows), default=3)
    val_w = max((len(r[1]) for r in rows), default=5)
    src_w = max((len(r[2]) for r in rows), default=6)

    header = f"{'key'.ljust(key_w)}  {'value'.ljust(val_w)}  {'source'.ljust(src_w)}"
    typer.echo(header)
    typer.echo("-" * len(header))
    for k, v, s in rows:
        typer.echo(f"{k.ljust(key_w)}  {v.ljust(val_w)}  {s.ljust(src_w)}")

    typer.echo(f"\nconfig path: {config or DEFAULT_CONFIG_PATH}")
    raise typer.Exit(EXIT_OK)


def _click_exceptions():
    """Return the click ``exceptions`` module that typer actually raises from.

    typer >= 0.27 vendors its Click fork as ``typer._click`` and dropped the
    dependency on the standalone package. On such an install ``import click``
    either fails outright or — if click is present for unrelated reasons —
    hands back classes typer never raises, so the usage-error branch below
    would silently stop mapping to exit code 2. Ask typer first, fall back to
    standalone click for typer <= 0.26.
    """
    try:
        from typer import _click
    except ImportError:
        import click
        return click.exceptions
    return _click.exceptions


def main(argv: list[str] | None = None) -> int:
    """Entry point usable from tests; returns the process exit code.

    With ``standalone_mode=False`` Click returns the value passed to
    ``typer.Exit`` rather than re-raising it, so we propagate that as the
    process exit code. Click usage errors (e.g. unknown flag) are surfaced as
    ``UsageError`` — map them to exit code 2.
    """
    click_exceptions = _click_exceptions()

    try:
        rc = app(args=argv, standalone_mode=False)
    except (click_exceptions.UsageError, click_exceptions.BadParameter) as exc:
        # Unknown option / missing argument / similar -> exit 2.
        # We intentionally do NOT catch the broader `click.ClickException`
        # here (issue 8b) — that base class could wrap a downstream domain
        # error whose own exit-code mapping (3/4/5) we want to preserve.
        exc.show(file=sys.stderr)
        return EXIT_USAGE
    except typer.Exit as exc:
        return int(exc.exit_code)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else EXIT_USAGE

    if rc is None:
        return EXIT_OK
    if isinstance(rc, int):
        return rc
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
