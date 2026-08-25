"""Config dataclass and precedence resolver.

Precedence (highest to lowest): CLI > env (`BIRDEYE_*`) > TOML file > built-in
default. `load()` returns the resolved `Config` plus a provenance map keyed by
field name with values in `{"cli", "env", "file", "default"}`.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from .errors import ConfigError

AFTrust = Literal["trust", "cross-check"]
Strategy = Literal["af-first", "hybrid", "detector-always"]
OutputFormat = Literal["pretty", "csv"]
BatchMode = Literal["full", "fast"]
ProvenanceSource = Literal["cli", "env", "file", "default"]

DEFAULT_CONFIG_PATH = Path("~/.config/birdeye/config.toml").expanduser()

_SUPPORTED_STRATEGIES: tuple[str, ...] = ("af-first", "hybrid", "detector-always")
_SUPPORTED_AF_TRUST: tuple[str, ...] = ("trust", "cross-check")
_SUPPORTED_OUTPUT: tuple[str, ...] = ("pretty", "csv")
_SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "cuda", "mps", "xpu", "cpu")
# Phase 2: valid `batch --output` list members.
_SUPPORTED_BATCH_FORMATS: tuple[str, ...] = ("html", "csv", "json", "sqlite")
_SUPPORTED_MODES: tuple[str, ...] = ("full", "fast")


def _default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


@dataclass(frozen=True)
class Config:
    """Resolved, validated user configuration."""

    crop_radius: int = 64
    search_radius: int = 384
    detection_crop: int = 1024
    surround_inner: int = 64
    surround_outer: int = 192
    af_trust: AFTrust = "trust"
    strategy: Strategy = "af-first"
    output: OutputFormat = "pretty"
    out: Path | None = None
    threshold_perfect: float = 0.85
    threshold_good: float = 0.65
    threshold_soft: float = 0.40
    device: str = "auto"
    model: str = "yolov8l.pt"
    imgsz: int = 1280
    conf: float = 0.25
    # Phase 2: batch + suggestion fields.
    workers: int = field(default_factory=_default_workers)
    out_dir: Path | None = None
    force: bool = False
    recursive: bool = True
    output_formats: tuple[str, ...] = ("html", "csv")
    suggest_enable: bool = True
    suggest_min_subject_frac: float = 0.15
    suggest_edge_margin_frac: float = 0.05
    suggest_clip_frac: float = 0.02
    suggest_lum_low: float = 0.15
    suggest_lum_high: float = 0.85
    # Diagnostics: when True, the batch pipeline timestamps every stage
    # transition per image and writes a P50/P90/max summary to stderr plus
    # a per-image profile.csv into out_dir. Default off; the always-on
    # stamping in reader/worker is sub-µs and not gated by this.
    profile_stages: bool = False
    # Embedded-JPEG triage (batch only). When True, the worker emits the
    # embedded preview JPEG via extract_thumb() before demosaic; the main
    # process runs a fast YOLO pass on the preview and short-circuits
    # bird-empty files to verdict="no_detection" without ever calling
    # libraw postprocess. Single-image `check` ignores this field.
    triage: bool = False
    triage_imgsz: int = 640
    # Default lowered from spec-stated 0.10 to 0.05 after the validation
    # harness on examples/raw/ showed recall = 88.9% at 0.10 (one
    # distant-bird CR3 missed). At 0.05 recall is 100% on the calibration
    # set; the spec § 8 A2 / § 12 fallback explicitly authorizes this
    # drop. Users with denser bird-empty shoots can raise it back via
    # --triage-conf at the cost of risking a missed distant bird.
    triage_conf: float = 0.05
    triage_near_miss_log: float = 0.02
    triage_in_flight_cap: int = 2
    # Mode B (selective-read preview pipeline). When ``mode == "fast"``
    # the batch reader pulls only the embedded full-res JPEG preview
    # bytes per file instead of the whole RAW; the worker decodes that
    # JPEG to RGB and parses EXIF from CMT2/IFD0. Default ``full``
    # preserves byte-identical pre-change behaviour. Mutually exclusive
    # with ``triage``; rejected at config validation if both set.
    mode: BatchMode = "full"
    mode_b_head_read_bytes: int = 262144
    mode_b_preview_max_bytes: int = 16 * 1024 * 1024


# Map field name -> ENV var
_ENV_KEYS: dict[str, str] = {
    "crop_radius": "BIRDEYE_CROP_RADIUS",
    "search_radius": "BIRDEYE_SEARCH_RADIUS",
    "detection_crop": "BIRDEYE_DETECTION_CROP",
    "surround_inner": "BIRDEYE_SURROUND_INNER",
    "surround_outer": "BIRDEYE_SURROUND_OUTER",
    "af_trust": "BIRDEYE_AF_TRUST",
    "strategy": "BIRDEYE_STRATEGY",
    "output": "BIRDEYE_OUTPUT",
    "out": "BIRDEYE_OUT",
    "threshold_perfect": "BIRDEYE_THRESHOLD_PERFECT",
    "threshold_good": "BIRDEYE_THRESHOLD_GOOD",
    "threshold_soft": "BIRDEYE_THRESHOLD_SOFT",
    "device": "BIRDEYE_DEVICE",
    "model": "BIRDEYE_MODEL",
    "imgsz": "BIRDEYE_IMGSZ",
    "conf": "BIRDEYE_CONF",
    # Phase 2.
    "workers": "BIRDEYE_WORKERS",
    "out_dir": "BIRDEYE_OUT_DIR",
    "force": "BIRDEYE_FORCE",
    "recursive": "BIRDEYE_RECURSIVE",
    "output_formats": "BIRDEYE_OUTPUT_FORMATS",
    "suggest_enable": "BIRDEYE_SUGGEST_ENABLE",
    "suggest_min_subject_frac": "BIRDEYE_SUGGEST_SUBJECT_FRAC",
    "suggest_edge_margin_frac": "BIRDEYE_SUGGEST_EDGE_MARGIN",
    "suggest_clip_frac": "BIRDEYE_SUGGEST_CLIP_FRAC",
    "suggest_lum_low": "BIRDEYE_SUGGEST_LUM_LOW",
    "suggest_lum_high": "BIRDEYE_SUGGEST_LUM_HIGH",
    "profile_stages": "BIRDEYE_PROFILE_STAGES",
    "triage": "BIRDEYE_TRIAGE",
    "triage_imgsz": "BIRDEYE_TRIAGE_IMGSZ",
    "triage_conf": "BIRDEYE_TRIAGE_CONF",
    "triage_near_miss_log": "BIRDEYE_TRIAGE_NEAR_MISS_LOG",
    "triage_in_flight_cap": "BIRDEYE_TRIAGE_IN_FLIGHT_CAP",
    "mode": "BIRDEYE_MODE",
    "mode_b_head_read_bytes": "BIRDEYE_MODE_B_HEAD_READ_BYTES",
    "mode_b_preview_max_bytes": "BIRDEYE_MODE_B_PREVIEW_MAX_BYTES",
}


def _coerce_bool(name: str, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return bool(raw)
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in {"1", "true", "yes", "on"}:
            return True
        if norm in {"0", "false", "no", "off", ""}:
            return False
    raise ConfigError(f"{name!r} must be a boolean, got {raw!r}")


def parse_output_formats(raw: Any) -> tuple[str, ...]:
    """Parse a comma-separated batch `--output` list.

    Accepts a string ("html,csv"), a list/tuple, or already-parsed values.
    Empty / all-unknown -> ConfigError so the CLI can map to exit 2.
    Duplicates are deduplicated silently while preserving first-seen order.
    """
    if isinstance(raw, (list, tuple)):
        parts = [str(x) for x in raw]
    else:
        parts = [p.strip() for p in str(raw).split(",")]
    parts = [p.lower() for p in parts if p]
    if not parts:
        raise ConfigError("output formats list is empty")
    seen: list[str] = []
    bad: list[str] = []
    for p in parts:
        if p not in _SUPPORTED_BATCH_FORMATS:
            bad.append(p)
            continue
        if p not in seen:
            seen.append(p)
    if bad and not seen:
        raise ConfigError(
            f"unknown output format(s): {','.join(bad)}; "
            f"valid formats: {','.join(_SUPPORTED_BATCH_FORMATS)}"
        )
    if bad:
        raise ConfigError(
            f"unknown output format(s): {','.join(bad)}; "
            f"valid formats: {','.join(_SUPPORTED_BATCH_FORMATS)}"
        )
    return tuple(seen)


def _field_names() -> tuple[str, ...]:
    return tuple(f.name for f in fields(Config))


def _coerce(name: str, raw: Any) -> Any:
    """Coerce a raw string (from env or TOML) to the field's runtime type."""
    if name in {"crop_radius", "detection_crop", "surround_inner", "surround_outer", "imgsz"}:
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be an integer, got {raw!r}") from exc
        if value <= 0:
            raise ConfigError(f"{name!r} must be positive, got {value}")
        return value
    if name == "search_radius":
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be an integer, got {raw!r}") from exc
        if value < 0:
            raise ConfigError(f"{name!r} must be non-negative, got {value}")
        return value
    if name in {"threshold_perfect", "threshold_good", "threshold_soft"}:
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be a float, got {raw!r}") from exc
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"{name!r} must be in [0.0, 1.0], got {value}")
        return value
    if name == "af_trust":
        if raw not in _SUPPORTED_AF_TRUST:
            raise ConfigError(
                f"af_trust must be one of {_SUPPORTED_AF_TRUST}, got {raw!r}"
            )
        return raw
    if name == "strategy":
        if raw not in _SUPPORTED_STRATEGIES:
            raise ConfigError(
                f"strategy {raw!r} is not supported; "
                f"available: {_SUPPORTED_STRATEGIES}"
            )
        return raw
    if name == "device":
        if raw not in _SUPPORTED_DEVICES:
            raise ConfigError(
                f"device must be one of {_SUPPORTED_DEVICES}, got {raw!r}"
            )
        return raw
    if name == "model":
        return str(raw)
    if name == "conf":
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be a float, got {raw!r}") from exc
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"{name!r} must be in [0.0, 1.0], got {value}")
        return value
    if name == "output":
        if raw not in _SUPPORTED_OUTPUT:
            raise ConfigError(
                f"output must be one of {_SUPPORTED_OUTPUT}, got {raw!r}"
            )
        return raw
    if name == "out":
        if raw in (None, ""):
            return None
        return Path(str(raw)).expanduser()
    if name == "workers":
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be an integer, got {raw!r}") from exc
        if value < 1:
            raise ConfigError(f"workers must be >= 1, got {value}")
        return value
    if name == "out_dir":
        if raw in (None, ""):
            return None
        return Path(str(raw)).expanduser()
    if name in {"force", "recursive", "suggest_enable", "profile_stages", "triage"}:
        return _coerce_bool(name, raw)
    if name == "triage_imgsz":
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be an integer, got {raw!r}") from exc
        if value < 320 or value > 1280:
            raise ConfigError(
                f"triage_imgsz must be in [320, 1280], got {value}"
            )
        if value % 32 != 0:
            raise ConfigError(
                f"triage_imgsz must be a multiple of 32, got {value}"
            )
        return value
    if name == "triage_conf":
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be a float, got {raw!r}") from exc
        if not (0.0 < value < 1.0):
            raise ConfigError(
                f"triage_conf must be in (0.0, 1.0), got {value}"
            )
        return value
    if name == "triage_near_miss_log":
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be a float, got {raw!r}") from exc
        if value < 0.0 or value >= 1.0:
            raise ConfigError(
                f"triage_near_miss_log must be in [0.0, 1.0), got {value}"
            )
        return value
    if name == "triage_in_flight_cap":
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be an integer, got {raw!r}") from exc
        if value < 1:
            raise ConfigError(
                f"triage_in_flight_cap must be >= 1, got {value}"
            )
        return value
    if name == "output_formats":
        return parse_output_formats(raw)
    if name == "mode":
        norm = str(raw).strip().lower()
        if norm not in _SUPPORTED_MODES:
            raise ConfigError(
                f"mode must be one of {_SUPPORTED_MODES}, got {raw!r}"
            )
        return norm
    if name == "mode_b_head_read_bytes":
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"{name!r} must be an integer, got {raw!r}"
            ) from exc
        if value < 65536:
            raise ConfigError(
                f"mode_b_head_read_bytes must be >= 65536, got {value}"
            )
        return value
    if name == "mode_b_preview_max_bytes":
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"{name!r} must be an integer, got {raw!r}"
            ) from exc
        if value < 1048576:
            raise ConfigError(
                f"mode_b_preview_max_bytes must be >= 1048576, got {value}"
            )
        return value
    if name in {
        "suggest_min_subject_frac",
        "suggest_edge_margin_frac",
        "suggest_clip_frac",
        "suggest_lum_low",
        "suggest_lum_high",
    }:
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{name!r} must be a float, got {raw!r}") from exc
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"{name!r} must be in [0.0, 1.0], got {value}")
        return value
    raise ConfigError(f"unknown config field {name!r}")


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ConfigError(f"could not read config file {path}: {exc}") from exc
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"malformed TOML in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"config file {path} did not parse to a table")
    return parsed


def _warn_unknown_keys(
    file_data: dict[str, Any], known: Iterable[str], logger: Any
) -> None:
    unknown = sorted(set(file_data) - set(known))
    if unknown:
        logger.warning(
            "ignoring unknown config keys: %s", ", ".join(unknown)
        )


def load(
    cli_overrides: dict[str, Any] | None = None,
    config_path: Path | None = None,
    env: dict[str, str] | None = None,
    logger: Any | None = None,
) -> tuple[Config, dict[str, ProvenanceSource]]:
    """Resolve config from defaults, file, env, and CLI in that order.

    Parameters
    ----------
    cli_overrides
        Mapping of field name -> raw CLI value, only for fields the user
        actually set on the command line. `None`/missing fields fall through.
    config_path
        TOML config path. `None` uses `~/.config/birdeye/config.toml` if it
        exists; missing file is fine, malformed file raises `ConfigError`.
    env
        Override of `os.environ`, used in tests.
    logger
        `logging.Logger`-like sink for the "unknown keys" warning. Defaults to
        a module-local logger.
    """
    import logging

    log = logger if logger is not None else logging.getLogger(__name__)
    cli_overrides = dict(cli_overrides or {})
    env = dict(env if env is not None else os.environ)

    path = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    file_data: dict[str, Any] = _read_toml(path) if path.exists() else {}
    _warn_unknown_keys(file_data, _field_names(), log)

    resolved: dict[str, Any] = {}
    provenance: dict[str, ProvenanceSource] = {}

    for name in _field_names():
        if name in cli_overrides and cli_overrides[name] is not None:
            resolved[name] = _coerce(name, cli_overrides[name])
            provenance[name] = "cli"
            continue
        env_key = _ENV_KEYS.get(name)
        if env_key and env.get(env_key) not in (None, ""):
            resolved[name] = _coerce(name, env[env_key])
            provenance[name] = "env"
            continue
        if name in file_data:
            resolved[name] = _coerce(name, file_data[name])
            provenance[name] = "file"
            continue
        # default from the dataclass (supports both default and default_factory)
        default_field = next(f for f in fields(Config) if f.name == name)
        from dataclasses import MISSING
        if default_field.default is not MISSING:
            resolved[name] = default_field.default
        elif default_field.default_factory is not MISSING:  # type: ignore[misc]
            resolved[name] = default_field.default_factory()  # type: ignore[misc]
        provenance[name] = "default"

    cfg = Config(**resolved)
    _validate(cfg)
    return cfg, provenance


def _validate(cfg: Config) -> None:
    if cfg.surround_outer <= cfg.surround_inner:
        raise ConfigError(
            "surround_outer must be greater than surround_inner "
            f"(got inner={cfg.surround_inner}, outer={cfg.surround_outer})"
        )
    thresholds = (cfg.threshold_soft, cfg.threshold_good, cfg.threshold_perfect)
    if not (thresholds[0] < thresholds[1] < thresholds[2]):
        raise ConfigError(
            "thresholds must satisfy soft < good < perfect "
            f"(got soft={thresholds[0]}, good={thresholds[1]}, perfect={thresholds[2]})"
        )
    if cfg.triage_near_miss_log > cfg.triage_conf:
        raise ConfigError(
            "triage_near_miss_log must be <= triage_conf "
            f"(got near_miss_log={cfg.triage_near_miss_log}, "
            f"triage_conf={cfg.triage_conf})"
        )
    if cfg.mode == "fast" and cfg.triage:
        # Both skip libraw; combining them is meaningless. Reject at
        # config-validation time with a clear message (spec § 4.1).
        raise ConfigError(
            "--triage and --mode fast both skip libraw; pick one"
        )
