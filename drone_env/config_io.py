"""JSON parameter overrides and sortable iter-first run directory naming (no Isaac Sim dependency)."""
from __future__ import annotations

from datetime import datetime as _RealDateTime
import importlib
import json
from pathlib import Path
import re
from typing import Any

_ACTIVE_OVERRIDES: dict[str, Any] | None = None
_ITER_PREFIX_RE = re.compile(r"^iter(\d+)(?:[_-](.*))?$", re.IGNORECASE)
_TIMESTAMP_FMT = "%Y-%m-%d_%H-%M-%S"


def load_json_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"JSON config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"JSON config root must be an object, got {type(data).__name__}")
    unknown = set(data.keys()) - {"description", "env", "ppo", "run"}
    if unknown:
        raise KeyError(f"Unknown top-level JSON keys: {sorted(unknown)}")
    return data


def set_active_config(path: str | Path | None) -> dict[str, Any] | None:
    global _ACTIVE_OVERRIDES
    if path is None:
        _ACTIVE_OVERRIDES = None
        return None
    _ACTIVE_OVERRIDES = load_json_config(path)
    return _ACTIVE_OVERRIDES


def _flatten(mapping: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, val in mapping.items():
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            items.extend(_flatten(val, full))
        else:
            items.append((full, val))
    return items


def apply_overrides(target: Any, overrides: dict[str, Any], *, section: str = "") -> list[str]:
    applied: list[str] = []
    for dotted, raw_val in _flatten(overrides):
        parts = dotted.split(".")
        obj = target
        for part in parts[:-1]:
            if not hasattr(obj, part):
                raise KeyError(f"Invalid override '{section}.{dotted}': missing '{part}'")
            obj = getattr(obj, part)
        leaf = parts[-1]
        if not hasattr(obj, leaf):
            raise KeyError(f"Invalid override '{section}.{dotted}': missing '{leaf}'")
        cur = getattr(obj, leaf)
        val = tuple(raw_val) if isinstance(cur, tuple) and isinstance(raw_val, list) else raw_val
        setattr(obj, leaf, val)
        applied.append(dotted)
    return applied


def apply_active_section(target: Any, section: str) -> list[str]:
    if _ACTIVE_OVERRIDES is None or section not in _ACTIVE_OVERRIDES:
        return []
    return apply_overrides(target, _ACTIVE_OVERRIDES[section], section=section)


def format_run_dir_name(
    run_name: str | None = None,
    iter_num: int | None = None,
    now: _RealDateTime | None = None,
) -> str:
    """Format sortable run folder name ``iter<NN>_<name>_<YYYY-MM-DD_HH-MM-SS>``."""
    stamp = (now or _RealDateTime.now()).strftime(_TIMESTAMP_FMT)
    label = (run_name or "").strip().strip("_-")
    resolved_iter = iter_num
    if label:
        match = _ITER_PREFIX_RE.match(label)
        if match:
            if resolved_iter is None:
                resolved_iter = int(match.group(1))
            label = (match.group(2) or "").strip("_-")
    parts: list[str] = []
    if resolved_iter is not None:
        parts.append(f"iter{resolved_iter:02d}")
    if label:
        parts.append(label)
    parts.append(stamp)
    return "_".join(parts)


def extract_run_name_arg(forwarded: list[str]) -> tuple[str | None, list[str]]:
    name: str | None = None
    rem: list[str] = []
    i = 0
    while i < len(forwarded):
        tok = forwarded[i]
        if tok == "--run_name" and i + 1 < len(forwarded):
            name = forwarded[i + 1]
            i += 2
            continue
        if tok.startswith("--run_name="):
            name = tok.split("=", 1)[1]
            i += 1
            continue
        rem.append(tok)
        i += 1
    return name, rem


def install_rsl_rl_run_dir_hook(formatted_name: str) -> bool:
    try:
        backend = importlib.import_module("isaaclab_rl.entrypoints.backends.train_rsl_rl")
    except ImportError:
        return False

    class _IterFirstDateTime(_RealDateTime):
        def strftime(self, fmt: str) -> str:
            if fmt == _TIMESTAMP_FMT:
                return formatted_name
            return super().strftime(fmt)

    backend.datetime = _IterFirstDateTime
    return True
