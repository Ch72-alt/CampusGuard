"""Import and provenance helpers for the verified course-report projects."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from .config import SystemConfig


def install_legacy_paths(config: SystemConfig) -> None:
    """Put both source roots first on sys.path without copying their code."""
    for root in (config.legacy_root, config.fewshot_root):
        text = str(Path(root).resolve())
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)


def import_legacy(config: SystemConfig, module_name: str) -> ModuleType:
    install_legacy_paths(config)
    return importlib.import_module(module_name)


def get_symbol(config: SystemConfig, module_name: str, symbol: str) -> Any:
    module = import_legacy(config, module_name)
    if not hasattr(module, symbol):
        raise ImportError(f"{module_name} 缺少符号 {symbol}")
    return getattr(module, symbol)

