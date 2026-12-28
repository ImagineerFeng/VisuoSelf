"""Shared neutral paths and optional plotting helpers for VisuoSelf paper analysis."""

from __future__ import annotations

import os
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT = ANALYSIS_DIR.parent
DATA_DIR = ANALYSIS_DIR / "data"
OUTPUT_ROOT = Path(
    os.environ.get("VISUOSELF_ANALYSIS_OUT", str(ANALYSIS_DIR / "outputs"))
).resolve()
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"
TABLES_DIR = OUTPUT_ROOT / "tables"
FIGURES_DIR = OUTPUT_ROOT / "figures"


def resolve_repo_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to the repository root (handling legacy VisuoSelf/ prefixes)."""
    path = Path(rel_path)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "VisuoSelf":
        candidate = PROJECT.joinpath(*path.parts[1:])
        if candidate.exists() or not (PROJECT / path).exists():
            return candidate
    return PROJECT / path


def repo_rel(path: Path) -> str:
    """Format a path relative to the repository root, or OUTPUT_ROOT when outside."""
    resolved = path.resolve()
    for base in (PROJECT.resolve(), OUTPUT_ROOT.resolve()):
        try:
            return str(resolved.relative_to(base))
        except ValueError:
            continue
    return resolved.name


def should_plot_figures(explicit_flag: bool = False) -> bool:
    """Figures are skipped by default so table reproduction needs no matplotlib or local fonts."""
    if os.environ.get("VISUOSELF_SKIP_FIGURES") == "1":
        return False
    if explicit_flag or os.environ.get("VISUOSELF_PLOT_FIGURES") == "1":
        return True
    return False


def configure_matplotlib_font(matplotlib_mod, font_manager_mod) -> str:
    """Configure an optional custom TTF font (VISUOSELF_FONT_PATH) with graceful serif fallback."""
    font_env = os.environ.get("VISUOSELF_FONT_PATH", "").strip()
    if font_env:
        font_path = Path(font_env).expanduser()
        if font_path.is_file():
            font_manager_mod.fontManager.addfont(str(font_path))
            return font_manager_mod.FontProperties(fname=str(font_path)).get_name()
    available = {f.name for f in font_manager_mod.fontManager.ttflist}
    for candidate in ("Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"):
        if candidate in available:
            return candidate
    return "serif"
