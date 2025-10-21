"""
Path utilities for predictive maintenance project.

Provides centralized path management for all scripts and notebooks.
"""

from pathlib import Path
from typing import Dict


def get_project_root() -> Path:
    """
    Auto-detect project root by looking for marker files.

    Returns:
        Path: Project root directory
    """
    # Start from this file's location
    current = Path(__file__).resolve().parent

    # Walk up until we find project markers
    markers = ['CLAUDE.md', 'requirements.txt', '.git']

    for parent in [current] + list(current.parents):
        if any((parent / marker).exists() for marker in markers):
            return parent

    # Fallback: assume parent of scripts/ is root
    return current.parent


def get_paths() -> Dict[str, Path]:
    """
    Get all project paths.

    Returns:
        Dict with keys: ROOT, DATA_DIR, RAW_DIR, PROC_DIR, MODELS_DIR, REPORTS_DIR, NOTEBOOKS_DIR
    """
    root = get_project_root()

    paths = {
        'ROOT': root,
        'DATA_DIR': root / 'data',
        'RAW_DIR': root / 'data' / 'raw',
        'PROC_DIR': root / 'data' / 'processed',
        'MODELS_DIR': root / 'models',
        'REPORTS_DIR': root / 'reports',
        'NOTEBOOKS_DIR': root / 'notebooks',
        'SCRIPTS_DIR': root / 'scripts',
    }

    return paths


def ensure_dirs(dirs: list) -> None:
    """
    Ensure directories exist.

    Args:
        dirs: List of Path objects to create
    """
    for dir_path in dirs:
        if isinstance(dir_path, Path):
            dir_path.mkdir(parents=True, exist_ok=True)


if __name__ == '__main__':
    # Test the utilities
    paths = get_paths()

    print("Project Paths:")
    print("=" * 60)
    for name, path in paths.items():
        exists = "✓" if path.exists() else "✗"
        print(f"{exists} {name:<15}: {path}")
