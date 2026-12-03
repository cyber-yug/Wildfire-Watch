"""WildfireWatch: Alberta township-day wildfire occurrence modeling."""

from pathlib import Path

from wildfirewatch.utils.paths import load_yaml, project_root

__version__ = "0.1.0"
__all__ = ["__version__", "project_root", "load_yaml", "PROJECT_ROOT"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
