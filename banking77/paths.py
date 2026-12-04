"""Default data and artifact locations in the project checkout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "artifacts/project"
