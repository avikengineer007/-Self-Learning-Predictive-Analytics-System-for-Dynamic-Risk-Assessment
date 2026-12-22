from pathlib import Path
from typing import Any
import yaml


def load_config(config_path: str | Path = "configs/credit_default.yaml") -> dict[str, Any]:
    """Load domain configuration from a YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
