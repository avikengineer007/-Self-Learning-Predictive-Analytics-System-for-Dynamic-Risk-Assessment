from pathlib import Path
from src.config import load_config


def test_repo_structure_exists():
    expected_dirs = ["configs", "src", "tests"]
    for d in expected_dirs:
        assert Path(d).is_dir(), f"Missing directory: {d}"


def test_load_default_config():
    cfg = load_config("configs/credit_default.yaml")
    assert cfg["domain"]["name"] == "credit_default"
    assert cfg["domain"]["target_column"] == "default_12m"
    assert "age_group" in cfg["features"]["protected_attributes"]
    assert cfg["risk_bands"]["low_max"] < cfg["risk_bands"]["medium_max"]
