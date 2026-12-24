"""Hydra / OmegaConf helpers."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Load the composed config without starting a Hydra runtime."""
    cfg = OmegaConf.load(CONFIG_DIR / "config.yaml")
    for group in ("data", "features", "models", "policy", "gcp"):
        cfg[group] = OmegaConf.load(CONFIG_DIR / group / "default.yaml")
    if "defaults" in cfg:
        del cfg["defaults"]
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def project_path(*parts: str) -> Path:
    return ROOT.joinpath(*parts)
