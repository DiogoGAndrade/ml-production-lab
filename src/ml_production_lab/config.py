"""Project paths and TOML configuration."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def from_environment(cls) -> "Paths":
        """MLPL_ROOT if set, otherwise the repository containing this source tree."""
        override = os.environ.get("MLPL_ROOT")
        return cls(Path(override) if override else Path(__file__).resolve().parents[2])

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def db(self) -> Path:
        return self.artifacts / "mlpl.db"

    @property
    def models(self) -> Path:
        return self.artifacts / "models"

    @property
    def reports(self) -> Path:
        return self.artifacts / "reports"

    def config(self, name: str) -> dict:
        with (self.configs / f"{name}.toml").open("rb") as handle:
            return tomllib.load(handle)
