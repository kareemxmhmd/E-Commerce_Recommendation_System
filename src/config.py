import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(
    os.getenv(
        "RECSYS_PROJECT_ROOT",
        Path(__file__).resolve().parents[1],
    )
)


@dataclass(frozen=True)
class PathsConfig:
    """Project directory and artifact paths."""

    root_dir: Path = PROJECT_ROOT
    raw_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    processed_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "processed")
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts" / "models")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts" / "reports")
    ground_truth_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "raw" / "ground_truth" / "user_leaf_pref.csv"
    )


@dataclass(frozen=True)
class KerasNNConfig:
    """Hyperparameters for the simple Keras Dense neural network."""

    embedding_dim: int = 16
    hidden_units: tuple[int, ...] = (64, 32)
    dropout_rate: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 1024
    epochs: int = 5
    early_stopping_patience: int = 2
    random_seed: int = 42
