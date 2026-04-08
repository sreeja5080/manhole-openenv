from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"


@dataclass(slots=True)
class EnvironmentConfig:
    num_manholes: int = 3
    max_steps: int = 50
    cleaning_budget: int = 6
    overflow_threshold: float = 0.98
    seed: int = 42


@dataclass(slots=True)
class AgentConfig:
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 20_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    target_update_steps: int = 200
    hidden_dim: int = 128
    train_start_size: int = 1_000
    device: str = "cpu"


@dataclass(slots=True)
class TrainingConfig:
    episodes: int = 250
    max_steps_per_episode: int = 50
    model_path: Path = field(default_factory=lambda: CHECKPOINT_DIR / "dqn_manhole.pth")
    plot_path: Path = field(default_factory=lambda: OUTPUT_DIR / "training_rewards.png")
    metrics_path: Path = field(default_factory=lambda: OUTPUT_DIR / "training_metrics.csv")
    moving_average_window: int = 10
    log_interval: int = 10
    evaluation_episodes: int = 5


@dataclass(slots=True)
class ProjectConfig:
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def ensure_output_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
