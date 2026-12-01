"""Application configuration for CausalGate."""

from __future__ import annotations

from pathlib import Path
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized, validated settings loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_prefix="CAUSALGATE_",
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    app_name: str = "CausalGate"
    app_version: str = "1.0.0"
    mandatory_warning: str = (
        "Research prototype. Triage aid, not a replacement for security review. Expect false positives."
    )

    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: List[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    # Paths relative to workspace root unless absolute
    data_dir: Path = ROOT_DIR / "data"
    advisories_dir: Path = ROOT_DIR / "data" / "advisories"
    checkpoints_dir: Path = ROOT_DIR / "data" / "checkpoints"
    weights_dir: Path = ROOT_DIR / "weights"
    results_dir: Path = ROOT_DIR / "results"
    db_path: Path = ROOT_DIR / "data" / "causalgate.db"
    kb_dir: Path = Path(__file__).resolve().parent / "kb"

    # Optional adapters & ONNX runtime
    onnx_enabled: bool = True
    joern_bin: str = "joern"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"

    # Privacy & logging
    retain_source: bool = False
    log_level: str = "INFO"

    # Resource limits
    max_source_bytes: int = 65_536
    max_nodes: int = 512
    max_edges: int = 2048
    inference_timeout_sec: float = 15.0
    search_max_depth: int = 10
    search_max_attempts: int = 40
    search_timeout_sec: float = 10.0

    # Dataset & tokenizer defaults
    default_sample_size: int = 20_000
    random_seed: int = 42
    tokenizer_name: str = "bigcode/starcoder2-3b"
    vocab_size: int = 49_152
    node_token_limit: int = 8
    edge_token_limit: int = 16

    # Model architecture defaults
    embed_dim: int = 16
    hidden_dim: int = 128
    num_gnn_layers: int = 5
    dropout: float = 0.08

    def ensure_directories(self) -> None:
        """Create expected runtime directories if absent."""
        for sub in (
            self.data_dir,
            self.data_dir / "raw",
            self.data_dir / "processed",
            self.data_dir / "graphs",
            self.data_dir / "splits",
            self.advisories_dir,
            self.checkpoints_dir,
            self.weights_dir,
            self.results_dir,
            self.results_dir / "training",
            self.results_dir / "evaluation",
            self.results_dir / "robustness",
            self.results_dir / "explanations",
            self.results_dir / "calibration",
            self.results_dir / "benchmarks",
        ):
            sub.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
