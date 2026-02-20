from pathlib import Path
from typing import Literal, Union
from enum import Enum

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EvalMode(Enum):
    OPTION = "option"
    QUESTION = "question"


class Settings(BaseSettings):
    """Application settings."""

    # Ollama Configuration
    ollama_base_url: str = Field(..., alias="OLLAMA_BASE_URL")
    ollama_embedding_model: str = Field(..., alias="OLLAMA_EMBEDDING_MODEL")
    ollama_generator_model: str = Field(..., alias="OLLAMA_GENERATOR_MODEL")
    ollama_judge_model: str = Field(..., alias="OLLAMA_JUDGE_MODEL")

    # Evaluation Configuration
    batch_size: int = 10
    sample_size: Union[int, Literal["all"]] = 100
    random_seed: int = 42
    sampling_method: Literal["sequential", "random"] = "sequential"
    max_concurrency_generate: int = 4
    max_concurrency_judge: int = 8
    max_concurrency_embed: int = 12

    # Paths
    results_dir: Path = Path("results")
    data_dir: Path = Path("data")

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
    )

    def model_post_init(self, __context):
        self.results_dir.mkdir(exist_ok=True)
        self.data_dir.mkdir(exist_ok=True)

    def get_results_subdir(self, mode: EvalMode) -> Path:
        subdir = self.results_dir / mode.value
        subdir.mkdir(exist_ok=True, parents=True)
        return subdir


settings = Settings()