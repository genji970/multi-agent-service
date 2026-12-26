"""Read literal exports from the same file used by the SGLang launcher."""

from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    NonNegativeInt,
    PositiveFloat,
)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_min_length=1)

    MODEL_PROVIDER: Literal["openai", "local"]
    OPENAI_MODEL: str
    OPENAI_BASE_URL: str = Field(pattern=r"^https?://[^/\s]+")
    LOCAL_MODEL: str
    SGLANG_HOST: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    SGLANG_BIND_HOST: str
    SGLANG_PORT: int = Field(ge=1, le=65535)
    SGLANG_TOOL_PARSER: str = Field(default="", min_length=0)
    MAX_ACTIVE_RUNS: PositiveInt
    MAX_PARALLEL_TASKS: PositiveInt
    MAX_REVISIONS: NonNegativeInt
    RUN_TIMEOUT_SECONDS: PositiveInt
    MODEL_TIMEOUT_SECONDS: PositiveInt

    MCP_GITHUB_REPO: str = Field(
        default="",
        min_length=0,
        pattern=r"^([a-zA-Z0-9_-]+/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)?$",
    )
    MCP_FILESYSTEM_ROOT: str = Field(default="", min_length=0)
    MCP_POSTGRES_ENABLED: bool = False
    MCP_POSTGRES_TABLES: str = Field(default="", min_length=0)

    HF_CHECKPOINT_REPO: str
    CHECKPOINT_DIR: str
    TRAIN_SAVE_STEPS: PositiveInt
    TRAIN_MAX_LENGTH: PositiveInt
    TRAIN_LEARNING_RATE: PositiveFloat
    SERVE_CHECKPOINT: bool
    GRPO_SEED: NonNegativeInt
    GRPO_ROUNDS: PositiveInt
    GRPO_GROUPS_PER_ROUND: PositiveInt
    GRPO_GROUP_SIZE: int = Field(ge=2)
    GRPO_MAX_NEW_TOKENS: PositiveInt
    GRPO_EPOCHS: PositiveInt
    GRPO_CLIP: float = Field(gt=0, lt=1)
    GRPO_KL_BETA: float = Field(ge=0)
    GRPO_EVAL_SIZE: PositiveInt

    @property
    def model(self):
        if self.MODEL_PROVIDER == "local":
            return self.LOCAL_MODEL + (":orbit" if self.SERVE_CHECKPOINT else "")
        return self.OPENAI_MODEL

    @property
    def endpoint(self):
        if self.MODEL_PROVIDER == "local":
            return f"http://{self.SGLANG_HOST}:{self.SGLANG_PORT}/v1"
        return self.OPENAI_BASE_URL


settings = Settings.model_validate(
    dotenv_values(Path(__file__).resolve().parents[1] / "config.sh", interpolate=False)
)
