from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_remote_url: str = "http://localhost:11434/v1"
    ollama_local_url: str = "http://localhost:11435/v1"
    model_agent_a: str = "qwen3.6:35b"
    model_agent_b: str = "gemma4:31b"
    model_slm: str = "qwen3.5:9b"
    score_threshold: int = 8
    max_iterations: int = 5
    request_timeout: int = 120
    judge_max_tokens: int | None = None
    judge_num_ctx: int | None = 16384


settings = Settings()
