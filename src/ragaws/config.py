"""Settings come from environment variables. Model ids are never hard-coded: they differ by region and change over time."""

from __future__ import annotations

import os
from dataclasses import dataclass


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    region: str
    opensearch_endpoint: str  # host name only, no scheme
    llm_model_id: str
    vision_model_id: str
    embed_model_id: str = "amazon.titan-embed-text-v2:0"
    embed_dims: int = 1024
    index_name: str = "rag-chunks"
    top_k: int = 6
    max_rewrites: int = 2

    @classmethod
    def from_env(cls, env: dict | None = None) -> "Settings":
        env = dict(os.environ if env is None else env)
        missing = [k for k in ("AWS_REGION", "OPENSEARCH_ENDPOINT", "LLM_MODEL_ID") if not env.get(k)]
        if missing:
            raise ConfigError(f"Missing environment variables: {', '.join(missing)} (see .env.example)")
        endpoint = env["OPENSEARCH_ENDPOINT"].strip().removeprefix("https://").rstrip("/")
        try:
            top_k = int(env.get("TOP_K", "6"))
            max_rewrites = int(env.get("MAX_REWRITES", "2"))
            dims = int(env.get("EMBED_DIMS", "1024"))
        except ValueError as exc:
            raise ConfigError("TOP_K, MAX_REWRITES and EMBED_DIMS must be integers") from exc
        if not (1 <= top_k <= 20 and 0 <= max_rewrites <= 5):
            raise ConfigError("TOP_K must be 1-20 and MAX_REWRITES 0-5")
        if dims not in (256, 512, 1024):
            raise ConfigError("EMBED_DIMS must be 256, 512 or 1024 (Titan Text Embeddings V2)")
        return cls(
            region=env["AWS_REGION"],
            opensearch_endpoint=endpoint,
            llm_model_id=env["LLM_MODEL_ID"],
            vision_model_id=env.get("VISION_MODEL_ID") or env["LLM_MODEL_ID"],
            embed_model_id=env.get("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
            embed_dims=dims,
            index_name=env.get("INDEX_NAME", "rag-chunks"),
            top_k=top_k,
            max_rewrites=max_rewrites,
        )
