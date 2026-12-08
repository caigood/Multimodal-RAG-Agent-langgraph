# -*- coding: utf-8 -*-
"""
Application Configuration
"""

import os
from dotenv import load_dotenv

load_dotenv()


def _validate_env() -> None:
    """启动时校验必填配置"""
    missing = []
    for key in ["DASHSCOPE_API_KEY", "LLM_MODEL", "EMBEDDING_MODEL", "MULTIMODAL_EMBEDDING_MODEL", "OSS_BUCKET", "PG_HOST", "PG_USER", "PG_PASSWORD", "MILVUS_HOST"]:
        if not os.getenv(key):
            missing.append(key)

    if not os.getenv("OSS_ACCESS_KEY_ID") and not os.getenv("ALIBABA_CLOUD_ACCESS_KEY_ID"):
        missing.append("OSS_ACCESS_KEY_ID 或 ALIBABA_CLOUD_ACCESS_KEY_ID")
    if not os.getenv("OSS_ACCESS_KEY_SECRET") and not os.getenv("ALIBABA_CLOUD_ACCESS_KEY_SECRET"):
        missing.append("OSS_ACCESS_KEY_SECRET 或 ALIBABA_CLOUD_ACCESS_KEY_SECRET")

    if missing:
        raise EnvironmentError(
            f"缺少必要的环境变量，请检查 .env 文件: {', '.join(missing)}"
        )


class Settings:
    # ── LLM ──────────────────────────────────────────────────────────────────
    dashscope_api_key: str = os.getenv("DASHSCOPE_API_KEY", "")
    # 前端只展示这一个模型；所有文本调用统一走 DashScope OpenAI 兼容接口
    default_model: str = os.getenv("LLM_MODEL", "").strip()
    llm_clean_model: str = (
        os.getenv("LLM_CLEAN_MODEL", "").strip() or default_model
    )
    llm_query_analysis_model: str = (
        os.getenv("LLM_QUERY_ANALYSIS_MODEL", "").strip() or llm_clean_model
    )
    # 多模态知识库的生成模型（需支持图片输入）；必须通过 LLM_VISION_MODEL 配置，无默认值
    llm_vision_model: str = os.getenv("LLM_VISION_MODEL", "").strip()
    temperature: float = 0.0
    max_tokens: int = 2000
    timeout: int = 60
    max_retries: int = 2
    dashscope_base_url: str = os.getenv(
        "DASHSCOPE_COMPATIBLE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    # ── Milvus ────────────────────────────────────────────────────────────────
    milvus_host: str = os.getenv("MILVUS_HOST", "localhost")
    milvus_port: int = int(os.getenv("MILVUS_PORT", "19530"))
    milvus_user: str = os.getenv("MILVUS_USER", "")
    milvus_password: str = os.getenv("MILVUS_PASSWORD", "")

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    pg_host: str = os.getenv("PG_HOST", "localhost")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_db: str = os.getenv("PG_DB", "")
    pg_user: str = os.getenv("PG_USER", "")
    pg_password: str = os.getenv("PG_PASSWORD", "")

    # ── Embedding ─────────────────────────────────────────────────────────────
    # 标准（纯文本）知识库使用 EMBEDDING_MODEL；多模态知识库使用 MULTIMODAL_EMBEDDING_MODEL。
    # 维度由创建知识库时指定，不从环境变量读取。
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "")
    multimodal_embedding_model: str = os.getenv("MULTIMODAL_EMBEDDING_MODEL", "")
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "10"))

    # ── 检索与 Rerank ─────────────────────────────────────────────────────────
    rerank_model: str = os.getenv("RERANK_MODEL", "qwen3-rerank")

    # ── OSS ───────────────────────────────────────────────────────────────────
    oss_access_key_id: str = os.getenv("OSS_ACCESS_KEY_ID", os.getenv("ALIBABA_CLOUD_ACCESS_KEY_ID", ""))
    oss_access_key_secret: str = os.getenv("OSS_ACCESS_KEY_SECRET", os.getenv("ALIBABA_CLOUD_ACCESS_KEY_SECRET", ""))
    oss_region: str = os.getenv("OSS_REGION", "cn-shanghai")
    oss_endpoint: str = os.getenv("OSS_ENDPOINT", "https://oss-cn-shanghai.aliyuncs.com")
    oss_bucket: str = os.getenv("OSS_BUCKET", "")

    # ── API Server ────────────────────────────────────────────────────────────
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    api_reload: bool = os.getenv("API_RELOAD", "false").lower() == "true"
    api_title: str = "Knowledge Agent API"
    api_version: str = "1.0.0"
    cors_origins: list = ["*"]
    ssl_verify: bool = os.getenv("SSL_VERIFY", "false").lower() == "true"

    # ── Tavily 搜索 ───────────────────────────────────────────────────────────
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    tavily_api_url: str = os.getenv("TAVILY_API_URL", "https://api.tavily.com/search")

    # ── Email SMTP ───────────────────────────────────────────────────────────
    smtp_host: str = os.getenv("SMTP_HOST", "")
    smtp_port: int = int(os.getenv("SMTP_PORT", "465"))
    smtp_user: str = os.getenv("SMTP_USER", "")
    smtp_password: str = os.getenv("SMTP_PASSWORD", "")
    smtp_from_name: str = os.getenv("SMTP_FROM_NAME", "RAG知识库助手")
    smtp_use_ssl: bool = os.getenv("SMTP_USE_SSL", "true").lower() == "true"

    def __init__(self):
        _validate_env()


settings = Settings()


# ── Embedding 维度 ────────────────────────────────────────────────────────────
# 环境变量只负责“用哪个向量模型”，维度由知识库创建时选择。
# 已知模型的合法维度在此维护；未知模型使用通用候选列表。
EMBEDDING_MODEL_DIMENSIONS = {
    "text-embedding-v3": [1024, 768, 512, 256, 128, 64],
    "text-embedding-v4": [2048, 1536, 1024, 768, 512, 256, 128, 64],
    "qwen3-vl-embedding": [2560, 2048, 1536, 1024, 768, 512, 256],
    "tongyi-embedding-vision-plus-2026-03-06": [1152, 1024, 512, 256, 128, 64],
    "tongyi-embedding-vision-flash-2026-03-06": [768, 512, 256, 128, 64],
}
DEFAULT_EMBEDDING_DIMENSIONS = [1024, 1536, 2048, 768, 512, 256, 128, 64]


def get_embedding_dimensions(model: str) -> list:
    """返回指定向量模型的可选维度；未知模型返回通用候选列表。"""
    return list(EMBEDDING_MODEL_DIMENSIONS.get(model, DEFAULT_EMBEDDING_DIMENSIONS))


def get_kb_embedding_model(kb_type: str = "standard") -> str:
    """按知识库类型返回 env 中配置的向量模型。"""
    return settings.multimodal_embedding_model if kb_type == "multimodal" else settings.embedding_model


# 只暴露环境变量 LLM_MODEL 配置的模型，前端模型选择器与后端校验共用这一份数据。
SUPPORTED_MODELS = {
    settings.default_model: {
        "name": settings.default_model,
        "description": "环境变量 LLM_MODEL 配置的模型",
        "provider": "dashscope",
        "max_tokens": 32000,
    },
}


class SuccessMessages:
    API_READY = "Knowledge Agent API is ready"
