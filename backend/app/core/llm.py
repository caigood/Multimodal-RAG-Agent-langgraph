# -*- coding: utf-8 -*-
"""DashScope OpenAI 兼容接口的文本模型工厂。"""
from langchain_openai import ChatOpenAI

from app.core.config import settings


def get_chat_model(model_name: str) -> ChatOpenAI:
    """创建文本 Chat 模型；compatible-mode 仍由阿里云 DashScope 提供。"""
    return ChatOpenAI(
        model=model_name,
        temperature=settings.temperature,
        base_url=settings.dashscope_base_url,
        api_key=settings.dashscope_api_key,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
        max_tokens=settings.max_tokens,
        streaming=False,
    )
