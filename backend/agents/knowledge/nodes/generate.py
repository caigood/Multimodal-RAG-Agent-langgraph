# -*- coding: utf-8 -*-
"""
Node: Generate
Generates answer based on retrieved context using DashScope compatible-mode chat API.
"""

import re
import logging
from dataclasses import replace
from typing import Dict, Any, List

from langchain_core.messages import AIMessage

from ..state import KnowledgeAgentState
from app.core.config import settings
from app.core.llm import get_chat_model
from app.core.prompts import (
    KNOWLEDGE_GENERATE_SYSTEM_GREETING,
    KNOWLEDGE_GENERATE_SYSTEM,
    KNOWLEDGE_GENERATE_SYSTEM_IMAGE,
    KNOWLEDGE_GENERATE_SYSTEM_MULTIMODAL,
)

logger = logging.getLogger(__name__)


def _chunk_to_source_block(chunk, index: int) -> str:
    """将单个 chunk 转换为带索引的源文本块"""
    # 提取字段（兼容 dict 和 object 两种格式）
    if isinstance(chunk, dict):
        content = chunk.get("content", "")
        file_name = chunk.get("file_name") or chunk.get("metadata", {}).get("file_name", "")
        title = chunk.get("title") or file_name or "未知来源"
        chunk_id = chunk.get("chunk_id") or chunk.get("id", "")
    else:
        content = getattr(chunk, "content", "")
        file_name = getattr(chunk, "file_name", "") or ""
        title = getattr(chunk, "title", None) or getattr(chunk, "source", None) or file_name or "未知来源"
        chunk_id = getattr(chunk, "chunk_id", "") or getattr(chunk, "id", "")

    # 截断超长内容
    max_len = 800
    if len(content) > max_len:
        content = content[:max_len] + "..."

    return (
        f'  <source name="{title}">\n'
        f'    <chunk index="{index}">\n'
        f'      <id>{chunk_id}</id>\n'
        f"      <content>{content}</content>\n"
        f"    </chunk>\n"
        f"  </source>"
    )


def _collect_image_placeholders(chunks: list) -> list:
    """从 chunks 中收集图片占位符"""
    placeholders = []
    pattern = re.compile(r"<<IMAGE:[0-9a-fA-F]+>>")
    for chunk in chunks:
        if isinstance(chunk, dict):
            content = chunk.get("content", "")
        else:
            content = getattr(chunk, "content", "") or ""
        found = pattern.findall(content)
        placeholders.extend(found)
    return placeholders


def _sanitize_image_placeholders(answer: str, image_map: dict) -> str:
    """移除 LLM 捏造的非法占位符，只保留 image_map 中存在的合法占位符"""
    if not image_map:
        return answer
    valid_keys = set(image_map.keys())  # e.g. {"<<IMAGE:9593bf16>>", ...}

    def _replace(m):
        placeholder = m.group(0)
        return placeholder if placeholder in valid_keys else ""

    return re.sub(r'<<IMAGE:[0-9a-fA-F]{8}>>', _replace, answer)


def _convert_messages_to_dicts(messages) -> list:
    """Convert LangChain BaseMessage list to plain dicts for DashScope"""
    result = []
    for msg in messages:
        if hasattr(msg, "type"):
            if msg.type == "human":
                result.append({"role": "user", "content": msg.content})
            elif msg.type == "ai":
                result.append({"role": "assistant", "content": msg.content or ""})
            elif msg.type == "system":
                result.append({"role": "system", "content": msg.content})
        elif isinstance(msg, dict):
            result.append(msg)
    return result


def build_sources_from_reranked(reranked_chunks: list) -> List[Dict[str, Any]]:
    """与 generate 节点一致的 sources 列表（供 meta 事件与最终 state 使用）"""
    sources = []
    for chunk in reranked_chunks:
        if isinstance(chunk, dict):
            file_name = chunk.get("file_name") or chunk.get("metadata", {}).get("file_name", "")
            title = chunk.get("title") or chunk.get("metadata", {}).get("title") or file_name or "未知来源"
            sources.append({
                "id": chunk.get("id", ""),
                "title": title,
                "file_name": file_name,
                "content": chunk.get("content", "")[:200],
                "score": chunk.get("score", 0.0),
                "metadata": chunk.get("metadata", {}),
            })
        else:
            file_name = getattr(chunk, "file_name", "") or ""
            title = getattr(chunk, "title", None) or getattr(chunk, "source", None) or file_name or "未知来源"
            sources.append({
                "id": getattr(chunk, "chunk_id", ""),
                "title": title,
                "file_name": file_name,
                "content": (getattr(chunk, "content", "") or "")[:200],
                "score": getattr(chunk, "score", 0.0),
                "metadata": getattr(chunk, "metadata", {}) or {},
            })
    return sources


def prepare_generation_context(state: KnowledgeAgentState, config=None) -> Dict[str, Any]:
    """
    构建 LLM 请求上下文（不含实际调用），供 generate_answer 使用。
    返回 dict：messages, model_name, image_map, context_text, reranked_chunks,
    is_multimodal_kb, is_image_mode, query, rag_config
    """
    query = state["standalone_query"]
    reranked_chunks = state.get("merged_chunks") or []
    rag_config = state["config"]
    conversation_messages = state.get("messages", [])

    if config:
        model_name = config.get("configurable", {}).get("model") or rag_config.model
    else:
        model_name = rag_config.model or settings.default_model

    is_multimodal_kb = getattr(rag_config, "kb_type", "standard") == "multimodal"
    query_image_url = getattr(rag_config, "query_image_url", None)
    if is_multimodal_kb:
        if not settings.llm_vision_model:
            raise RuntimeError("多模态知识库缺少生成模型：请在 backend/.env 中配置 LLM_VISION_MODEL")
        model_name = settings.llm_vision_model

    image_map: dict = {}

    collection = rag_config.collection
    is_image_mode = False
    if collection:
        try:
            from app.db import get_kb_repository
            kb = get_kb_repository().get_by_name(collection)
            is_image_mode = bool(kb and kb.get("image_mode"))
        except Exception:
            pass

    # ── 向量切片（merged_chunks）：做去重，保留所有 unique chunk_id ─────────────

    seen_ids: set = set()
    unique_vector_chunks: list = []
    for c in reranked_chunks:
        cid = c.get("chunk_id") or c.get("id") or "" if isinstance(c, dict) else getattr(c, "chunk_id", None) or ""
        if cid and cid not in seen_ids:
            seen_ids.add(cid)
            unique_vector_chunks.append(c)

    # ── 渲染向量上下文 ─────────────────────────────────────────────────────
    vector_ctx_parts = [_chunk_to_source_block(chunk, i - 1) for i, chunk in enumerate(unique_vector_chunks, 1)]

    if vector_ctx_parts:
        vector_ctx_parts.insert(0, "<knowledge_base>")
        vector_ctx_parts.append("</knowledge_base>")
    vector_context_text = "\n".join(vector_ctx_parts)

    # ── 收集图片占位符 ──────────────────────────────────────────────────────
    for chunk in unique_vector_chunks:
        phs = _collect_image_placeholders([chunk])
        for ph in phs:
            if ph not in image_map:
                image_map[ph] = ""

    if is_image_mode:
        try:
            from app.db import get_chunk_image_repository
            image_chunk_ids = []
            for chunk in unique_vector_chunks:
                if isinstance(chunk, dict):
                    cid = chunk.get("chunk_id") or chunk.get("id")
                else:
                    cid = getattr(chunk, "chunk_id", None) or getattr(chunk, "id", None)
                if cid:
                    image_chunk_ids.append(cid)
            if image_chunk_ids:
                img_records = get_chunk_image_repository().get_by_chunk_ids(list(dict.fromkeys(image_chunk_ids)))
                for r in img_records:
                    ph = r.get("placeholder", "")
                    ok = r.get("oss_key", "")
                    if ok and ph:
                        try:
                            from app.services.oss_service import get_oss_service
                            image_map[ph] = get_oss_service().get_presigned_url(ok, expires=3600)
                        except Exception:
                            from urllib.parse import quote
                            image_map[ph] = f"/api/v1/documents/image-proxy?oss_key={quote(ok, safe='/')}"
        except Exception:
            pass

    # ── 选择 prompt 模板 ───────────────────────────────────────────────────
    is_greeting = any(
        greeting in query.lower() for greeting in ["你好", "您好", "hello", "hi", "嗨"]
    )

    if is_greeting:
        system_prompt = KNOWLEDGE_GENERATE_SYSTEM_GREETING
    elif is_multimodal_kb:
        system_prompt = KNOWLEDGE_GENERATE_SYSTEM_MULTIMODAL.format(context=vector_context_text)
    elif is_image_mode:
        system_prompt = KNOWLEDGE_GENERATE_SYSTEM_IMAGE.format(context=vector_context_text)
    else:
        system_prompt = KNOWLEDGE_GENERATE_SYSTEM.format(context=vector_context_text)

    messages = [{"role": "system", "content": system_prompt}]

    memory_turns = rag_config.memory_turns
    history_dicts = _convert_messages_to_dicts(conversation_messages[-(2 * memory_turns + 1):-1])
    messages.extend(history_dicts)

    if is_multimodal_kb and query_image_url:
        user_content = [
            {"image": query_image_url},
            {"text": f"用户问题：{query}"},
        ]
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": f"用户问题：{query}"})

    # 全部上下文切片供 sources / confidence 计算
    all_ctx_chunks = unique_vector_chunks

    return {
        "query": query,
        "reranked_chunks": all_ctx_chunks,
        "context_text": vector_context_text,
        "image_map": image_map,
        "messages": messages,
        "model_name": model_name,
        "is_multimodal_kb": is_multimodal_kb,
        "is_image_mode": is_image_mode,
        "rag_config": rag_config,
    }


def _finalize_generate_outputs(
    state: KnowledgeAgentState,
    answer: str,
    ctx: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    """组装最终答案，并用本地规则确认答案、证据、拒答与来源状态。"""
    chunks = ctx["reranked_chunks"]
    image_map = ctx["image_map"]
    sources = build_sources_from_reranked(chunks)
    answer = (answer or "").strip()
    has_evidence = any(
        str(chunk.get("content", "") if isinstance(chunk, dict) else getattr(chunk, "content", "") or "").strip()
        for chunk in chunks
    )
    refusal_markers = ("无法回答", "不能回答", "无法找到", "未找到相关", "没有足够", "证据不足", "抱歉")
    is_refusal = any(marker in answer for marker in refusal_markers)

    if not answer:
        answer = state["config"].fallback_message
        is_refusal = True
    if not has_evidence or not sources:
        is_refusal = True

    # confidence 仅代表检索门控产生的可选证据相关度，不评估答案本身。
    confidence = None if is_refusal else state.get("retrieval_quality_score")
    metrics = replace(state["metrics"], llm_calls=state["metrics"].llm_calls + 1)

    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)],
        "confidence": confidence,
        "sources": sources,
        "metrics": metrics,
        "image_map": image_map,
    }


def generate_answer(state: KnowledgeAgentState, config=None) -> Dict[str, Any]:
    """Generate answer based on retrieved context using DashScope compatible-mode chat API."""
    ctx = prepare_generation_context(state, config)
    reranked_chunks = ctx["reranked_chunks"]
    rag_config = ctx["rag_config"]
    image_map = ctx["image_map"]
    model_name = ctx["model_name"]
    messages = ctx["messages"]
    is_multimodal_kb = ctx["is_multimodal_kb"]
    is_image_mode = ctx["is_image_mode"]

    api_key = settings.dashscope_api_key

    logger.info(
        "[Generate] model=%s, chunks=%d, multimodal=%s, has_image=%s",
        model_name, len(reranked_chunks), is_multimodal_kb, bool(getattr(rag_config, 'query_image_url', None)),
    )

    try:
        if is_multimodal_kb:
            from dashscope import MultiModalConversation
            response = MultiModalConversation.call(
                api_key=api_key,
                model=model_name,
                messages=messages,
            )
            if response.status_code != 200:
                raise RuntimeError(f"DashScope multimodal error {response.status_code}: {response.message}")
            content = response.output.choices[0].message.content
            if isinstance(content, list):
                answer = next((c.get("text", "") for c in content if "text" in c), "") or ""
            else:
                answer = str(content) if content else ""
        else:
            response = get_chat_model(model_name).invoke(messages)
            answer = response.content if isinstance(response.content, str) else str(response.content or "")

        if is_image_mode or is_multimodal_kb:
            answer = _sanitize_image_placeholders(answer, image_map)

        return _finalize_generate_outputs(state, answer, ctx, model_name)

    except Exception as e:
        logger.error("[Generate] 生成失败: %s", e, exc_info=True)
        message = state["config"].fallback_message
        return {
            "answer": message,
            "messages": [AIMessage(content=message)],
            "confidence": None,
            "sources": [],
            "image_map": None,
            "all_errors": [f"Generation failed: {e}"],
        }
