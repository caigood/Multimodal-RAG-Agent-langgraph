# -*- coding: utf-8 -*-
"""
Retrieval Service - Milvus 混合检索
"""
from typing import List, Optional
import logging
from app.services.milvus_service import get_milvus_service

logger = logging.getLogger(__name__)


class RetrievalService:

    def keyword_search(
        self,
        query: str,
        top_k: int = 10,
        filter_expr: Optional[str] = None,
        collection: Optional[str] = None,
        rrf_k: int = 60,
        query_dimension: Optional[int] = None,
    ) -> List[dict]:
        """TEXT_MATCH 倒排索引预过滤 + Dense + BM25 双路混合检索。"""
        if not collection:
            logger.warning("[Retrieval] collection 未指定，跳过检索")
            return []
        return get_milvus_service().hybrid_search(
            collection_name=collection,
            query=query,
            top_k=top_k,
            filter_expr=filter_expr,
            keyword_filter=query,
            rrf_k=rrf_k,
            query_dimension=query_dimension,
        )

    def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        filter_expr: Optional[str] = None,
        collection: Optional[str] = None,
        group_by_field: Optional[str] = None,
        group_size: int = 1,
        strict_group_size: bool = False,
        rrf_k: int = 60,
        query_dimension: Optional[int] = None,
    ) -> List[dict]:
        """纯双路混合检索，支持分组搜索"""
        if not collection:
            logger.warning("[Retrieval] collection 未指定，跳过检索")
            return []
        return get_milvus_service().hybrid_search(
            collection_name=collection,
            query=query,
            top_k=top_k,
            filter_expr=filter_expr,
            group_by_field=group_by_field,
            group_size=group_size,
            strict_group_size=strict_group_size,
            rrf_k=rrf_k,
            query_dimension=query_dimension,
        )


_retrieval_service = None


def get_retrieval_service() -> RetrievalService:
    global _retrieval_service
    if _retrieval_service is None:
        _retrieval_service = RetrievalService()
    return _retrieval_service
