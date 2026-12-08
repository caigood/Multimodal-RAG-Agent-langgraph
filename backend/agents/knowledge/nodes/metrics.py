# -*- coding: utf-8 -*-
"""Metrics Finalization：汇总耗时指标。"""

import logging
from dataclasses import replace
from datetime import datetime

from ..state import KnowledgeAgentState

logger = logging.getLogger(__name__)


def finalize_metrics(state: KnowledgeAgentState) -> dict:
    metrics = state["metrics"]

    try:
        end_time = datetime.now() if metrics.start_time else metrics.end_time
        total_duration = (
            (end_time - metrics.start_time).total_seconds() * 1000
            if metrics.start_time else metrics.total_duration_ms
        )
        updated_metrics = replace(
            metrics,
            end_time=end_time,
            total_duration_ms=total_duration,
        )
        logger.info(
            "[Metrics] 总耗时 %.0fms（检索 %.0fms）",
            updated_metrics.total_duration_ms, updated_metrics.retrieval_duration_ms,
        )
        return {"metrics": updated_metrics}

    except Exception as e:
        logger.error("[Metrics] 汇总失败: %s", e, exc_info=True)
        return {"all_errors": [f"Metrics finalization failed: {e}"]}
