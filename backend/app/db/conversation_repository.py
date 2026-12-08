# -*- coding: utf-8 -*-
"""
对话会话 & 消息仓储
表：conversation_session, conversation_message
"""
import json
import logging
from typing import Any, Dict, List, Optional
from app.db.base_repository import BaseRepository

logger = logging.getLogger(__name__)


class ConversationRepository(BaseRepository):

    # ── Session ───────────────────────────────────────────────────────────────

    def create_session(
        self,
        *,
        kb_name: str,
        user_id: str = "default",
        title: str = "新会话",
    ) -> Dict[str, Any]:
        rows = self._execute_returning(
            """
            INSERT INTO conversation_session(user_id, kb_name, title)
            VALUES (%s, %s, %s) RETURNING *
            """,
            (user_id, kb_name, title),
        )
        return self._norm_session(rows[0]) if rows else {}

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        rows = self._execute_select(
            "SELECT * FROM conversation_session WHERE id = %s LIMIT 1", (session_id,)
        )
        return self._norm_session(rows[0]) if rows else None

    def list_sessions(self, kb_name: str, user_id: str = "default") -> List[Dict[str, Any]]:
        rows = self._execute_select(
            """
            SELECT s.*, COUNT(m.id) AS message_count
            FROM conversation_session s
            LEFT JOIN conversation_message m ON m.session_id = s.id
            WHERE s.user_id = %s AND s.kb_name = %s
            GROUP BY s.id
            ORDER BY s.updated_at DESC
            """,
            (user_id, kb_name),
        )
        return [self._norm_session(r) for r in rows]

    def delete_session(self, session_id: str) -> None:
        self._execute_sql(
            "DELETE FROM conversation_session WHERE id = %s", (session_id,)
        )

    # ── Message ───────────────────────────────────────────────────────────────

    def list_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        rows = self._execute_select(
            """
            SELECT * FROM conversation_message
            WHERE session_id = %s
            ORDER BY created_at ASC
            LIMIT %s
            """,
            (session_id, limit),
        )
        return [self._norm_message(r) for r in rows]

    def add_exchange(
        self, *, session_id: str, query: str, answer: str, sources: list,
        confidence: Optional[float], image_placeholders: List[str],
        query_image_oss_key: Optional[str],
    ) -> bool:
        """以单条 PostgreSQL 语句原子写入一轮问答并更新会话时间。"""
        rows = self._execute_returning(
            """
            WITH inserted_user AS (
                INSERT INTO conversation_message
                    (session_id, role, content, sources, confidence, image_placeholders, query_image_oss_key)
                VALUES (%s, 'user', %s, '[]'::jsonb, NULL, '{}', %s)
                RETURNING session_id
            ), inserted_assistant AS (
                INSERT INTO conversation_message
                    (session_id, role, content, sources, confidence, image_placeholders)
                SELECT session_id, 'assistant', %s, %s::jsonb, %s, %s
                FROM inserted_user
                RETURNING session_id
            )
            UPDATE conversation_session SET updated_at = NOW()
            WHERE id IN (SELECT session_id FROM inserted_assistant)
            RETURNING id
            """,
            (session_id, query, query_image_oss_key, answer, json.dumps(sources or []),
             confidence, image_placeholders or []),
        )
        return bool(rows)

    def is_query_image_referenced(self, oss_key: str) -> bool:
        rows = self._execute_select(
            "SELECT 1 FROM conversation_message WHERE query_image_oss_key = %s LIMIT 1",
            (oss_key,),
        )
        return bool(rows)

    # ── Normalize ─────────────────────────────────────────────────────────────

    @staticmethod
    def _norm_session(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": str(row["id"]),
            "user_id": row.get("user_id", "default"),
            "kb_name": row.get("kb_name", ""),
            "title": row.get("title", "新会话"),
            "message_count": int(row.get("message_count", 0)),
            "created_at": str(row["created_at"]) if row.get("created_at") else None,
            "updated_at": str(row["updated_at"]) if row.get("updated_at") else None,
        }

    @staticmethod
    def _norm_message(row: Dict[str, Any]) -> Dict[str, Any]:
        sources = row.get("sources")
        if isinstance(sources, str):
            try:
                sources = json.loads(sources)
            except Exception:
                sources = []
        phs = row.get("image_placeholders") or []
        return {
            "id": str(row["id"]),
            "session_id": str(row["session_id"]),
            "role": row.get("role", ""),
            "content": row.get("content", ""),
            "sources": sources or [],
            "confidence": row.get("confidence"),
            "image_placeholders": list(phs),
            "query_image_oss_key": row.get("query_image_oss_key"),
            "created_at": str(row["created_at"]) if row.get("created_at") else None,
        }


_instance: Optional[ConversationRepository] = None


def get_conversation_repository() -> ConversationRepository:
    global _instance
    if _instance is None:
        _instance = ConversationRepository()
    return _instance
