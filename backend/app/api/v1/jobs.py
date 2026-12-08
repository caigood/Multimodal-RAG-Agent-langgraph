# -*- coding: utf-8 -*-
"""任务状态 API"""
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from app.services import job_service

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("")
async def list_jobs(
    kb_name: str = Query(..., description="知识库名称"),
    limit: int = Query(200, ge=1, le=1000),
):
    return JSONResponse(content={"success": True, "data": job_service.list_jobs(kb_name, limit=limit)})
