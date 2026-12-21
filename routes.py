from functools import partial

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from fuckclassroom.plugins.processing.desktop import PipelineRoute, register_pipeline_rpc
from .errors import OcrError


class _StatusParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _status(context):
    return context.services.get("ocr_service").status()


def build_router(context):
    router = APIRouter(prefix="/api/v1/plugins/ocr", route_class=PipelineRoute)

    @router.get("/status")
    def status():
        return _status(context)

    @router.post("/cache/clear")
    def clear():
        try:
            return {"ok": True, **context.services.get("ocr_service").clear_cache()}
        except (OcrError, OSError) as exc:
            raise HTTPException(409, "无法清理 OCR 缓存") from exc

    return router


def register_rpc(context):
    register_pipeline_rpc(context, "ocr.status", _StatusParams, partial(_status, context))
