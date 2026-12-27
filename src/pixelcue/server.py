from __future__ import annotations

import argparse
import asyncio
import os
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Sequence

import socketio
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from . import __version__
from .model import DEFAULT_TAGGER_PROFILE, TAGGER_PROFILES
from .service import KeywordExtractionService, UnsupportedMediaError
from .visual_service import VisualAnalysisService
from .media_analysis import analyse_media
from .visual_models import PROFILES
from .color_tools import convert_color, sample_colors
from .footprints import analyse_foot_placements


class KeywordRequest(BaseModel):
    path: str = Field(min_length=1, description="Path to one file on the PixelCue server.")
    model: str = Field(default=DEFAULT_TAGGER_PROFILE)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)


class AnalysisRequest(BaseModel):
    path: str = Field(min_length=1)
    models: list[str] = Field(default_factory=list, max_length=len(PROFILES))
    model_paths: dict[str, str] = Field(default_factory=dict)
    models_dir: str | None = None
    keyword_models: list[str] = Field(default_factory=list, max_length=5)
    allow_download: bool = False
    max_edge: int = Field(default=768, ge=32, le=2048)
    background: str = Field(default="#ffffff", pattern="^#[0-9a-fA-F]{6}$")
    device: str = Field(default="cpu", pattern="^(cpu|cuda|mps)$")


class MediaAnalysisRequest(AnalysisRequest):
    max_frames: int = Field(default=5, ge=1, le=5)


class FootPlacementRequest(BaseModel):
    """Explicit, bounded sequential analysis; inference never downloads weights."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    path: str = Field(min_length=1)
    pose_backend: Literal["auto", "human", "animal", "observations"] = "auto"
    models_dir: str | None = None
    model_paths: dict[str, str] = Field(default_factory=dict)
    device: Literal["cpu", "cuda"] = "cpu"
    max_frames: StrictInt = Field(default=18000, ge=1, le=180000)
    start_frame: StrictInt = Field(default=0, ge=0, le=1800000)
    end_frame: StrictInt | None = Field(default=None, ge=1, le=1800001)
    min_contact_frames: StrictInt = Field(default=3, ge=2, le=120)
    min_swing_frames: StrictInt = Field(default=2, ge=1, le=120)
    max_gap_frames: StrictInt = Field(default=2, ge=0, le=120)
    confidence_threshold: float = Field(default=0.35, ge=0, le=1)
    contact_speed_threshold: float = Field(default=0.025, ge=0.00001, le=1)
    release_speed_threshold: float = Field(default=0.06, ge=0.00001, le=1)
    max_events: StrictInt = Field(default=10000, ge=1, le=10000)
    camera_motion: StrictBool = True
    ground_roi: list[tuple[Annotated[float, Field(ge=0)], Annotated[float, Field(ge=0)]]] | None = Field(
        default=None, min_length=3, max_length=64
    )
    observations_path: str | None = None


class ColorSampleRequest(BaseModel):
    path: str = Field(min_length=1)
    points: list[tuple[StrictInt, StrictInt]] = Field(min_length=1, max_length=1024)
    background: str | None = None


class ColorConvertRequest(BaseModel):
    hex: str | None = None
    rgb: list[StrictInt] | None = Field(default=None, min_length=3, max_length=3)
    alpha: StrictInt | None = None


@dataclass(frozen=True)
class ServerBundle:
    app: Any
    http: FastAPI
    socket: socketio.AsyncServer


def _configured_origins() -> tuple[str, ...]:
    raw = os.environ.get("PIXELCUE_CORS_ORIGINS", "")
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def create_server(
    service: KeywordExtractionService | None = None,
    *,
    cors_origins: Sequence[str] | None = None,
) -> ServerBundle:
    origins = tuple(cors_origins) if cors_origins is not None else _configured_origins()
    sio = socketio.AsyncServer(
        async_mode="asgi",
        cors_allowed_origins=list(origins) if origins else None,
    )
    http = FastAPI(title="PixelCue", version=__version__)
    keyword_service = service or KeywordExtractionService()
    visual_service = VisualAnalysisService(keyword_service)

    if origins:
        http.add_middleware(
            CORSMiddleware,
            allow_origins=list(origins),
            allow_credentials=True,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    @sio.event
    async def connect(sid: str, environ: dict[str, Any], auth: Any = None) -> None:
        del environ, auth
        await sio.emit("connected", {"sid": sid}, to=sid)

    @sio.event
    async def subscribe(sid: str, data: Any) -> dict[str, str]:
        request_id = ""
        if isinstance(data, dict):
            request_id = str(data.get("request_id") or "").strip()
        if not request_id or len(request_id) > 128:
            return {"status": "error", "message": "request_id is required."}
        await sio.enter_room(sid, request_id)
        return {"status": "subscribed", "request_id": request_id}

    @http.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "pixelcue",
            "version": __version__,
            "models": sorted(TAGGER_PROFILES),
            "visual_analysis": {"schema": "pixelcue.visual-analysis/1", "route": "/v1/analysis",
                                "models": sorted(PROFILES)},
            "media_analysis": {"schema": "pixelcue.media-analysis/1", "route": "/v1/media-analysis",
                               "models": sorted(PROFILES), "max_frames": 5, "downloads_default": False},
            "foot_placements": {
                "schema": "pixelcue.foot-placements/1", "route": "/v1/foot-placements",
                "pose_backends": ["auto", "human", "animal", "observations"],
                "downloads_supported": False,
                "frame_index_base": 0,
                "frame_number_base": 1,
                "placement_time": "final_settled_position",
            },
            "color_tools": {"sample_route": "/v1/colors/sample", "convert_route": "/v1/colors/convert",
                            "models_required": False, "max_points": 1024},
        }

    @http.post("/v1/colors/sample")
    async def color_sample(request: ColorSampleRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(sample_colors, request.path, request.points,
                                           background=request.background)
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @http.post("/v1/colors/convert")
    async def color_convert(request: ColorConvertRequest) -> dict[str, Any]:
        try:
            return convert_color(hex=request.hex, rgb=request.rgb, alpha=request.alpha)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @http.post("/v1/media-analysis")
    async def media_analysis(request: MediaAnalysisRequest) -> dict[str, Any]:
        if request.keyword_models:
            raise HTTPException(status_code=422, detail="Use /v1/keywords for existing VLM taggers")
        options = request.model_dump(exclude={"keyword_models"})
        def run():
            with visual_service._lock:
                return analyse_media(**options)
        try:
            return await asyncio.to_thread(run)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @http.post("/v1/foot-placements")
    async def foot_placements(request: FootPlacementRequest) -> dict[str, Any]:
        def run():
            with visual_service._lock:
                return analyse_foot_placements(**request.model_dump())

        try:
            return await asyncio.to_thread(run)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @http.post("/v1/analysis")
    async def analysis(request: AnalysisRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(visual_service.analyse, **request.model_dump())
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @http.post("/v1/keywords", response_model=list[str])
    async def keywords(request: KeywordRequest) -> list[str]:
        request_id = request.request_id or str(uuid.uuid4())
        loop = asyncio.get_running_loop()

        def progress(payload: dict[str, Any]) -> None:
            event = {"request_id": request_id, **payload}
            asyncio.run_coroutine_threadsafe(
                sio.emit("keyword_progress", event, room=request_id),
                loop,
            )

        await sio.emit(
            "keyword_progress",
            {"request_id": request_id, "stage": "started", "message": "Request accepted."},
            room=request_id,
        )
        try:
            result = await asyncio.to_thread(
                keyword_service.extract_keywords,
                request.path,
                model=request.model,
                progress=progress,
            )
        except FileNotFoundError as exc:
            status = 404
            detail = str(exc)
        except IsADirectoryError as exc:
            status = 400
            detail = str(exc)
        except UnsupportedMediaError as exc:
            status = 415
            detail = str(exc)
        except ValueError as exc:
            status = 422
            detail = str(exc)
        except Exception as exc:
            status = 500
            detail = f"PixelCue extraction failed: {type(exc).__name__}: {exc}"
        else:
            await sio.emit(
                "keyword_progress",
                {
                    "request_id": request_id,
                    "stage": "complete",
                    "message": "Keyword extraction complete.",
                    "completed": len(result),
                    "total": len(result),
                },
                room=request_id,
            )
            return result

        await sio.emit(
            "keyword_progress",
            {"request_id": request_id, "stage": "failed", "message": detail},
            room=request_id,
        )
        raise HTTPException(status_code=status, detail=detail)

    return ServerBundle(app=socketio.ASGIApp(sio, http), http=http, socket=sio)


bundle = create_server()
app = bundle.app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the PixelCue REST and Socket.IO server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .cues import start_producer
    start_producer()
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
