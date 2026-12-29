"""Localhost FastAPI application for the vendor-neutral FedLoRA Music web studio."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fedlora_music_web.service import LocalStudioService
from fedlora_music_web.sharing import BudgetRefusedError, StyleLeakageError

STATIC_DIR = Path(__file__).resolve().parent / "static"
_LOCAL_ORIGINS = ("http://127.0.0.1", "http://localhost", "http://[::1]")
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


class WorkspaceUpdate(BaseModel):
    client_dir: str | None = None
    server_output_dir: str | None = None
    model_backend: str | None = None
    model_root: str | None = None
    model_variant: str | None = None


class PolicyUpdate(BaseModel):
    epsilon_budget: float = Field(..., gt=0)
    min_noise_multiplier: float = Field(..., gt=0)
    max_dp_delta: float = Field(..., gt=0, lt=1)
    allowed_backends: list[str]
    clip_norm: float | None = Field(default=None, gt=0)


class JoinRequest(BaseModel):
    superlink: str
    ca_cert: str = ""
    insecure: bool = False
    runtime_port: int = Field(default=9094, ge=1, le=65535)


class SharePreviewRequest(BaseModel):
    source: str = "client_dp"
    sigma: float | None = None
    clip_norm: float | None = None
    delta: float | None = None


class ShareExportRequest(BaseModel):
    source: str = "client_dp"
    adapter_kind: str = "global"
    sigma: float | None = None
    clip_norm: float | None = None
    delta: float | None = None


class GenerateRequest(BaseModel):
    caption: str
    lyrics: str = "[Instrumental]"
    duration: float = Field(default=2.0, ge=0.2, le=600.0)
    seed: int = 42
    variants: list[str] = Field(default_factory=lambda: ["base", "global", "personal", "fused"])
    adapter_scale: float = Field(default=1.0, ge=0.0, le=2.0)


def _is_local_origin(origin: str) -> bool:
    return any(origin == prefix or origin.startswith(f"{prefix}:") for prefix in _LOCAL_ORIGINS)


def create_app(service: LocalStudioService | None = None) -> FastAPI:
    svc = service or LocalStudioService(
        client_dir=Path("./clients/client-0"),
        server_output_dir=Path("./server_out"),
        app_dir=Path.cwd(),
        model_backend="toy",
    )
    app = FastAPI(title="FedLoRA Music Local Studio", version="0.1.0")
    app.state.service = svc

    @app.middleware("http")
    async def local_origin_guard(request: Request, call_next: Any) -> Any:
        if request.method in _MUTATING_METHODS:
            origin = request.headers.get("origin")
            if origin and not _is_local_origin(origin):
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"cross-origin write blocked from {origin}"},
                )
        return await call_next(request)

    def _run_or_http(fn: Any) -> Any:
        try:
            return fn()
        except (StyleLeakageError, BudgetRefusedError, PermissionError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/overview")
    def get_overview() -> dict[str, Any]:
        return _run_or_http(svc.overview)

    @app.put("/api/workspace")
    def put_workspace(req: WorkspaceUpdate) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.update_workspace(
                client_dir=req.client_dir,
                server_output_dir=req.server_output_dir,
                model_backend=req.model_backend,
                model_root=req.model_root,
                model_variant=req.model_variant,
            )
        )

    @app.put("/api/policy")
    def put_policy(req: PolicyUpdate) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.update_policy(
                epsilon_budget=req.epsilon_budget,
                min_noise_multiplier=req.min_noise_multiplier,
                max_dp_delta=req.max_dp_delta,
                allowed_backends=req.allowed_backends,
                clip_norm=req.clip_norm,
            )
        )

    @app.post("/api/federation/identity")
    def post_identity() -> dict[str, Any]:
        return _run_or_http(svc.ensure_identity)

    @app.post("/api/federation/join")
    def post_join(req: JoinRequest) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.join_federation(
                superlink=req.superlink,
                ca_cert=req.ca_cert,
                insecure=req.insecure,
                runtime_port=req.runtime_port,
            )
        )

    @app.post("/api/federation/leave")
    def post_leave() -> dict[str, Any]:
        return _run_or_http(svc.leave_federation)

    @app.get("/api/federation/logs")
    def get_logs() -> dict[str, Any]:
        return {"lines": svc.get_logs()}

    @app.post("/api/demo/round")
    def post_demo_round() -> dict[str, Any]:
        return _run_or_http(svc.run_demo_round)

    @app.post("/api/share/preview")
    def post_share_preview(req: SharePreviewRequest) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.share_preview(
                source=req.source,
                sigma=req.sigma,
                clip_norm=req.clip_norm,
                delta=req.delta,
            )
        )

    @app.post("/api/share/export")
    def post_share_export(req: ShareExportRequest) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.share_export(
                source=req.source,
                adapter_kind=req.adapter_kind,
                sigma=req.sigma,
                clip_norm=req.clip_norm,
                delta=req.delta,
            )
        )

    @app.get("/api/share/download/{filename}")
    def get_share_download(filename: str) -> FileResponse:
        path = _run_or_http(lambda: svc.resolve_export_path(filename))
        return FileResponse(path, media_type="application/gzip", filename=path.name)

    @app.post("/api/share/verify")
    async def post_share_verify(bundle: Annotated[UploadFile, File()]) -> dict[str, Any]:
        data = await bundle.read()
        fname = bundle.filename or "bundle.tar.gz"
        return _run_or_http(lambda: svc.verify_uploaded_bundle(data, fname))

    @app.post("/api/share/merge")
    async def post_share_merge(
        bundles: Annotated[list[UploadFile], File()],
        install_to_client: Annotated[bool, Form()] = True,
        allow_mismatch: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        loaded = [(f.filename or f"peer-{i}.tar.gz", await f.read()) for i, f in enumerate(bundles)]
        return _run_or_http(
            lambda: svc.merge_uploaded_bundles(
                loaded,
                install_to_client=install_to_client,
                allow_mismatch=allow_mismatch,
            )
        )

    @app.post("/api/studio/generate")
    def post_studio_generate(req: GenerateRequest) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.generate_ab_clips(
                caption=req.caption,
                lyrics=req.lyrics,
                duration=req.duration,
                seed=req.seed,
                variants=req.variants,
                adapter_scale=req.adapter_scale,
            )
        )

    @app.get("/api/studio/runs")
    def get_studio_runs() -> dict[str, Any]:
        return {"runs": svc.list_studio_runs()}

    @app.get("/api/studio/audio/{run_id}/{variant}/{filename}")
    def get_studio_audio(run_id: str, variant: str, filename: str) -> FileResponse:
        path = _run_or_http(lambda: svc.resolve_audio_path(run_id, variant, filename))
        media = "audio/flac" if path.suffix.lower() == ".flac" else "audio/wav"
        return FileResponse(path, media_type=media, filename=path.name)

    return app
