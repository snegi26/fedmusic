"""Localhost FastAPI application for the vendor-neutral FedLoRA Music web studio."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fedlora_music_web.service import LocalStudioService
from fedlora_music_web.sharing import (
    BudgetRefusedError,
    SignatureTrustError,
    StyleLeakageError,
)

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
    max_copy_similarity: float | None = Field(default=None, gt=0.0, le=1.0)


class ShareExportRequest(BaseModel):
    source: str = "client_dp"
    adapter_kind: str = "global"
    sigma: float | None = None
    clip_norm: float | None = None
    delta: float | None = None
    sign: bool = True
    max_copy_similarity: float | None = Field(default=None, gt=0.0, le=1.0)


class TrustedPeerRequest(BaseModel):
    name: str
    public_key: str


class ProfileRequest(BaseModel):
    name: str


class GenerateRequest(BaseModel):
    caption: str
    lyrics: str = "[Instrumental]"
    duration: float = Field(default=2.0, ge=0.2, le=600.0)
    seed: int = 42
    variants: list[str] = Field(default_factory=lambda: ["base", "global", "personal", "fused"])
    adapter_scale: float = Field(default=1.0, ge=0.0, le=2.0)
    global_scale: float = Field(default=1.0, ge=0.0, le=2.0)
    personal_scale: float = Field(default=1.0, ge=0.0, le=2.0)


class TrackMetaUpdate(BaseModel):
    split: str = "train"
    filename: str
    caption: str = ""
    lyrics: str = "[Instrumental]"


class PrepareRequest(BaseModel):
    split: str = "train"
    audio_dir: str | None = None
    max_duration: float = Field(default=240.0, ge=1.0, le=1800.0)


def _is_local_origin(origin: str) -> bool:
    return any(origin == prefix or origin.startswith(f"{prefix}:") for prefix in _LOCAL_ORIGINS)


def create_app(service: LocalStudioService | None = None) -> FastAPI:
    svc = service or LocalStudioService(
        client_dir=Path("./clients/client-0"),
        server_output_dir=Path("./server_out"),
        app_dir=Path.cwd(),
        model_backend="toy",
    )
    app = FastAPI(title="FedLoRA Music Local Studio", version="0.2.0")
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
        except (
            StyleLeakageError,
            BudgetRefusedError,
            SignatureTrustError,
            PermissionError,
        ) as exc:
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

    # -- trusted peers -------------------------------------------------------

    @app.get("/api/peers")
    def get_peers() -> dict[str, Any]:
        return {"peers": svc.list_trusted_peers()}

    @app.post("/api/peers")
    def post_peer(req: TrustedPeerRequest) -> dict[str, Any]:
        return _run_or_http(lambda: svc.add_trusted_peer(name=req.name, public_key=req.public_key))

    @app.delete("/api/peers/{fingerprint:path}")
    def delete_peer(fingerprint: str) -> dict[str, Any]:
        return _run_or_http(lambda: svc.remove_trusted_peer(fingerprint))

    # -- style-safe sharing --------------------------------------------------

    @app.post("/api/share/preview")
    def post_share_preview(req: SharePreviewRequest) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.share_preview(
                source=req.source,
                sigma=req.sigma,
                clip_norm=req.clip_norm,
                delta=req.delta,
                max_copy_similarity=req.max_copy_similarity,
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
                sign=req.sign,
                max_copy_similarity=req.max_copy_similarity,
            )
        )

    @app.get("/api/share/download/{filename}")
    def get_share_download(filename: str) -> FileResponse:
        path = _run_or_http(lambda: svc.resolve_export_path(filename))
        return FileResponse(path, media_type="application/gzip", filename=path.name)

    @app.post("/api/share/verify")
    async def post_share_verify(
        bundle: Annotated[UploadFile, File()],
        require_signed: Annotated[bool, Form()] = False,
        require_trusted: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        data = await bundle.read()
        fname = bundle.filename or "bundle.tar.gz"
        return _run_or_http(
            lambda: svc.verify_uploaded_bundle(
                data,
                fname,
                require_signed=require_signed,
                require_trusted=require_trusted,
            )
        )

    @app.post("/api/share/merge")
    async def post_share_merge(
        bundles: Annotated[list[UploadFile], File()],
        install_to_client: Annotated[bool, Form()] = True,
        allow_mismatch: Annotated[bool, Form()] = False,
        method: Annotated[str, Form()] = "mean",
        trim_ratio: Annotated[float, Form()] = 0.2,
        require_signed: Annotated[bool, Form()] = False,
        require_trusted: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        loaded = [(f.filename or f"peer-{i}.tar.gz", await f.read()) for i, f in enumerate(bundles)]
        return _run_or_http(
            lambda: svc.merge_uploaded_bundles(
                loaded,
                install_to_client=install_to_client,
                allow_mismatch=allow_mismatch,
                method=method,
                trim_ratio=trim_ratio,
                require_signed=require_signed,
                require_trusted=require_trusted,
            )
        )

    # -- personal style profiles ---------------------------------------------

    @app.get("/api/profiles")
    def get_profiles() -> dict[str, Any]:
        return _run_or_http(svc.list_profiles)

    @app.post("/api/profiles")
    def post_profile(req: ProfileRequest) -> dict[str, Any]:
        return _run_or_http(lambda: svc.save_profile(req.name))

    @app.post("/api/profiles/activate")
    def post_activate_profile(req: ProfileRequest) -> dict[str, Any]:
        return _run_or_http(lambda: svc.activate_profile(req.name))

    @app.delete("/api/profiles/{name}")
    def delete_profile(name: str) -> dict[str, Any]:
        return _run_or_http(lambda: svc.delete_profile(name))

    # -- A/B listening studio ------------------------------------------------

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
                global_scale=req.global_scale,
                personal_scale=req.personal_scale,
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

    # -- zero-CLI library & prep ---------------------------------------------

    @app.get("/api/library")
    def get_library() -> dict[str, Any]:
        return _run_or_http(svc.list_library)

    @app.post("/api/library/upload")
    async def post_library_upload(
        tracks: Annotated[list[UploadFile], File()],
        split: Annotated[str, Form()] = "train",
        caption: Annotated[str, Form()] = "",
        lyrics: Annotated[str, Form()] = "[Instrumental]",
    ) -> dict[str, Any]:
        loaded = [(f.filename or f"track-{i}.wav", await f.read()) for i, f in enumerate(tracks)]
        return _run_or_http(
            lambda: svc.upload_library_tracks(
                loaded,
                split=split,
                caption=caption,
                lyrics=lyrics,
            )
        )

    @app.put("/api/library/track")
    def put_library_track(req: TrackMetaUpdate) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.update_library_track(
                split=req.split,
                filename=req.filename,
                caption=req.caption,
                lyrics=req.lyrics,
            )
        )

    @app.delete("/api/library/track/{split}/{filename}")
    def delete_library_track(split: str, filename: str) -> dict[str, Any]:
        return _run_or_http(lambda: svc.delete_library_track(split=split, filename=filename))

    @app.post("/api/library/prepare")
    def post_library_prepare(req: PrepareRequest) -> dict[str, Any]:
        return _run_or_http(
            lambda: svc.prepare_library(
                split=req.split,
                audio_dir=req.audio_dir,
                max_duration=req.max_duration,
            )
        )

    return app
