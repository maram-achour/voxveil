"""API HTTP locale de VoxVeil (FastAPI).

Toutes les routes sont préfixées par /api. Les erreurs ont toujours la forme
{"error": {"code": "...", "message": "..."}} avec un code HTTP adapté.
Les routes qui utilisent les modèles sont synchrones : FastAPI les exécute dans
un pool de threads, ce qui ne bloque pas le serveur pendant un calcul.
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..config import Settings, settings as default_settings
from ..dsp import AudioError
from ..services.core import VoxVeilService
from ..services.errors import ServiceError


class AnonymizeRequest(BaseModel):
    method: str = "mcadams"
    alpha: float | None = Field(0.8, gt=0, le=1.5, description="None = tirage aléatoire dans [0,5 ; 0,9]")
    seed: int | None = None
    order: int = Field(20, ge=8, le=40)


class TranscribeRequest(BaseModel):
    language: str | None = None
    reference: str | None = None


class SpeakerCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    consent: bool = Field(..., description="La personne a donné son accord pour l'enregistrement de sa voix.")


class EnrollRequest(BaseModel):
    audio_id: str


class CompareRequest(BaseModel):
    original_id: str
    transformed_id: str
    reference: str | None = None
    language: str | None = None
    with_transcription: bool = True


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(service: VoxVeilService | None = None, cfg: Settings | None = None,
               warm_up: bool | None = None) -> FastAPI:
    cfg = cfg or default_settings
    svc = service or VoxVeilService(cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        svc.audio.purge()
        do_warm = warm_up if warm_up is not None else os.environ.get("VOXVEIL_WARMUP", "1") == "1"
        if do_warm:  # chargement des modèles en arrière-plan : le serveur répond immédiatement
            threading.Thread(target=lambda: _safe(svc.warm_up), daemon=True).start()
        yield

    app = FastAPI(title="VoxVeil API", version=__version__, lifespan=lifespan)
    app.state.service = svc
    app.add_middleware(CORSMiddleware, allow_origins=list(cfg.cors_origins),
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError):
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(AudioError)
    async def _audio_error(_: Request, exc: AudioError):
        return _error(422, "audio_invalid", str(exc))

    # ------------------------------------------------------------- état
    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, **svc.status()}

    # ------------------------------------------------------------- audio
    @app.post("/api/audio", status_code=201)
    async def upload(file: UploadFile = File(...), source: str = Form("upload")):
        data = await file.read()
        svc.audio.purge()
        return svc.ingest(data, file.filename or "audio.wav", source)

    @app.get("/api/samples")
    def list_samples():
        return svc.list_samples()

    @app.post("/api/samples/{sample_id}", status_code=201)
    def load_sample(sample_id: str):
        return svc.load_sample(sample_id)

    @app.get("/api/audio/{audio_id}")
    def audio_meta(audio_id: str):
        return svc.audio.meta(audio_id)

    @app.get("/api/audio/{audio_id}/file")
    def audio_file(audio_id: str):
        return FileResponse(svc.audio.path(audio_id), media_type="audio/wav", filename=f"voxveil-{audio_id[:8]}.wav")

    @app.get("/api/audio/{audio_id}/analysis")
    def audio_analysis(audio_id: str):
        return svc.analysis(audio_id)

    @app.get("/api/audio/{audio_id}/lpc")
    def audio_lpc(audio_id: str, t: float = Query(..., ge=0), alpha: float = Query(0.8, gt=0, le=1.5),
                  order: int = Query(20, ge=8, le=40)):
        return svc.lpc_view(audio_id, t, alpha, order)

    @app.post("/api/audio/{audio_id}/anonymize", status_code=201)
    def anonymize(audio_id: str, req: AnonymizeRequest):
        return svc.anonymize(audio_id, req.method, req.alpha, req.seed, req.order)

    @app.post("/api/audio/{audio_id}/transcribe")
    def transcribe(audio_id: str, req: TranscribeRequest):
        return svc.transcribe(audio_id, req.language, req.reference)

    @app.post("/api/audio/{audio_id}/identify")
    def identify(audio_id: str):
        return svc.identify(audio_id)

    @app.post("/api/compare")
    def compare(req: CompareRequest):
        return svc.compare(req.original_id, req.transformed_id, req.reference, req.language,
                           req.with_transcription)

    # ------------------------------------------------------ locuteurs
    @app.get("/api/speakers")
    def list_speakers():
        return svc.speakers.list()

    @app.post("/api/speakers", status_code=201)
    def create_speaker(req: SpeakerCreate):
        if not req.consent:
            raise ServiceError("Le consentement de la personne est obligatoire pour enregistrer sa voix.")
        return svc.speakers.create(req.name.strip())

    @app.post("/api/speakers/{speaker_id}/samples", status_code=201)
    def enroll(speaker_id: str, req: EnrollRequest):
        return svc.enroll(speaker_id, req.audio_id)

    @app.delete("/api/speakers/{speaker_id}", status_code=204)
    def delete_speaker(speaker_id: str):
        svc.speakers.delete(speaker_id)

    return app


def _safe(fn):
    try:
        fn()
    except ServiceError:
        pass  # l'erreur est mémorisée et visible dans /api/health
