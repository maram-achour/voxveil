"""Erreurs métier, converties en réponses HTTP par l'API."""

from __future__ import annotations


class ServiceError(Exception):
    status = 400
    code = "bad_request"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFound(ServiceError):
    status = 404
    code = "not_found"


class InvalidAudio(ServiceError):
    status = 422
    code = "audio_invalid"


class NotEnoughSpeech(ServiceError):
    status = 422
    code = "not_enough_speech"


class ModelUnavailable(ServiceError):
    status = 503
    code = "model_unavailable"
