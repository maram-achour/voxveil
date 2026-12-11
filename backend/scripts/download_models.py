"""Télécharge les modèles de mesure dans backend/model_cache (une seule fois, ~600 Mo).

    python scripts/download_models.py            # ECAPA + Whisper small
    python scripts/download_models.py --whisper base
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from voxveil.config import settings  # noqa: E402
from voxveil.models.asr import WhisperTranscriber  # noqa: E402
from voxveil.models.speaker import EcapaSpeakerEncoder  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--whisper", default=settings.whisper_model, help="tiny, base, small, medium")
    args = p.parse_args()
    silence = np.zeros(16_000)

    t = time.perf_counter()
    enc = EcapaSpeakerEncoder(settings.model_cache)
    print(f"ECAPA prêt ({time.perf_counter() - t:.1f} s), dimension {enc.embed(silence + 1e-3).shape[0]}")

    t = time.perf_counter()
    asr = WhisperTranscriber(args.whisper, settings.model_cache)
    asr.transcribe(silence)
    print(f"Whisper {args.whisper} prêt ({time.perf_counter() - t:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
