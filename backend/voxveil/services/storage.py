"""Stockage local : fichiers audio de travail (temporaires) et locuteurs enrôlés (SQLite).

- Audio : runtime/audio/<id>.wav + <id>.json (métadonnées). Purgés après
  settings.retention_minutes : aucune voix n'est conservée durablement.
- Locuteurs : runtime/voxveil.db. On ne stocke que les empreintes ECAPA
  (vecteurs de 192 nombres), jamais l'audio d'enrôlement, et le consentement.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..dsp import save_audio
from ..dsp.io import load_audio
from .errors import NotFound


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AudioStore:
    def __init__(self, root: Path, retention_minutes: int):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.retention_s = retention_minutes * 60

    def _paths(self, audio_id: str) -> tuple[Path, Path]:
        if not audio_id or not all(c in "0123456789abcdef" for c in audio_id):
            raise NotFound("Identifiant audio invalide.")
        return self.root / f"{audio_id}.wav", self.root / f"{audio_id}.json"

    def put(self, x: np.ndarray, sr: int, meta: dict) -> str:
        audio_id = uuid.uuid4().hex
        wav, js = self._paths(audio_id)
        save_audio(wav, x, sr)
        meta = {**meta, "id": audio_id, "sr": sr, "duration_s": round(len(x) / sr, 3), "created_at": _now()}
        js.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return audio_id

    def meta(self, audio_id: str) -> dict:
        _, js = self._paths(audio_id)
        if not js.is_file():
            raise NotFound("Audio introuvable ou expiré.")
        return json.loads(js.read_text(encoding="utf-8"))

    def update_meta(self, audio_id: str, meta: dict) -> None:
        _, js = self._paths(audio_id)
        self.meta(audio_id)
        js.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def path(self, audio_id: str) -> Path:
        wav, _ = self._paths(audio_id)
        if not wav.is_file():
            raise NotFound("Audio introuvable ou expiré.")
        return wav

    def load(self, audio_id: str) -> tuple[np.ndarray, int]:
        return load_audio(self.path(audio_id))

    def purge(self) -> int:
        limit = time.time() - self.retention_s
        removed = 0
        for f in self.root.glob("*.*"):
            if f.stat().st_mtime < limit:
                f.unlink(missing_ok=True)
                removed += 1
        return removed


class SpeakerStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS speakers (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, consent_at TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    speaker_id TEXT NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                    vector BLOB NOT NULL, speech_s REAL NOT NULL, created_at TEXT NOT NULL);
            """)

    def create(self, name: str) -> dict:
        sid = uuid.uuid4().hex[:12]
        now = _now()
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO speakers VALUES (?, ?, ?, ?)", (sid, name, now, now))
        return self.get(sid)

    def add_embedding(self, speaker_id: str, vector: np.ndarray, speech_s: float) -> dict:
        self.get(speaker_id)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO embeddings (speaker_id, vector, speech_s, created_at) VALUES (?, ?, ?, ?)",
                (speaker_id, np.asarray(vector, dtype=np.float32).tobytes(), speech_s, _now()))
        return self.get(speaker_id)

    def get(self, speaker_id: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT s.*, COUNT(e.id) AS samples, COALESCE(SUM(e.speech_s), 0) AS speech_s "
                "FROM speakers s LEFT JOIN embeddings e ON e.speaker_id = s.id WHERE s.id = ? GROUP BY s.id",
                (speaker_id,)).fetchone()
        if row is None:
            raise NotFound("Locuteur introuvable.")
        return dict(row)

    def list(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, COUNT(e.id) AS samples, COALESCE(SUM(e.speech_s), 0) AS speech_s "
                "FROM speakers s LEFT JOIN embeddings e ON e.speaker_id = s.id GROUP BY s.id "
                "ORDER BY s.created_at").fetchall()
        return [dict(r) for r in rows]

    def delete(self, speaker_id: str) -> None:
        self.get(speaker_id)
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM speakers WHERE id = ?", (speaker_id,))

    def templates(self) -> dict[str, tuple[str, np.ndarray]]:
        """Empreinte moyenne (renormalisée) de chaque locuteur ayant au moins un échantillon."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.id, s.name, e.vector FROM speakers s JOIN embeddings e ON e.speaker_id = s.id").fetchall()
        acc: dict[str, tuple[str, list]] = {}
        for r in rows:
            acc.setdefault(r["id"], (r["name"], []))[1].append(np.frombuffer(r["vector"], dtype=np.float32))
        out = {}
        for sid, (name, vecs) in acc.items():
            m = np.mean(vecs, axis=0).astype(np.float64)
            out[sid] = (name, m / (np.linalg.norm(m) or 1.0))
        return out
