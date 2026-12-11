"""Scénario complet contre un serveur lancé (python run.py) : import, enrôlement, anonymisation, comparaison.

    python scripts/smoke_test.py [--url http://127.0.0.1:8000] [--alpha 0.8]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples" / "synthetic"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--alpha", type=float, default=0.8)
    args = p.parse_args()
    meta = {m["id"]: m for m in json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))}
    c = httpx.Client(base_url=args.url, timeout=300)

    def up(sample_id):
        with open(SAMPLES / meta[sample_id]["file"], "rb") as f:
            r = c.post("/api/audio", files={"file": (meta[sample_id]["file"], f, "audio/wav")})
        r.raise_for_status()
        return r.json()

    print("Santé :", c.get("/api/health").json())
    t0 = time.perf_counter()
    hortense = c.post("/api/speakers", json={"name": "Hortense (synthèse)", "consent": True}).json()
    zira = c.post("/api/speakers", json={"name": "Zira (synthèse)", "consent": True}).json()
    c.post(f"/api/speakers/{hortense['id']}/samples", json={"audio_id": up("hortense_1")["id"]}).raise_for_status()
    c.post(f"/api/speakers/{zira['id']}/samples", json={"audio_id": up("zira_1")["id"]}).raise_for_status()

    src = up("hortense_2")
    anon = c.post(f"/api/audio/{src['id']}/anonymize", json={"alpha": args.alpha}).json()
    r = c.post("/api/compare", json={"original_id": src["id"], "transformed_id": anon["id"],
                                     "reference": meta["hortense_2"]["text"], "language": "fr"}).json()
    b, a = r["identity_before"], r["identity_after"]
    print(f"\nAvant : {b['best']['name']} score {b['best']['score']:.3f} -> {'reconnu' if b['accepted'] else 'non reconnu'}")
    print(f"Après : {a['best']['name']} score {a['best']['score']:.3f} -> {'reconnu' if a['accepted'] else 'non reconnu'}"
          f"  (seuil {r['threshold']})")
    print(f"WER avant : {r['transcript_before']['wer']['wer']:.3f} | après : {r['transcript_after']['wer']['wer']:.3f}")
    print(f"Texte après : {r['transcript_after']['text']}")
    print(f"Anonymisation : {anon['processing_ms']} ms | scénario complet : {time.perf_counter() - t0:.1f} s")
    for s in (hortense, zira):
        c.delete(f"/api/speakers/{s['id']}")
    return 0 if b["accepted"] and not a["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
