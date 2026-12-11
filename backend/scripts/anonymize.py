"""Anonymise un fichier audio en ligne de commande (étape 1, sans interface).

Exemples :
    python scripts/anonymize.py entree.wav sortie.wav --alpha 0.8
    python scripts/anonymize.py entree.wav sortie.wav --random --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxveil.dsp import AudioError, anonymize_mcadams, energy_zcr_vad, load_audio, save_audio  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Anonymisation vocale par coefficient de McAdams.")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--alpha", type=float, default=0.8, help="coefficient de McAdams (défaut 0,8)")
    p.add_argument("--random", action="store_true", help="tirer α au hasard dans [0,5 ; 0,9]")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--order", type=int, default=20, help="ordre LPC (défaut 20)")
    args = p.parse_args()

    try:
        x, sr = load_audio(args.input)
    except AudioError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    vad = energy_zcr_vad(x, sr)
    if not vad.segments:
        print("Attention : aucune parole détectée (signal trop faible ou bruit seul).", file=sys.stderr)

    result = anonymize_mcadams(x, sr, alpha=None if args.random else args.alpha,
                               order=args.order, seed=args.seed)
    save_audio(args.output, result.signal, sr)

    print(f"Durée            : {len(x) / sr:.2f} s à {sr} Hz")
    print(f"Parole détectée  : {vad.speech_ratio * 100:.0f} % ({len(vad.segments)} segment(s))")
    print(f"Alpha            : {result.alpha:.3f}  (ordre LPC {result.order}, {result.n_frames} trames)")
    print(f"Temps de calcul  : {result.processing_s * 1000:.0f} ms (facteur temps réel {result.real_time_factor:.3f})")
    print(f"Fichier écrit    : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
