"""Banc d'évaluation VoxVeil sur LibriSpeech test-clean.

Protocole (simplifié d'après le VoicePrivacy Challenge) :
  - 40 locuteurs ; pour chacun, N_ENROLL énoncés d'enrôlement et N_TRIAL énoncés de test, disjoints ;
  - chaque énoncé de test est comparé au modèle (empreinte moyenne) de chacun des 40 locuteurs :
    40 x N_TRIAL essais cibles, 40 x 39 x N_TRIAL essais non-cibles ;
  - conditions : original, McAdams α fixe (0,9 ... 0,5), McAdams α aléatoire dans [0,5 ; 0,9] ;
  - deux attaquants :
      * ignorant : enrôlement sur la voix originale, test sur la voix anonymisée ;
      * informé (« lazy-informed ») : il connaît la méthode et anonymise aussi l'enrôlement
        (même α si α est fixe, un autre tirage si α est aléatoire) ;
  - métriques : EER (protection), identification au rang 1 (parmi 40), WER Whisper (intelligibilité),
    intervalles de confiance à 95 % par rééchantillonnage (bootstrap) des énoncés de test.

Les calculs sont mis en cache : une interruption ne fait pas perdre le travail déjà fait.

    python eval/run_benchmark.py --librispeech data/librispeech/LibriSpeech/test-clean
    python eval/run_benchmark.py --librispeech ... --speakers 6 --trials 2 --wer-trials 1   # essai rapide
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from voxveil import __version__  # noqa: E402
from voxveil.config import settings  # noqa: E402
from voxveil.dsp import anonymize_mcadams, energy_zcr_vad, load_audio  # noqa: E402
from voxveil.dsp.mcadams import ALPHA_RANGE  # noqa: E402
from voxveil.evaluation import compute_eer, far_frr_at, identification_accuracy  # noqa: E402
from voxveil.textmetrics import word_error_rate  # noqa: E402

APP_THRESHOLD = settings.speaker_threshold
N_BOOT = 500


# ------------------------------------------------------------------ données
def index_corpus(root: Path, min_s: float, max_s: float) -> dict[str, list[dict]]:
    """{locuteur: [{id, path, text, duration}]}, énoncés filtrés par durée."""
    if not root.is_dir():
        raise SystemExit(f"Dossier LibriSpeech introuvable : {root}")
    by_spk: dict[str, list[dict]] = {}
    for trans in sorted(root.glob("*/*/*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt, text = line.split(" ", 1)
            path = trans.parent / f"{utt}.flac"
            dur = sf.info(str(path)).duration
            if min_s <= dur <= max_s:
                by_spk.setdefault(utt.split("-")[0], []).append(
                    {"id": utt, "path": str(path), "text": text, "duration": round(dur, 2)})
    return by_spk


def select(by_spk: dict, n_enroll: int, n_trial: int, n_wer: int, n_speakers: int | None, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    speakers = sorted(s for s, u in by_spk.items() if len(u) >= n_enroll + n_trial)
    if n_speakers:
        speakers = speakers[:n_speakers]
    sel = {}
    for spk in speakers:
        utts = by_spk[spk]
        order = rng.permutation(len(utts))
        enroll = [utts[i] for i in order[:n_enroll]]
        trial = [utts[i] for i in order[n_enroll:n_enroll + n_trial]]
        sel[spk] = {"enroll": enroll, "trial": trial, "wer": [u["id"] for u in trial[:n_wer]]}
    return sel


# ------------------------------------------------------------------ transformations
def utt_alpha(cond: dict, utt_id: str, role: str, seed: int) -> float | None:
    if cond["alpha"] is None:
        return None
    if cond["alpha"] == "random":
        h = int(hashlib.sha256(f"{seed}:{role}:{utt_id}".encode()).hexdigest()[:8], 16)
        return float(np.random.default_rng(h).uniform(*ALPHA_RANGE))
    return float(cond["alpha"])


def transformed(x: np.ndarray, alpha: float | None) -> tuple[np.ndarray, float]:
    if alpha is None:
        return x, 0.0
    r = anonymize_mcadams(x, 16000, alpha=alpha)
    return r.signal, r.processing_s


def speech_only(x: np.ndarray) -> np.ndarray:
    segs = energy_zcr_vad(x, 16000).segments
    parts = [x[int(s * 16000):int(e * 16000)] for s, e in segs]
    return np.concatenate(parts) if parts and sum(map(len, parts)) > 8000 else x


# ------------------------------------------------------------------ cache
class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        self._dirty = 0

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value
        self._dirty += 1
        if self._dirty >= 20:
            self.flush()

    def flush(self):
        if self._dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            tmp.replace(self.path)
            self._dirty = 0


# ------------------------------------------------------------------ statistiques
def bootstrap_eer(scores: np.ndarray, true_idx: np.ndarray, rng) -> tuple[float, float]:
    vals = []
    n = len(true_idx)
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, n)
        s, t = scores[pick], true_idx[pick]
        mask = np.zeros_like(s, dtype=bool)
        mask[np.arange(len(t)), t] = True
        vals.append(compute_eer(s[mask], s[~mask])[0])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_wer(errors: np.ndarray, words: np.ndarray, rng) -> tuple[float, float]:
    vals = []
    n = len(errors)
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, n)
        vals.append(errors[pick].sum() / words[pick].sum())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(scores: np.ndarray, true_idx: np.ndarray) -> dict:
    mask = np.zeros_like(scores, dtype=bool)
    mask[np.arange(len(true_idx)), true_idx] = True
    eer, thr = compute_eer(scores[mask], scores[~mask])
    far, frr = far_frr_at(scores[mask], scores[~mask], APP_THRESHOLD)
    return {"eer": eer, "eer_threshold": thr, "id_acc": identification_accuracy(scores, true_idx),
            "far_app": far, "frr_app": frr,
            "target_mean": float(scores[mask].mean()), "nontarget_mean": float(scores[~mask].mean())}


def norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) or 1.0)


# ------------------------------------------------------------------ programme
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--librispeech", type=Path, required=True, help="dossier LibriSpeech/test-clean")
    p.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    p.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    p.add_argument("--enroll", type=int, default=3, help="énoncés d'enrôlement par locuteur")
    p.add_argument("--trials", type=int, default=4, help="énoncés de test par locuteur")
    p.add_argument("--wer-trials", type=int, default=2, help="énoncés transcrits par locuteur (parmi les tests)")
    p.add_argument("--speakers", type=int, default=None, help="limiter le nombre de locuteurs (essai rapide)")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.9, 0.8, 0.7, 0.6, 0.5])
    p.add_argument("--no-random", action="store_true", help="ne pas évaluer α aléatoire")
    p.add_argument("--whisper", default=settings.whisper_model)
    p.add_argument("--min-dur", type=float, default=3.0)
    p.add_argument("--max-dur", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    t_start = time.perf_counter()
    print("Indexation du corpus…", flush=True)
    sel = select(index_corpus(args.librispeech, args.min_dur, args.max_dur),
                 args.enroll, args.trials, args.wer_trials, args.speakers, args.seed)
    speakers = sorted(sel)
    if len(speakers) < 2:
        raise SystemExit("Il faut au moins 2 locuteurs.")
    trials = [(spk, u) for spk in speakers for u in sel[spk]["trial"]]
    true_idx = np.array([speakers.index(spk) for spk, _ in trials])
    print(f"{len(speakers)} locuteurs, {len(trials)} énoncés de test, "
          f"{len(trials)} essais cibles, {len(trials) * (len(speakers) - 1)} non-cibles", flush=True)

    conditions = [{"name": "original", "alpha": None}]
    conditions += [{"name": f"alpha_{a:.2f}", "alpha": a} for a in args.alphas]
    if not args.no_random:
        conditions.append({"name": "alpha_random", "alpha": "random"})

    from voxveil.models.asr import WhisperTranscriber
    from voxveil.models.speaker import EcapaSpeakerEncoder
    print("Chargement des modèles…", flush=True)
    encoder = EcapaSpeakerEncoder(settings.model_cache)
    asr = WhisperTranscriber(args.whisper, settings.model_cache, default_language="en")

    emb_cache = Cache(args.cache / "embeddings.json")
    asr_cache = Cache(args.cache / f"transcripts_{args.whisper}.json")
    audio_cache: dict[str, np.ndarray] = {}

    def audio(u: dict) -> np.ndarray:
        if u["id"] not in audio_cache:
            audio_cache[u["id"]] = load_audio(u["path"])[0]
        return audio_cache[u["id"]]

    def embedding(u: dict, cond: dict, role: str) -> np.ndarray:
        alpha = utt_alpha(cond, u["id"], role, args.seed)
        key = f"{u['id']}|{'orig' if alpha is None else f'{alpha:.6f}'}"
        if (v := emb_cache.get(key)) is None:
            y, _ = transformed(audio(u), alpha)
            v = encoder.embed(speech_only(y)).tolist()
            emb_cache.put(key, v)
        return np.asarray(v)

    def template(spk: str, cond: dict, role: str) -> np.ndarray:
        return norm(np.mean([embedding(u, cond, role) for u in sel[spk]["enroll"]], axis=0))

    rows, per_utt = [], []
    rng = np.random.default_rng(args.seed)
    enroll_orig = np.stack([template(s, conditions[0], "enroll") for s in speakers])
    for cond in conditions:
        t0 = time.perf_counter()
        print(f"\n[{cond['name']}] empreintes…", flush=True)
        trial_emb = np.stack([embedding(u, cond, "trial") for _, u in trials])
        enroll_anon = np.stack([template(s, cond, "enroll") for s in speakers])
        ign = trial_emb @ enroll_orig.T
        inf = trial_emb @ enroll_anon.T
        r_ign, r_inf = evaluate(ign, true_idx), evaluate(inf, true_idx)
        ci_ign, ci_inf = bootstrap_eer(ign, true_idx, rng), bootstrap_eer(inf, true_idx, rng)

        print(f"[{cond['name']}] transcriptions…", flush=True)
        errs, words, rtf_dsp = [], [], []
        for spk, u in trials:
            if u["id"] not in sel[spk]["wer"]:
                continue
            alpha = utt_alpha(cond, u["id"], "trial", args.seed)
            key = f"{u['id']}|{'orig' if alpha is None else f'{alpha:.6f}'}"
            if (hyp := asr_cache.get(key)) is None:
                y, proc = transformed(audio(u), alpha)
                hyp = asr.transcribe(y, "en").text
                asr_cache.put(key, hyp)
                if alpha is not None:
                    rtf_dsp.append(proc / u["duration"])
            w = word_error_rate(u["text"], hyp)
            e = w["substitutions"] + w["deletions"] + w["insertions"]
            errs.append(e)
            words.append(w["reference_words"])
            per_utt.append({"condition": cond["name"], "utt": u["id"], "alpha": alpha, "errors": e,
                            "words": w["reference_words"], "reference": u["text"], "hypothesis": hyp})
        errs_a, words_a = np.array(errs), np.array(words)
        wer = float(errs_a.sum() / words_a.sum())
        ci_wer = bootstrap_wer(errs_a, words_a, rng)
        emb_cache.flush()
        asr_cache.flush()

        row = {
            "condition": cond["name"],
            "alpha": "" if cond["alpha"] is None else cond["alpha"],
            "eer_ignorant": r_ign["eer"], "eer_ignorant_lo": ci_ign[0], "eer_ignorant_hi": ci_ign[1],
            "eer_informed": r_inf["eer"], "eer_informed_lo": ci_inf[0], "eer_informed_hi": ci_inf[1],
            "id_acc_ignorant": r_ign["id_acc"], "id_acc_informed": r_inf["id_acc"],
            "far_app_ignorant": r_ign["far_app"], "frr_app_ignorant": r_ign["frr_app"],
            "target_mean_ignorant": r_ign["target_mean"], "nontarget_mean_ignorant": r_ign["nontarget_mean"],
            "wer": wer, "wer_lo": ci_wer[0], "wer_hi": ci_wer[1],
            "wer_utts": len(errs), "wer_words": int(words_a.sum()),
            "dsp_rtf": float(np.mean(rtf_dsp)) if rtf_dsp else "",
        }
        rows.append(row)
        print(f"[{cond['name']}] EER ignorant {row['eer_ignorant']:.1%} | informé {row['eer_informed']:.1%} | "
              f"id rang 1 {row['id_acc_ignorant']:.1%} | WER {wer:.1%} ({time.perf_counter() - t0:.0f} s)", flush=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out / stamp
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "transcripts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_utt[0]))
        w.writeheader()
        w.writerows(per_utt)
    (out / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    import ctranslate2, speechbrain, torch  # noqa: E401 — versions pour la traçabilité
    (out / "config.json").write_text(json.dumps({
        "date": datetime.now().isoformat(timespec="seconds"), "voxveil": __version__,
        "corpus": str(args.librispeech), "speakers": len(speakers), "enroll_per_speaker": args.enroll,
        "trials_per_speaker": args.trials, "wer_trials_per_speaker": args.wer_trials,
        "duration_range_s": [args.min_dur, args.max_dur], "seed": args.seed, "alphas": args.alphas,
        "random_alpha_range": list(ALPHA_RANGE), "whisper": args.whisper, "app_threshold": APP_THRESHOLD,
        "bootstrap": N_BOOT, "lpc_order": 20, "frame_ms": 20, "hop_ms": 10,
        "python": platform.python_version(), "machine": platform.processor(),
        "torch": torch.__version__, "speechbrain": speechbrain.__version__, "ctranslate2": ctranslate2.__version__,
        "elapsed_s": round(time.perf_counter() - t_start),
    }, indent=1), encoding="utf-8")
    print(f"\nRésultats : {out}  ({time.perf_counter() - t_start:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
