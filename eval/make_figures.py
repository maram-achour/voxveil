"""Figures et rapport à partir d'un dossier de résultats du banc (par défaut, le plus récent).

    python eval/make_figures.py [eval/results/AAAAMMJJ-HHMMSS]

Produit dans ce dossier : tradeoff.png, eer_alpha.png, wer_alpha.png et RESULTS.md.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, GRID, MUTED = "#1c1e21", "#ddd8cb", "#6f747c"
IGNORANT, INFORMED, WER_C = "#0f6b66", "#a94e25", "#2b2f35"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(folder: Path) -> tuple[list[dict], dict]:
    with open(folder / "results.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "condition" and v not in ("", "random"):
                r[k] = float(v)
    return rows, json.loads((folder / "config.json").read_text(encoding="utf-8"))


def label(r: dict) -> str:
    if r["condition"] == "original":
        return "original"
    if r["condition"] == "alpha_random":
        return "α aléatoire"
    return f"α = {r['alpha']:.1f}".replace(".", ",")


def pct(x: float) -> str:
    return f"{x * 100:.1f} %".replace(".", ",")


def tradeoff(rows, out: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for key, color, name in (("ignorant", IGNORANT, "attaquant ignorant"), ("informed", INFORMED, "attaquant informé")):
        xs = [r["wer"] * 100 for r in rows]
        ys = [r[f"eer_{key}"] * 100 for r in rows]
        yerr = [[(r[f"eer_{key}"] - r[f"eer_{key}_lo"]) * 100 for r in rows],
                [(r[f"eer_{key}_hi"] - r[f"eer_{key}"]) * 100 for r in rows]]
        xerr = [[(r["wer"] - r["wer_lo"]) * 100 for r in rows], [(r["wer_hi"] - r["wer"]) * 100 for r in rows]]
        ax.errorbar(xs, ys, yerr=yerr, xerr=xerr, fmt="o", color=color, ecolor=color, elinewidth=0.8,
                    capsize=2, markersize=5, label=name, alpha=0.95)
        if key == "ignorant":
            for r, x, y in zip(rows, xs, ys):
                ax.annotate(label(r), (x, y), textcoords="offset points", xytext=(7, -3), fontsize=8.5, color=INK)
    ax.axhline(50, color=MUTED, lw=0.8, ls="--")
    ax.text(ax.get_xlim()[1], 50.8, "hasard (50 %)", ha="right", fontsize=8.5, color=MUTED)
    ax.set_xlabel("WER (%) — plus bas = plus intelligible")
    ax.set_ylabel("EER (%) — plus haut = mieux protégé")
    ax.set_title("Compromis protection / intelligibilité (LibriSpeech test-clean)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "tradeoff.png")
    plt.close(fig)


def by_alpha(rows, out: Path):
    fixed = sorted([r for r in rows if r["condition"].startswith("alpha_") and r["condition"] != "alpha_random"],
                   key=lambda r: -r["alpha"])
    orig = next(r for r in rows if r["condition"] == "original")
    xs = [1.0] + [r["alpha"] for r in fixed]
    series = [orig] + fixed

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for key, color, name in (("ignorant", IGNORANT, "EER, attaquant ignorant"), ("informed", INFORMED, "EER, attaquant informé")):
        ax.plot(xs, [r[f"eer_{key}"] * 100 for r in series], "o-", color=color, label=name, lw=1.6, ms=4)
        ax.fill_between(xs, [r[f"eer_{key}_lo"] * 100 for r in series], [r[f"eer_{key}_hi"] * 100 for r in series],
                        color=color, alpha=0.12, lw=0)
    ax.plot(xs, [r["id_acc_ignorant"] * 100 for r in series], "s--", color=MUTED, ms=3.5, lw=1,
            label="identification rang 1 (ignorant)")
    ax.axhline(50, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("α  (1,0 = voix originale)")
    ax.set_ylabel("%")
    ax.invert_xaxis()
    ax.set_title("Protection selon α (IC 95 % par bootstrap)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    fig.savefig(out / "eer_alpha.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(xs, [r["wer"] * 100 for r in series], "o-", color=WER_C, lw=1.6, ms=4)
    ax.fill_between(xs, [r["wer_lo"] * 100 for r in series], [r["wer_hi"] * 100 for r in series], color=WER_C, alpha=0.1, lw=0)
    ax.set_xlabel("α  (1,0 = voix originale)")
    ax.set_ylabel("WER (%)")
    ax.invert_xaxis()
    ax.set_title("Intelligibilité selon α (Whisper)", fontsize=11, color=INK, loc="left")
    fig.savefig(out / "wer_alpha.png")
    plt.close(fig)


def report(rows, cfg, out: Path):
    lines = [
        "# Résultats du banc d'évaluation VoxVeil", "",
        f"Mesuré le {cfg['date'][:10]} sur LibriSpeech test-clean : {cfg['speakers']} locuteurs, "
        f"{cfg['enroll_per_speaker']} énoncés d'enrôlement et {cfg['trials_per_speaker']} énoncés de test par locuteur "
        f"(durée {cfg['duration_range_s'][0]:.0f}–{cfg['duration_range_s'][1]:.0f} s), "
        f"{cfg['speakers'] * cfg['trials_per_speaker']} essais cibles et "
        f"{cfg['speakers'] * cfg['trials_per_speaker'] * (cfg['speakers'] - 1)} non-cibles par condition. "
        f"WER sur {cfg['wer_trials_per_speaker']} énoncés par locuteur, Whisper {cfg['whisper']} (int8, CPU). "
        f"Intervalles de confiance à 95 % par bootstrap ({cfg['bootstrap']} tirages). Durée totale : {cfg['elapsed_s'] // 60} min.", "",
        "| Condition | EER ignorant | EER informé | Identification rang 1 | Acceptation au seuil 0,25 | WER |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {label(r)} | {pct(r['eer_ignorant'])} [{pct(r['eer_ignorant_lo'])} ; {pct(r['eer_ignorant_hi'])}] "
            f"| {pct(r['eer_informed'])} [{pct(r['eer_informed_lo'])} ; {pct(r['eer_informed_hi'])}] "
            f"| {pct(r['id_acc_ignorant'])} | {pct(1 - r['frr_app_ignorant'])} "
            f"| {pct(r['wer'])} [{pct(r['wer_lo'])} ; {pct(r['wer_hi'])}] |")
    lines += [
        "", "- **EER** : 0 % = l'attaquant distingue parfaitement les voix ; 50 % = hasard (protection maximale).",
        "- **Ignorant** : l'attaquant compare la voix anonymisée à la voix originale enrôlée.",
        "- **Informé** : il connaît la méthode et anonymise aussi l'enrôlement (même α si α est fixe).",
        "- **Identification rang 1** : proportion d'essais où la vraie personne obtient le meilleur score parmi "
        f"les {cfg['speakers']} (hasard : {pct(1 / cfg['speakers'])}).",
        "- **Acceptation au seuil 0,25** : proportion d'essais cibles que l'application déclare « reconnu ».",
        "- Le WER de la voix originale inclut des écarts de normalisation (nombres, abréviations) entre Whisper "
        "et les transcriptions LibriSpeech : c'est l'écart par rapport à cette ligne qui mesure l'effet du masque.",
        "", "![Compromis](tradeoff.png)", "", "![EER selon α](eer_alpha.png)", "", "![WER selon α](wer_alpha.png)", "",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
    else:
        runs = sorted((ROOT / "eval" / "results").glob("*/results.csv"))
        if not runs:
            raise SystemExit("Aucun résultat : lancez d'abord eval/run_benchmark.py")
        folder = runs[-1].parent
    rows, cfg = load(folder)
    tradeoff(rows, folder)
    by_alpha(rows, folder)
    report(rows, cfg, folder)
    print(f"Figures et RESULTS.md écrits dans {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
