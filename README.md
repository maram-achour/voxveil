# VoxVeil — anonymisation vocale mesurée

Mini-projet *Traitement et codage audio*. Thématiques : 4 (transformation de la voix), 14 (identification du
locuteur), 2 (transcription), 12 (VAD).

VoxVeil transforme une voix pour qu'un système de reconnaissance du locuteur ne l'identifie plus, tout en
gardant la parole compréhensible. La transformation (analyse-synthèse LPC + coefficient de McAdams) est
implémentée par nous ; les modèles préentraînés (ECAPA, Whisper) servent uniquement à mesurer le résultat.
Nous n'avons entraîné aucun modèle.

## État d'avancement

| Étape | Contenu | État |
|---|---|---|
| 1 | Module `dsp/` : E/S audio, trames, LPC, McAdams, VAD, mesures + tests | fait |
| 2 | Modèles de mesure (ECAPA, faster-whisper), services, API FastAPI + tests | fait |
| 3 | Interface web (React + Vite) : Studio, Anatomie, Voix enrôlées, Méthode | fait |
| 4 | Banc d'évaluation LibriSpeech (EER, WER) | à faire |
| 5 | Options : temps réel, codec LPC ; démonstration | à faire |

## Installation (Windows, Python 3.12, sans carte graphique)

```bash
cd voxveil/backend
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.14.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\download_models.py
powershell -ExecutionPolicy Bypass -File scripts\make_tts_samples.ps1
```

- `download_models.py` télécharge ECAPA (~80 Mo) et Whisper small (~480 Mo) dans `backend/model_cache/`, une
  seule fois. Ensuite, tout fonctionne hors ligne.
- `make_tts_samples.ps1` génère 5 phrases avec les voix de synthèse de Windows (Hortense en français, Zira en
  anglais) dans `data/samples/synthetic/`, avec leur texte exact. Ce sont des voix **synthétiques**, utilisées
  pour les tests ; elles ne remplacent pas l'évaluation sur de vraies voix (étape 4).
- Python 3.12 est choisi plutôt que 3.13 / 3.14 pour la compatibilité de torch et SpeechBrain.

## Lancer le serveur

```bash
cd voxveil/backend
.venv\Scripts\python.exe run.py
```

- API : http://127.0.0.1:8000 — documentation interactive : http://127.0.0.1:8000/docs
- Les modèles se chargent en arrière-plan au démarrage (quelques secondes) ; `GET /api/health` indique leur état.
- Scénario complet automatique, serveur lancé : `.venv\Scripts\python.exe scripts\smoke_test.py`

## Lancer l'interface

Dans un second terminal (Node.js 20.19 ou plus) :

```bash
cd voxveil/frontend
npm install
npm run dev
```

Ouvrir http://localhost:5173. Vite relaie `/api` vers le backend (port 8000), qui doit être lancé.
Version optimisée : `npm run build` puis `npm run preview` (http://localhost:4173).

| Page | Rôle |
|---|---|
| **Studio** | source (exemple, micro, fichier) → masque (α, aléatoire, ordre LPC) → mesure avant/après. Écoute A/B au même instant (touche `X`), lecture (`Espace`), spectrogrammes avec tête de lecture, export WAV |
| **Anatomie** | clic dans le spectrogramme → spectre de la trame, enveloppes LPC avant/après, plan z avec le déplacement des pôles en direct quand α change, tableau des formants |
| **Voix enrôlées** | ajout d'une personne (consentement obligatoire), échantillons ≥ 3 s, suppression, test d'identification |
| **Méthode** | chaîne de traitement, paramètres, limites, confidentialité (pour le jury) |

Choix de l'interface : React 18.3, Vite 6.3, TypeScript 5.8, icônes Lucide, polices IBM Plex installées
localement (aucune requête externe : la démonstration fonctionne sans internet). Le micro est capté en PCM
brut par AudioWorklet et encodé en WAV dans le navigateur, sans compression avec pertes ; l'annulation d'écho,
la réduction de bruit et le gain automatique du navigateur sont désactivés.

### Scénario de démonstration (≈ 5 min)

1. **Voix enrôlées** : l'enseignant crée sa fiche (consentement), lit 8 à 10 s de texte au micro. Enrôler aussi
   1 ou 2 membres du groupe pour que l'identification ait des concurrents.
2. **Studio → Micro** : il lit une autre phrase (saisir le texte dans « Texte prononcé »).
3. **Appliquer le masque** (α = 0,8), écouter en A/B avec `X`.
4. **Mesurer** : « reconnu » avant, score après transformation sous le seuil, transcription conservée.
   Si l'avertissement « reste en tête » s'affiche, refaire avec α = 0,7 : c'est la courbe de compromis.
5. **Anatomie** : cliquer sur une voyelle, bouger α, montrer les pôles qui tournent autour de 1 rad (≈ 2,5 kHz).

Plan B sans micro : exemples synthétiques (Hortense 1 à enrôler, Hortense 2 à masquer).

### Routes

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | état du serveur et des modèles |
| GET / POST | `/api/samples`, `/api/samples/{id}` | exemples synthétiques (avec texte de référence) |
| POST | `/api/audio` | import d'un fichier (WAV, FLAC, OGG, MP3 ; WebM/M4A via FFmpeg) → mono 16 kHz + VAD |
| GET | `/api/audio/{id}` · `/file` | métadonnées · fichier WAV |
| GET | `/api/audio/{id}/analysis` | forme d'onde + spectrogramme (8 bits, base64) |
| GET | `/api/audio/{id}/lpc?t=&alpha=&order=` | trame à l'instant t : spectre, enveloppes LPC avant/après, pôles, formants |
| POST | `/api/audio/{id}/anonymize` | McAdams (`alpha`, ou `null` = aléatoire dans [0,5 ; 0,9], `seed`, `order`) |
| POST | `/api/audio/{id}/transcribe` | Whisper ; WER si `reference` est fourni |
| POST | `/api/audio/{id}/identify` | scores ECAPA contre les locuteurs enrôlés |
| POST | `/api/compare` | mesures avant / après sur une paire (identité, transcription, WER) |
| GET / POST / DELETE | `/api/speakers`, `/api/speakers/{id}/samples` | locuteurs enrôlés (consentement obligatoire) |

Erreurs : toujours `{"error": {"code", "message"}}` — `audio_invalid` (422), `not_enough_speech` (422),
`not_found` (404), `model_unavailable` (503), `bad_request` (400).

## Tests

```bash
cd voxveil/backend
.venv\Scripts\python.exe -m pytest -q             # 60 tests rapides (modèles factices), ~3 s
.venv\Scripts\python.exe -m pytest -m models -v   # 3 tests avec les vrais ECAPA et Whisper, ~15 s
```

| Fichier | Ce qui est vérifié |
|---|---|
| `test_io.py` | rééchantillonnage (fréquence conservée, anti-repliement > 35 dB), mono, lecture/écriture, erreurs |
| `test_lpc.py` | Levinson-Durbin = Yule-Walker direct, stabilité, formants retrouvés à 8 % près, OLA parfait |
| `test_mcadams.py` | α = 1 : reconstruction > 40 dB ; pôles stables ; formants déplacés comme prévu par θ^α ; niveau conservé |
| `test_vad.py` | segment localisé à 50 ms près, bruit seul rejeté, pauses courtes comblées, fricatives conservées |
| `test_textmetrics.py` | normalisation du texte, comptage substitutions / suppressions / insertions |
| `test_api.py` | toutes les routes, erreurs (fichier corrompu, vide, silencieux, trop long, parole insuffisante, consentement absent), modèle en panne → 503 |
| `test_models_integration.py` | ECAPA sépare deux voix ; McAdams fait passer la similarité sous le seuil ; Whisper transcrit avant et après |

## Premières mesures (voix synthétiques Windows, 2026-10-19)

Mesurées sur 5 phrases générées par synthèse vocale, avec Whisper small (int8) et ECAPA, sur un
Intel Core i5-11320H. Ce sont des **indications**, pas l'évaluation finale.

| Condition | Similarité ECAPA avec la voix enrôlée | WER |
|---|---|---|
| Même voix, autre phrase (original) | 0,91 – 0,93 | 0 % |
| Autre voix | 0,27 | — |
| McAdams α = 0,9 | 0,57 | 0 % |
| McAdams α = 0,8 | 0,19 – 0,23 | 0 % |
| McAdams α = 0,7 | 0,08 | 0 % |
| McAdams α = 0,6 | ≈ 0 | 0 % |
| McAdams α = 0,5 | ≈ 0 | 50 % |

Temps de calcul : anonymisation ≈ 0,04 × la durée du signal ; transcription Whisper small ≈ 0,35 × la durée.

Limite déjà visible : avec α = 0,8, le score passe sous le seuil (0,25), mais la voix d'origine reste la plus
proche parmi les locuteurs enrôlés. Un attaquant qui choisit simplement le meilleur score l'identifierait
encore. L'étape 4 le mesure (EER, attaquant informé) sur LibriSpeech.

## Choix de traitement du signal

| Paramètre | Valeur | Raison |
|---|---|---|
| Fréquence d'échantillonnage | 16 kHz | bande de la parole (0–8 kHz), format attendu par ECAPA et Whisper |
| Trame / pas (McAdams) | 20 ms / 10 ms | parole quasi stationnaire sur 20 ms ; valeurs de Patino et al. |
| Fenêtre | racine de Hann en analyse et en synthèse | le produit est une Hann, dont la somme à 50 % vaut 1 : reconstruction parfaite |
| Ordre LPC | 20 | règle usuelle ≈ sr/1000 + 4 ; mêmes valeurs que la référence du VoicePrivacy Challenge |
| α | 0,8 par défaut, ou aléatoire dans [0,5 ; 0,9] | un α fixe est réversible par un attaquant qui connaît la méthode |
| VAD | énergie + ZCR, seuil = plancher de bruit + 12 dB | adaptatif ; le ZCR garde les fricatives ; évite que Whisper « invente » du texte sur du silence |
| Empreinte vocale | calculée sur la parole seule (segments du VAD) | les silences ne portent pas d'information sur le locuteur |

## Confidentialité

- Tout est local : aucun audio n'est envoyé à un service externe après le téléchargement initial des modèles.
- Les fichiers audio de travail sont supprimés après 60 minutes (`VOXVEIL_RETENTION_MINUTES`).
- Pour les locuteurs enrôlés, seules les empreintes (192 nombres) et la date de consentement sont conservées,
  jamais l'audio. L'enrôlement est refusé sans consentement.

## Configuration (variables d'environnement)

| Variable | Défaut | Rôle |
|---|---|---|
| `VOXVEIL_WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium` |
| `VOXVEIL_WHISPER_LANGUAGE` | (auto) | forcer une langue, ex. `fr` |
| `VOXVEIL_SPEAKER_THRESHOLD` | `0.25` | seuil de décision ECAPA (à recalibrer à l'étape 4) |
| `VOXVEIL_RETENTION_MINUTES` | `60` | durée de conservation des fichiers audio |
| `VOXVEIL_DATA_DIR`, `VOXVEIL_MODEL_CACHE` | `backend/runtime`, `backend/model_cache` | dossiers de travail |
| `VOXVEIL_WARMUP` | `1` | charger les modèles au démarrage |

## Erreurs fréquentes

| Symptôme | Cause / solution |
|---|---|
| `OSError: [WinError 1314]` lors du chargement d'ECAPA | liens symboliques interdits sans droits admin ; déjà contourné (`LocalStrategy.COPY`). Supprimer `model_cache/spkrec-ecapa-voxceleb` et relancer `download_models.py` |
| `/api/health` indique `"state": "error"` | le message d'erreur est dans le champ `error` ; souvent : modèles non téléchargés ou pas de réseau au premier lancement |
| Accents cassés dans les échantillons (« prononcÃ©es ») | PowerShell 5.1 lit les scripts sans BOM en ANSI ; `make_tts_samples.ps1` est enregistré en UTF-8 avec BOM, ne pas le réenregistrer sans BOM |
| `not_enough_speech` | moins de 3 s de parole pour l'enrôlement (1 s pour l'identification) : parler plus longtemps, plus près du micro |
| Whisper lent | utiliser `VOXVEIL_WHISPER_MODEL=base` (environ 2× plus rapide, un peu moins précis) |
| « Serveur injoignable » dans l'interface | le backend n'est pas lancé (`python run.py` dans `backend/`) |
| « Accès au micro refusé » | autoriser le micro dans la barre d'adresse ; il faut ouvrir l'interface en `localhost` (contexte sécurisé) |
| `npm error Cannot read properties of null (reading 'edgesOut')` | bug de npm 10.8 sur les dépendances « peer » des dernières versions ; les versions de `package.json` sont figées pour l'éviter : supprimer `node_modules` et relancer `npm install` |

## Structure

```
voxveil/
├── backend/
│   ├── voxveil/
│   │   ├── dsp/          io, framing, lpc, mcadams, vad, metrics, analysis (numpy/scipy uniquement)
│   │   ├── models/       adaptateurs ECAPA (speaker.py) et Whisper (asr.py)
│   │   ├── services/     core.py (orchestration), storage.py (audio + SQLite), errors.py
│   │   ├── api/app.py    routes FastAPI
│   │   ├── config.py     paramètres
│   │   └── textmetrics.py  WER
│   ├── tests/            pytest (+ signaux synthétiques, modèles factices)
│   ├── scripts/          anonymize.py, download_models.py, make_tts_samples.ps1, smoke_test.py
│   ├── run.py            serveur
│   └── requirements.txt  versions figées
├── frontend/
│   ├── src/api.ts        client typé de l'API
│   ├── src/audio/        enregistreur micro (AudioWorklet → WAV 16 bits)
│   ├── src/components/   SignalView (spectrogramme canvas), Gauge, Recorder, FileDrop, Note
│   ├── src/pages/        Studio, Anatomy, Speakers, Method
│   └── src/styles.css    thème clair / sombre
├── eval/                 (étape 4)
└── data/samples/synthetic/  phrases de synthèse Windows + samples.json (textes de référence)
```

## Références

- M. Patino et al., *Speaker anonymisation using the McAdams coefficient*, Interspeech 2021. [arXiv:2011.01130](https://arxiv.org/abs/2011.01130)
- N. Tomashenko et al., *The VoicePrivacy 2024 Challenge Evaluation Plan*. [arXiv:2404.02677](https://arxiv.org/abs/2404.02677)
- B. Desplanques et al., *ECAPA-TDNN*, Interspeech 2020 — modèle [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (Apache 2.0)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT), modèles Whisper d'OpenAI (MIT)
