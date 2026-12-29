# QCM Playwright Runner (Windows 11 + LM Studio / Orchestrator)

Projet Python d'automatisation et test E2E de formulaires QCM web via **Playwright (CDP)** et un **LLM local** (**LM Studio** ou moteur **`llama-server` MTP d'`orchestrateur-local`**).

## Fonctionnalités couvertes

- **Tous formats d'exercices :**
  - QCM radio (mono-question et multi-questions par page, choix nus `A–C` / `A–D` + modale de transcription `[data-testid='modal-content']` ouverte/lue/fermée automatiquement).
  - Textes à trous en **champ libre** (`<input type='text'>` / `<textarea>`) avec saisie vérifiée en 3 niveaux (Vue/React safe).
  - Textes à trous en **menus déroulants** (`<select>`) vérifiés.
  - Questions **multi-choix** (`<input type='checkbox'>` / `[role='checkbox']`).
  - **Passages de lecture** simples et **multi-onglets** (Document 1 / Document 2), **images / graphiques / SVG** capturés automatiquement en PNG base64 pour la vision.
  - **Écoute audio locale automatique (`audio_transcriber.py`) :** si un exercice contient `<audio>` **sans** bouton de transcription, capture le flux audio et le transcrit localement sur CPU via `ffmpeg` + `whisper-cli.exe` (`ggml-base.bin`, 0 VRAM).
  - **Fiches de vocabulaire / cours :** lecture et mémorisation automatiques avant l'exercice, temps de lecture imparti, puis réinitialisation automatique du contexte après validation.
- **Fiabilité longue session & autonomie universelle :**
  - **Pacing adaptatif au temps imparti :** détecte automatiquement le chrono ou la durée conseillée de l'exercice (`5 min`, `45:00`, `01:15:00`, etc., hors lecteur audio) et le nombre réel de questions (`X / 100`), adapte la durée cible entre `45 %` et `75 %` du temps imparti (jusqu'à 90 min/section avec recalibrage automatique entre sections Listening/Reading et marge de sécurité `20 s`), ou retombe sur le profil configuré (`short` : 80–165 s, `long` : 345–525 s).
  - **Enchaînement autonome quel que soit l'environnement :** suit les modules dans l'ordre strict (`M1` → `M2` → …), gère les catalogues/entraînements/examens et autres plateformes QCM, et retourne automatiquement au hub/liste mémorisé (ou `go_back`) s'il n'y a pas de bouton `Suivant`.
  - Stabilisation DOM entre pages SPA, fermeture automatique des popups/enquêtes parasites, vérification post-clic `:checked` (3 retries) + rattrapage pré-validation, isolation d'erreur LLM par question, persistance `progress.json` + tableau de bord `--stats`.
- **Relié à `orchestrateur-local` (`orchestrator_bridge.py`) :**
  - Réutilise directement le serveur `llama-server` MTP (`127.0.0.1:1235`) s'il est actif, ou le démarre automatiquement (en déchargeant LM Studio avant pour ne jamais charger 2 LLMs simultanément).
  - Installe la fiche compétence `/qcm-runner` dans `orchestrateur-local/competences/`.

## Installation rapide (Windows 11)

Prérequis : **Python 3.11+**, **Google Chrome**, **LM Studio** (avec un modèle local 7B–9B chargé ou disponible, ex. Qwen vision) et optionnellement `ffmpeg` + `whisper.cpp` pour la transcription audio locale sans transcript.

```powershell
git clone https://github.com/adamelhelaly21-create/qcm-playwright-runner.git
cd qcm-playwright-runner

# 1. Lancer Chrome en mode debug CDP (connecte-toi ensuite à ton site dans cette fenêtre)
.\start_chrome.ps1

# 2. Lancer le runner (crée automatiquement le venv et installe les dépendances au 1er lancement)
.\run.ps1 -Profile short -DryRun
.\run.ps1 -Profile short
.\run.ps1 -Profile long

# Définir le temps de travail directement dans la commande
.\run.ps1 -Temps 45m
.\run.ps1 -Temps 1h30
.\run.ps1 -Heures 2
.\run.ps1 -Minutes 90

# Refaire les exercices déjà terminés (via 'Relancer', 1 fois chacun sans boucle)
.\run.ps1 -Relancer -Temps 2h

# Utiliser le moteur llama-server MTP d'Orchestrator (optionnel)
.\run.ps1 -Backend orchestrator -Profile short
.\run.ps1 -Backend orchestrator -Profile long -Vision -StopEngineOnExit

# Fiche de vocabulaire / réinitialisation du contexte
.\run.ps1 -CaptureLesson
.\run.ps1 -Profile short -ResetContext

# Statistiques cumulées et libération mémoire RAM/VRAM
.\run.ps1 -Stats
.\run.ps1 -UnloadLLM
```
