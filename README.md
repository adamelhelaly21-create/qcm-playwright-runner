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
- **Fiabilité longue session :**
  - Pacing par profils (`short` : 80–165 s, `long` : 345–525 s) garanti avant soumission et avant passage au suivant, keepalive souris/scroll, `visibilityState = 'visible'`, mise en sourdine `<audio>`.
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
