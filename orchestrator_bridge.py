"""Pont propre vers orchestrateur-local (moteur llama-server MTP :1235 + fiche compétence).

Respecte la contrainte matérielle d'orchestrateur-local (RTX 5060 8 Go VRAM / 32 Go RAM) :
- Ne démarre jamais deux LLMs en même temps (décharge LM Studio avant de démarrer llama-server).
- Réutilise directement le serveur llama-server :1235 s'il est déjà actif (0 rechargement).
- Ne modifie aucun fichier critique d'orchestrateur-local (lecture seule + fiche compétence optionnelle).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("qcm_runner.orchestrator_bridge")

DEFAULT_ORCHESTRATOR_DIR = Path(
    os.environ.get("ORCHESTRATOR_DIR") or str(Path.home() / "orchestrateur-local")
)
RUNNER_PROJECT_DIR = Path(__file__).resolve().parent


def _lms_exe() -> Path | None:
    cand = Path(os.environ.get("USERPROFILE", "")) / ".lmstudio" / "bin" / "lms.exe"
    return cand if cand.is_file() else None


def unload_lmstudio_models() -> bool:
    """Décharge tout modèle chargé dans LM Studio afin de ne jamais avoir 2 LLMs en mémoire."""
    lms = _lms_exe()
    if lms is None:
        return False
    try:
        res = subprocess.run(
            [str(lms), "unload", "--all"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if res.returncode == 0:
            logger.info("[ORCHESTRATOR] Modèles LM Studio déchargés proprement.")
            return True
    except Exception as exc:
        logger.debug("Déchargement LM Studio ignoré : %s", exc)
    return False


def get_orchestrator_status(
    project_dir: Path | str = DEFAULT_ORCHESTRATOR_DIR,
    api_url: str = "http://127.0.0.1:1235/v1",
) -> dict[str, Any]:
    """Interroge l'état des moteurs locaux (llama-server Orchestrator :1235 et LM Studio :1234)."""
    orch_path = Path(project_dir)
    root_1235 = api_url[:-3] if api_url.endswith("/v1") else api_url.rstrip("/")

    status: dict[str, Any] = {
        "orchestrator_dir": str(orch_path),
        "orchestrator_exists": (orch_path / "orchestrateur_lib" / "llm_client.py").is_file(),
        "llama_server_up": False,
        "llama_model": None,
        "llama_context": None,
        "lmstudio_up": False,
        "lmstudio_loaded_models": [],
        "recommended_backend": None,
        "recommended_url": None,
    }

    with httpx.Client(timeout=httpx.Timeout(2.5, connect=0.5), trust_env=False) as client:
        # 1. Vérifie Orchestrator llama-server (:1235)
        try:
            r = client.get(f"{root_1235}/props")
            if r.status_code == 200:
                props = r.json()
                status["llama_server_up"] = True
                status["llama_model"] = props.get("model_alias") or Path(
                    str(props.get("model_path") or "qwen4-35b-a3b")
                ).name
                gen = props.get("default_generation_settings") or {}
                status["llama_context"] = gen.get("n_ctx")
        except Exception:
            pass

        # 2. Vérifie LM Studio (:1234)
        try:
            r = client.get("http://127.0.0.1:1234/api/v1/models")
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict) and "models" in data:
                    status["lmstudio_up"] = True
                    loaded = []
                    for m in data.get("models", []):
                        if m.get("type") == "embedding":
                            continue
                        if m.get("loaded_instances"):
                            loaded.append(m.get("key") or m["loaded_instances"][0].get("id"))
                    status["lmstudio_loaded_models"] = loaded
        except Exception:
            pass

    if status["llama_server_up"]:
        status["recommended_backend"] = "orchestrator"
        status["recommended_url"] = api_url
    elif status["lmstudio_loaded_models"]:
        status["recommended_backend"] = "lmstudio"
        status["recommended_url"] = "http://127.0.0.1:1234/v1"
    elif status["orchestrator_exists"]:
        status["recommended_backend"] = "orchestrator"
        status["recommended_url"] = api_url

    return status


def _load_orchestrator_manager(
    project_dir: Path,
    api_url: str = "http://127.0.0.1:1235/v1",
    context_length: int = 16384,
    vision: bool = False,
) -> Any:
    """Importe ConfigOrchestrateur et GestionnaireLlamaServer depuis orchestrateur-local."""
    orch_str = str(project_dir.resolve())
    if not (project_dir / "orchestrateur_lib" / "llm_client.py").is_file():
        raise FileNotFoundError(
            f"Projet orchestrateur-local introuvable dans : {project_dir}"
        )

    if orch_str not in sys.path:
        sys.path.insert(0, orch_str)

    from orchestrateur_lib.config import ConfigOrchestrateur
    from orchestrateur_lib.llm_client import GestionnaireLlamaServer

    cfg = ConfigOrchestrateur(
        backend_llm="llama-server",
        url_api_llm=api_url,
        contexte_llm=int(context_length),
        vision_active=bool(vision),
    )
    return GestionnaireLlamaServer(cfg)


def ensure_orchestrator_engine(
    project_dir: Path | str = DEFAULT_ORCHESTRATOR_DIR,
    *,
    api_url: str = "http://127.0.0.1:1235/v1",
    gguf_override: str = "",
    context_length: int = 16384,
    vision: bool = False,
    timeout_s: float = 150.0,
) -> tuple[str, Any | None]:
    """Garantit que le moteur llama-server MTP d'Orchestrator répond sur :1235 (sans 2e LLM en RAM).

    Retourne (api_url, gestionnaire_llama_ou_None_si_deja_actif).
    """
    orch_path = Path(project_dir)
    st = get_orchestrator_status(orch_path, api_url=api_url)

    if st["llama_server_up"] and not gguf_override:
        logger.info(
            "[ORCHESTRATOR] Moteur llama-server déjà actif sur %s (modèle : %s, ctx=%s).",
            api_url,
            st["llama_model"],
            st["llama_context"],
        )
        return api_url, None

    # Règle matérielle : libérer tout modèle LM Studio avant de démarrer llama-server (35B / 9B)
    if st["lmstudio_loaded_models"]:
        logger.info(
            "[ORCHESTRATOR] Libération de LM Studio (%s) avant démarrage de llama-server MTP...",
            ", ".join(st["lmstudio_loaded_models"]),
        )
        unload_lmstudio_models()

    gest = _load_orchestrator_manager(
        orch_path,
        api_url=api_url,
        context_length=context_length,
        vision=vision,
    )
    logger.info(
        "[ORCHESTRATOR] Démarrage de llama-server MTP sur %s (ctx=%d, vision=%s)...",
        api_url,
        context_length,
        vision,
    )
    elapsed = gest.assurer_serveur(
        timeout_s=timeout_s,
        chemin_gguf_override=gguf_override,
        contexte=context_length,
        vision_active=vision,
    )
    logger.info("[ORCHESTRATOR] llama-server prêt sur %s en %.1fs.", api_url, elapsed)
    return api_url, gest


def stop_orchestrator_engine(
    project_dir: Path | str = DEFAULT_ORCHESTRATOR_DIR,
    api_url: str = "http://127.0.0.1:1235/v1",
) -> bool:
    """Arrête proprement le moteur llama-server sur :1235 pour libérer RAM/VRAM."""
    gest = _load_orchestrator_manager(Path(project_dir), api_url=api_url)
    stopped = bool(gest.arreter())
    logger.info("[ORCHESTRATOR] Arrêt llama-server : %s", "effectué" if stopped else "déjà arrêté")
    return stopped


def install_orchestrator_competence(
    project_dir: Path | str = DEFAULT_ORCHESTRATOR_DIR,
) -> Path:
    """Installe la fiche de compétence /qcm-runner dans orchestrateur-local/competences/."""
    orch_path = Path(project_dir)
    if not (orch_path / "orchestrateur_lib" / "competences.py").is_file():
        raise FileNotFoundError(f"orchestrateur-local introuvable dans : {orch_path}")

    comp_dir = orch_path / "competences"
    comp_dir.mkdir(parents=True, exist_ok=True)
    target = comp_dir / "qcm-runner.txt"

    content = (
        "Titre : Runner QCM Playwright + LLM local\n"
        "Quand : Quand Adam demande de lancer, tester ou consulter les statistiques du runner QCM Playwright.\n"
        "Mode : discussion\n"
        "\n"
        f"Le projet QCM Playwright Runner se trouve dans : {RUNNER_PROJECT_DIR}\n"
        "Il se branche directement sur le moteur llama-server MTP d'Orchestrator (http://127.0.0.1:1235/v1) "
        "ou sur LM Studio (http://127.0.0.1:1234/v1) sans jamais charger deux LLMs simultanément.\n"
        "\n"
        "Commandes PowerShell à proposer à Adam :\n"
        f"1. Aller dans le dossier : cd \"{RUNNER_PROJECT_DIR}\"\n"
        "2. Lancer avec le moteur Orchestrator (Qwen4-35B-A3B MTP) :\n"
        "   .\\run.ps1 -Backend orchestrator -Profile short\n"
        "   .\\run.ps1 -Backend orchestrator -Profile long -Vision\n"
        "3. Lancer en mode simulation (0 clic) :\n"
        "   .\\run.ps1 -Backend orchestrator -Profile short -DryRun\n"
        "4. Consulter les statistiques cumulées (progress.json) :\n"
        "   .\\run.ps1 -Stats\n"
        "5. Capturer une fiche de vocabulaire ou réinitialiser le contexte :\n"
        "   .\\run.ps1 -CaptureLesson\n"
        "   .\\run.ps1 -Profile short -ResetContext\n"
        "6. Libérer la mémoire VRAM/RAM :\n"
        "   .\\run.ps1 -UnloadLLM\n"
    )
    target.write_text(content, encoding="utf-8")
    logger.info("[ORCHESTRATOR] Fiche compétence installée : %s (commande /qcm-runner).", target)
    return target


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Pont entre qcm-playwright-runner et orchestrateur-local.")
    parser.add_argument("--orchestrator-dir", type=Path, default=DEFAULT_ORCHESTRATOR_DIR)
    parser.add_argument("--api-url", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--status", action="store_true", help="Affiche l'état des moteurs locaux (:1235 et :1234).")
    parser.add_argument("--start", action="store_true", help="Démarre le moteur llama-server MTP d'Orchestrator.")
    parser.add_argument("--stop", action="store_true", help="Arrête le moteur llama-server MTP d'Orchestrator.")
    parser.add_argument("--context", type=int, default=16384, help="Taille du contexte llama-server.")
    parser.add_argument("--vision", action="store_true", help="Charge mmproj pour la vision sur llama-server.")
    parser.add_argument("--gguf", default="", help="Chemin relatif optionnel d'un GGUF sous ~/.lmstudio/models.")
    parser.add_argument(
        "--install-competence",
        action="store_true",
        help="Installe la fiche /qcm-runner dans orchestrateur-local/competences/.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    if args.install_competence:
        path = install_orchestrator_competence(args.orchestrator_dir)
        print(f"[OK] Compétence installée : {path}")
        return 0

    if args.stop:
        stop_orchestrator_engine(args.orchestrator_dir, api_url=args.api_url)
        return 0

    if args.start:
        url, _ = ensure_orchestrator_engine(
            args.orchestrator_dir,
            api_url=args.api_url,
            gguf_override=args.gguf,
            context_length=args.context,
            vision=args.vision,
        )
        print(f"[OK] Moteur Orchestrator prêt sur {url}")
        return 0

    st = get_orchestrator_status(args.orchestrator_dir, api_url=args.api_url)
    print(json.dumps(st, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
