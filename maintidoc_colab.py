"""MaintiDoc — démarrage sur Google Colab (étape 0).

Architecture hybride :
  - PC          : le code (Git) ; aucun calcul lourd, presque rien sur le disque C.
  - GitHub      : dépôt PRIVÉ, le pont entre le PC et Colab (git push sur le PC, git pull sur Colab).
  - Google Drive: les DONNÉES qui doivent survivre à la session (PDF, index Qdrant, bases SQLite, sorties).
  - Colab (GPU) : Ollama + qwen3-vl, BGE-M3, l'indexation, puis (étapes suivantes) MCP, Gradio, avatar.

Les MODÈLES ne sont pas stockés sur Drive (15 Go gratuits seulement) : ils sont retéléchargés à chaque session
(Ollama et Hugging Face sont rapides depuis Colab, ~1 à 3 min au total).

Les données de travail sont COPIÉES de Drive vers le disque local de la VM au démarrage (Qdrant et SQLite
fonctionnent mal directement sur le disque réseau de Drive), puis recopiées vers Drive par `sauvegarder()`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

DRIVE_ROOT = Path(os.getenv("MAINTIDOC_DRIVE_ROOT", "/content/drive/MyDrive/MaintiDoc"))
CODE_DIR = Path(os.getenv("MAINTIDOC_CODE_DIR", "/content/maintidoc"))
WORK_DIR = Path(os.getenv("MAINTIDOC_WORK_DIR", "/content/travail"))   # disque local de la VM (rapide, éphémère)

# dossier Drive -> rôle ; les dossiers marqués « sync » sont copiés vers WORK_DIR au démarrage et sauvegardés
DRIVE_LAYOUT = {
    "donnees": "PDF du corpus (25 documents) + manifeste",
    "index": "sync : index Qdrant (qdrant_storage) + extractions",
    "bases": "sync : security.db, maintenance_demo.db",
    "sorties": "sync : rapports d'évaluation, journaux exportés",
}
SYNC_DIRS = ("index", "bases", "sorties")

# secrets lus dans les « Secrets » Colab (icône clé à gauche), jamais dans le code ni dans Git
SECRET_NAMES = ("MAINTIDOC_MCP_SECRET", "MAINTIDOC_LOG_PEPPER", "MAINTIDOC_DEMO_PASSWORD", "LANGSMITH_API_KEY",
                "TELEGRAM_BOT_TOKEN", "TELEGRAM_ALLOWED_IDS")

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = os.getenv("MAINTIDOC_MODEL", "qwen3-vl:4b-instruct")


def _run(cmd: str, check: bool = True) -> str:
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"échec : {cmd}\n{out.stderr[-2000:]}")
    return out.stdout


# ------------------------------------------------------------------------------------------- GPU --
def gpu_info() -> str:
    """Nom et mémoire du GPU attribué par Colab, ou un message clair s'il n'y en a pas."""
    try:
        return _run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").strip()
    except Exception:
        return ("AUCUN GPU : Exécution > Modifier le type d'exécution > GPU T4. "
                "Si aucun GPU n'est disponible, réessayer plus tard ou utiliser la version PC.")


# ----------------------------------------------------------------------------------------- Drive --
def monter_drive() -> Path:
    from google.colab import drive          # disponible uniquement sur Colab
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    for name in DRIVE_LAYOUT:
        (DRIVE_ROOT / name).mkdir(parents=True, exist_ok=True)
    return DRIVE_ROOT


def restaurer() -> dict:
    """Drive -> disque local de la VM, pour les dossiers synchronisés. Renvoie la taille copiée par dossier."""
    sizes = {}
    for name in SYNC_DIRS:
        src, dst = DRIVE_ROOT / name, WORK_DIR / name
        dst.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        sizes[name] = _taille(dst)
    return sizes


def sauvegarder() -> dict:
    """Disque local -> Drive. À lancer AVANT de fermer la session (sinon index et bases sont perdus)."""
    sizes = {}
    for name in SYNC_DIRS:
        src, dst = WORK_DIR / name, DRIVE_ROOT / name
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        sizes[name] = _taille(dst)
    return sizes


def _taille(path: Path) -> str:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0
    return f"{total / 1e6:.1f} Mo"


# --------------------------------------------------------------------------------- environnement --
def configurer_env() -> dict:
    """Variables MaintiDoc pointant vers le disque local + secrets Colab. Renvoie les secrets trouvés (sans valeur)."""
    os.environ.update({
        "MAINTIDOC_QDRANT_PATH": str(WORK_DIR / "index" / "qdrant_storage"),
        "MAINTIDOC_SECURITY_DB": str(WORK_DIR / "bases" / "security.db"),
        "MAINTIDOC_MCP_DB": str(WORK_DIR / "bases" / "astro_services.db"),
        "MAINTIDOC_DATA_DIR": str(DRIVE_ROOT / "donnees"),
        "MAINTIDOC_KEEP_ALIVE": "60m",
    })
    found = {}
    try:
        from google.colab import userdata
        for name in SECRET_NAMES:
            try:
                value = userdata.get(name)
            except Exception:
                value = None
            if value:
                os.environ[name] = value
            found[name] = bool(value)
    except ImportError:                       # hors Colab : on garde ce que .env a chargé
        found = {name: bool(os.environ.get(name)) for name in SECRET_NAMES}
    if found.get("LANGSMITH_API_KEY"):                 # traces LangChain / LangGraph envoyées à LangSmith
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", "maintidoc-astro")
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
    return found


# ----------------------------------------------------------------------------------------- Ollama --
def installer_ollama() -> str:
    if shutil.which("ollama") is None:
        _run("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null")
        _run("curl -fsSL https://ollama.com/install.sh | sh")
    return _run("ollama --version", check=False).strip()


def demarrer_ollama(timeout: int = 60) -> str:
    """Lance `ollama serve` en arrière-plan (si pas déjà lancé) et attend qu'il réponde."""
    if not _ollama_up():
        env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_KEEP_ALIVE": "60m",
               "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_NUM_PARALLEL": "1"}
        log = open("/content/ollama.log", "a")
        subprocess.Popen(["ollama", "serve"], stdout=log, stderr=log, env=env, start_new_session=True)
        t0 = time.time()
        while not _ollama_up():
            if time.time() - t0 > timeout:
                raise RuntimeError("Ollama ne répond pas : voir /content/ollama.log")
            time.sleep(1)
    return OLLAMA_URL


def _ollama_up() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=2):
            return True
    except Exception:
        return False


def assurer_modele(model: str = DEFAULT_MODEL) -> float:
    """Télécharge le modèle s'il n'est pas déjà présent sur la VM. Renvoie la durée en secondes."""
    t0 = time.time()
    if model not in _run("ollama list", check=False):
        _run(f"ollama pull {model}")
    return round(time.time() - t0, 1)


def test_modele(model: str = DEFAULT_MODEL) -> dict:
    """Une question courte : vérifie que le modèle répond et mesure la vitesse sur le GPU."""
    import ollama
    t0 = time.time()
    r = ollama.Client(host=OLLAMA_URL).chat(model=model, messages=[{"role": "user", "content": "Réponds seulement : OK"}],
                                            options={"num_predict": 8})
    return {"réponse": r["message"]["content"].strip(), "durée_s": round(time.time() - t0, 1),
            "processeur": _run("ollama ps", check=False).strip().splitlines()[-1] if _ollama_up() else "?"}
