"""Jetons signés partagés par le client (agent / interface) et le serveur MCP de maintenance.

* Jeton UTILISATEUR : identité + groupes, signé (HMAC-SHA256), durée limitée. Le serveur le vérifie à
  CHAQUE appel d'outil (CDC §6 : « le serveur contrôle les autorisations à chaque appel »).
* Jeton d'APPROBATION : émis uniquement quand un humain approuve un brouillon de ticket. Il est lié à
  l'utilisateur, à l'équipement et à l'empreinte EXACTE du titre et de la description (CDC §6 : « l'approbation
  est liée à l'utilisateur et au contenu approuvé ; toute modification impose une nouvelle validation »).
  Son empreinte sert de clé d'idempotence côté serveur (pas de création en double).

Le secret est injecté par variable d'environnement (MAINTIDOC_MCP_SECRET), jamais écrit dans le code ni dans Git
(CDC §9). En production, ces jetons seraient émis par l'API FastAPI après authentification (ticket 5).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time

SECRET_ENV = "MAINTIDOC_MCP_SECRET"


def _load_dotenv() -> None:
    env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.isfile(env):
        for line in open(env, encoding="utf-8"):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_secret() -> bytes:
    """Secret de signature lu dans l'environnement ou dans .env (ticket 5). À défaut, un secret de session est
    créé (développement uniquement : les jetons ne survivent pas à un redémarrage ; signalé par security_check)."""
    if not os.environ.get(SECRET_ENV):
        _load_dotenv()
    if not os.environ.get(SECRET_ENV):
        os.environ[SECRET_ENV] = secrets.token_hex(32)
    return os.environ[SECRET_ENV].encode()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def sign(payload: dict) -> str:
    body = _b64(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())
    sig = _b64(hmac.new(get_secret(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify(token: str) -> dict:
    """Retourne le contenu du jeton ou lève ValueError (signature invalide, format, expiration)."""
    try:
        body, sig = token.split(".", 1)
    except (AttributeError, ValueError):
        raise ValueError("jeton mal formé") from None
    expected = _b64(hmac.new(get_secret(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        raise ValueError("signature invalide")
    payload = json.loads(_unb64(body))
    if payload.get("exp", 0) < time.time():
        raise ValueError("jeton expiré")
    return payload


def content_hash(equipment_id: str, title: str, description: str) -> str:
    return hashlib.sha256(f"{equipment_id}\n{title}\n{description}".encode("utf-8")).hexdigest()


def issue_user_token(user_id: str, groups: list[str], ttl_s: int = 3600) -> str:
    return sign({"typ": "user", "sub": user_id, "groups": list(groups), "exp": int(time.time()) + ttl_s})


def issue_approval_token(user_id: str, equipment_id: str, title: str, description: str, ttl_s: int = 900) -> str:
    """À appeler UNIQUEMENT depuis l'action humaine « Approuver » (interface), jamais par le modèle."""
    return sign({"typ": "approval", "sub": user_id, "equipment_id": equipment_id,
                 "content_sha256": content_hash(equipment_id, title, description),
                 "nonce": secrets.token_hex(8), "exp": int(time.time()) + ttl_s})
