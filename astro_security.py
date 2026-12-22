"""MaintiDoc Astro — sécurité et gouvernance (ticket 5, repris pour les rôles apprenant / formateur / admin).

Réutilise du ticket 5 (maintidoc_security) : chargement des secrets (.env / Colab Secrets), détection et
neutralisation des injections, balisage des données non fiables, filtre de sortie, journal pseudonymisé.
Nouveau :
  * les GROUPES documentaires d'un utilisateur sont DÉDUITS de son rôle (security/rbac_astro.yaml), jamais stockés
    à part : une seule source de vérité, impossible d'avoir un compte « apprenant » qui lit les corrigés ;
  * comptes : mot de passe haché (scrypt + sel), verrouillage après échecs, jeton de session signé (HMAC) et
    limité dans le temps, vérifié aussi par le serveur MCP à chaque appel ;
  * règle des quatre yeux (une demande n'est jamais décidée par son auteur).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

import maintidoc_security as base                      # ticket 5 : injection, filtre de sortie, journal
import mcp_security as tokens                           # ticket 4 : jetons signés partagés avec le serveur MCP

PROJECT_DIR = Path(__file__).resolve().parent
POLICY_FILE = Path(os.getenv("MAINTIDOC_RBAC", PROJECT_DIR / "security" / "rbac_astro.yaml"))
SECURITY_DB = Path(os.getenv("MAINTIDOC_SECURITY_DB", PROJECT_DIR / "security.db"))

detect_injection = base.detect_injection
sanitize = base.sanitize
spotlight = base.spotlight
output_guard = base.output_guard
fingerprint = base.fingerprint
log_event = base.log_event
read_events = base.read_events

_POLICY = None


def policy() -> dict:
    global _POLICY
    if _POLICY is None:
        _POLICY = yaml.safe_load(POLICY_FILE.read_text(encoding="utf-8"))
    return _POLICY


def role_cfg(role: str) -> dict:
    cfg = policy()["roles"].get(role)
    if cfg is None:
        raise ValueError(f"rôle inconnu : {role}")
    return cfg


@dataclass
class Principal:
    user_id: str
    name: str
    role: str
    token: str = field(repr=False, default="")

    @property
    def groups(self) -> list[str]:
        return list(role_cfg(self.role)["groupes"])

    @property
    def permissions(self) -> set[str]:
        return set(role_cfg(self.role)["permissions"])

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    def to_dict(self) -> dict:
        return {"user_id": self.user_id, "name": self.name, "role": self.role, "groups": self.groups}


class AuthError(Exception):
    pass


# ======================================================================= COMPTES ET SESSIONS ====
def _db() -> sqlite3.Connection:
    SECURITY_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(SECURITY_DB)
    con.row_factory = sqlite3.Row
    con.executescript("""
    CREATE TABLE IF NOT EXISTS astro_users (user_id TEXT PRIMARY KEY, name TEXT, role TEXT, salt BLOB, pw_hash BLOB,
        failed INTEGER DEFAULT 0, locked_until REAL DEFAULT 0, disabled INTEGER DEFAULT 0, created_at TEXT);
    CREATE TABLE IF NOT EXISTS astro_usage (user_id TEXT, ts REAL);
    """)
    return con


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


def add_user(user_id: str, password: str, name: str, role: str) -> None:
    role_cfg(role)
    if len(password) < 8:
        raise ValueError("Mot de passe trop court (8 caractères minimum).")
    salt = secrets.token_bytes(16)
    con = _db()
    con.execute("INSERT OR REPLACE INTO astro_users VALUES (?, ?, ?, ?, ?, 0, 0, 0, ?)",
                (user_id, name, role, salt, _hash_password(password, salt),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))
    con.commit()
    log_event("user_created", user_id, roles=[role])


def init_demo_users(password: str | None = None) -> list[str]:
    """Crée les 3 comptes de démonstration. Mot de passe : argument, sinon MAINTIDOC_DEMO_PASSWORD (secret)."""
    password = password or os.environ.get("MAINTIDOC_DEMO_PASSWORD", "")
    if not password:
        raise ValueError("Définir le secret MAINTIDOC_DEMO_PASSWORD (Colab Secrets ou .env).")
    out = []
    for u in policy()["comptes_demo"]:
        add_user(u["id"], password, u["nom"], u["role"])
        out.append(u["id"])
    return out


def list_users() -> list[dict]:
    return [{"user_id": r["user_id"], "name": r["name"], "role": r["role"], "failed": r["failed"],
             "locked": r["locked_until"] > time.time(), "disabled": bool(r["disabled"])}
            for r in _db().execute("SELECT * FROM astro_users ORDER BY user_id")]


def set_disabled(user_id: str, disabled: bool = True) -> None:
    con = _db()
    con.execute("UPDATE astro_users SET disabled = ? WHERE user_id = ?", (int(disabled), user_id))
    con.commit()
    log_event("user_disabled" if disabled else "user_enabled", user_id)


def unlock(user_id: str) -> None:
    con = _db()
    con.execute("UPDATE astro_users SET failed = 0, locked_until = 0 WHERE user_id = ?", (user_id,))
    con.commit()
    log_event("user_unlocked", user_id)


def login(user_id: str, password: str) -> Principal:
    cfg = policy()["login"]
    user_id = (user_id or "").strip()
    con = _db()
    row = con.execute("SELECT * FROM astro_users WHERE user_id = ?", (user_id,)).fetchone()
    if row is None:
        _hash_password(password or "", b"x" * 16)          # temps comparable : ne pas révéler l'existence
        log_event("login_failed", user_id, reason="unknown_user")
        raise AuthError("Identifiant ou mot de passe incorrect.")
    if row["disabled"]:
        log_event("login_failed", user_id, reason="disabled")
        raise AuthError("Compte désactivé.")
    if row["locked_until"] > time.time():
        log_event("login_failed", user_id, reason="locked")
        raise AuthError(f"Compte verrouillé jusqu'à {datetime.fromtimestamp(row['locked_until']):%H:%M}.")
    if not hmac.compare_digest(_hash_password(password or "", row["salt"]), row["pw_hash"]):
        failed = row["failed"] + 1
        locked = time.time() + 60 * cfg["lockout_minutes"] if failed >= cfg["max_failed_attempts"] else 0
        con.execute("UPDATE astro_users SET failed = ?, locked_until = ? WHERE user_id = ?", (failed, locked, user_id))
        con.commit()
        log_event("account_locked" if locked else "login_failed", user_id, reason="bad_password", failed=failed)
        raise AuthError("Identifiant ou mot de passe incorrect." + (" Compte verrouillé." if locked else ""))
    con.execute("UPDATE astro_users SET failed = 0, locked_until = 0 WHERE user_id = ?", (user_id,))
    con.commit()
    token = tokens.sign({"typ": "user", "sub": user_id, "role": row["role"],
                         "exp": int(time.time()) + 60 * cfg["session_minutes"]})
    log_event("login_ok", user_id, roles=[row["role"]])
    return Principal(user_id, row["name"], row["role"], token)


def principal_from_token(token: str) -> Principal:
    """Vérifie signature + expiration du jeton ET que le compte existe toujours, actif, avec le même rôle."""
    try:
        p = tokens.verify(token)
    except ValueError as exc:
        raise AuthError(str(exc)) from None
    if p.get("typ") != "user" or "role" not in p:
        raise AuthError("jeton de session invalide")
    row = _db().execute("SELECT name, role, disabled FROM astro_users WHERE user_id = ?", (p["sub"],)).fetchone()
    if row is None or row["disabled"]:
        raise AuthError("compte inexistant ou désactivé")
    if row["role"] != p["role"]:
        raise AuthError("rôle modifié depuis la connexion : se reconnecter")
    return Principal(p["sub"], row["name"], row["role"], token)


def service_principal(user_id: str, name: str, role: str, ttl_s: int = 3600) -> Principal:
    """Identité technique (bot Telegram) : compte réel en base, jeton court. Jamais de rôle supérieur à `apprenant`
    sans décision explicite de l'administrateur."""
    con = _db()
    if not con.execute("SELECT 1 FROM astro_users WHERE user_id = ?", (user_id,)).fetchone():
        add_user(user_id, secrets.token_urlsafe(24), name, role)       # mot de passe aléatoire inutilisable
    row = con.execute("SELECT name, role FROM astro_users WHERE user_id = ?", (user_id,)).fetchone()
    token = tokens.sign({"typ": "user", "sub": user_id, "role": row["role"], "exp": int(time.time()) + ttl_s})
    return Principal(user_id, row["name"], row["role"], token)


def check_quota(user_id: str) -> bool:
    limit = policy()["quotas"]["requests_per_hour"]
    con = _db()
    con.execute("DELETE FROM astro_usage WHERE ts < ?", (time.time() - 3600,))
    n = con.execute("SELECT COUNT(*) FROM astro_usage WHERE user_id = ?", (user_id,)).fetchone()[0]
    if n >= limit:
        con.commit()
        log_event("quota_exceeded", user_id, limit=limit)
        return False
    con.execute("INSERT INTO astro_usage VALUES (?, ?)", (user_id, time.time()))
    con.commit()
    return True


def reset_quota(user_id: str) -> None:
    """Remise à zéro du compteur horaire (campagne d'évaluation lancée par l'administratrice ; journalisée)."""
    con = _db()
    con.execute("DELETE FROM astro_usage WHERE user_id = ?", (user_id,))
    con.commit()
    log_event("quota_reset", user_id)


def issue_approval(principal: Principal, kind: str, subject: str, description: str, ttl_s: int = 900) -> str:
    """Jeton d'approbation HUMAINE : émis uniquement par le clic « Confirmer » de l'interface, lié à l'utilisateur
    et au contenu exact de la demande. Le modèle ne peut pas en fabriquer (il n'a pas le secret)."""
    return tokens.issue_approval_token(principal.user_id, kind, subject, description, ttl_s)


def security_check() -> list[dict]:
    """Auto-contrôle (onglet admin) : secrets, .gitignore, mots de passe hachés, journal pseudonymisé, RBAC."""
    base.load_env()
    checks = []

    def add(name, ok, detail=""):
        checks.append({"contrôle": name, "ok": bool(ok), "détail": detail})

    for k in ("MAINTIDOC_MCP_SECRET", "MAINTIDOC_LOG_PEPPER"):
        v = os.environ.get(k, "")
        add(f"secret {k} défini (≥ 32 caractères)", len(v) >= 32, "présent" if v else "absent")
    gi = PROJECT_DIR / ".gitignore"
    lines = gi.read_text(encoding="utf-8").splitlines() if gi.is_file() else []
    need = [".env", "security.db", "logs/", "qdrant_storage/", "donnees/"]
    add(".env, bases, journaux et données exclus de Git", all(l in lines for l in need),
        ", ".join(l for l in need if l not in lines))
    add("mots de passe hachés (scrypt, 32 octets)",
        all(isinstance(r["pw_hash"], bytes) and len(r["pw_hash"]) == 32 for r in _db().execute("SELECT pw_hash FROM astro_users")))
    raw = base.SECURITY_LOG.read_text(encoding="utf-8") if base.SECURITY_LOG.is_file() else ""
    add("journal sans identifiant en clair", not any(f'"user": "{u["id"]}"' in raw for u in policy()["comptes_demo"]))
    roles = policy()["roles"]
    add("corrigés réservés aux formateurs (RBAC)",
        [r for r, c in roles.items() if "enseignants" in c["groupes"]] == ["formateur"])
    add("admin sans droit de décision (séparation des tâches)", "demande:decide" not in roles["admin"]["permissions"])
    add("règle des quatre yeux active", policy().get("four_eyes") is True)
    return checks
