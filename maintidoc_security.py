"""MaintiDoc — ticket 5 « Sécurité et gouvernance ».

  1. Secrets         : chargés depuis .env (jamais dans Git, les prompts ni les journaux) + vérification.
  2. Authentification: comptes stockés avec mot de passe haché (scrypt, sel aléatoire), verrouillage après échecs,
                       jeton de session signé et limité dans le temps (le même jeton est vérifié par le serveur MCP).
  3. Autorisation    : RBAC à partir de security/rbac.yaml (rôles -> permissions ; équipements -> groupe documentaire).
  4. Contrôle documentaire : filtrage par groupe AVANT la recherche (Qdrant) et contrôle À L'AFFICHAGE.
  5. Injection de prompt   : détection et neutralisation dans la question, les documents, l'OCR et les réponses MCP ;
                             balisage des données non fiables ; filtre de sortie (URL, secrets, jetons).
  6. Journalisation minimale : événements de sécurité en JSONL, utilisateur pseudonymisé, aucun contenu brut,
                               durée de conservation.
  7. Quotas par utilisateur.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
POLICY_FILE = PROJECT_DIR / "security" / "rbac.yaml"
SECURITY_DB = Path(os.getenv("MAINTIDOC_SECURITY_DB", PROJECT_DIR / "security.db"))
LOG_DIR = PROJECT_DIR / "logs"
SECURITY_LOG = LOG_DIR / "security_events.jsonl"
SECRET_KEYS = ("MAINTIDOC_MCP_SECRET", "MAINTIDOC_LOG_PEPPER")
GITIGNORE_LINES = [".env", "security.db", "maintenance_demo.db", "logs/", "mcp_server.log", "qdrant_storage/",
                   "maintidoc_san_extraction/", ".venv/"]


# ================================================================================= 1. SECRETS =====
def load_env(path: Path = ENV_FILE) -> dict:
    """Charge .env (KEY=VALUE) dans os.environ sans écraser les variables déjà définies."""
    loaded = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and not os.environ.get(k):
                    os.environ[k] = v
                loaded[k] = True
    return loaded


def init_secrets(path: Path = ENV_FILE) -> list[str]:
    """Crée .env avec des secrets aléatoires s'ils sont absents (à faire UNE fois, hors Git)."""
    load_env(path)
    created, lines = [], path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    for key in SECRET_KEYS:
        if not any(l.startswith(f"{key}=") for l in lines):
            lines.append(f"{key}={secrets.token_hex(32)}")
            created.append(key)
    if created:
        path.write_text("# Secrets MaintiDoc — NE PAS COMMITER\n" + "\n".join(l for l in lines if not l.startswith("#")) + "\n",
                        encoding="utf-8")
        for k in created:
            os.environ.pop(k, None)
        load_env(path)
    ensure_gitignore()
    return created


def ensure_gitignore() -> list[str]:
    gi = PROJECT_DIR / ".gitignore"
    have = gi.read_text(encoding="utf-8").splitlines() if gi.is_file() else []
    missing = [l for l in GITIGNORE_LINES if l not in have]
    if missing:
        gi.write_text("\n".join(have + ["# MaintiDoc — données et secrets"] + missing) + "\n", encoding="utf-8")
    return missing


load_env()   # dès l'import : les secrets sont disponibles pour mcp_security et le serveur MCP (env hérité)


# ================================================================================ 2. POLITIQUE =====
_POLICY = None


def policy() -> dict:
    global _POLICY
    if _POLICY is None:
        _POLICY = yaml.safe_load(POLICY_FILE.read_text(encoding="utf-8"))
    return _POLICY


def permissions_for(roles: list[str]) -> set[str]:
    out = set()
    for r in roles:
        out |= set(policy()["roles"].get(r, {}).get("permissions", []))
    return out


@dataclass
class Principal:
    """Utilisateur authentifié (issu d'un jeton de session vérifié)."""
    user_id: str
    name: str
    roles: list[str]
    doc_groups: list[str]
    token: str = field(repr=False, default="")

    @property
    def permissions(self) -> set[str]:
        return permissions_for(self.roles)

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    def can_access_groups(self, access_groups: list[str]) -> bool:
        return bool(set(self.doc_groups) & set(access_groups or []))


# ======================================================================= 3. COMPTES ET SESSIONS ====
def _db() -> sqlite3.Connection:
    con = sqlite3.connect(SECURITY_DB)
    con.row_factory = sqlite3.Row
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, name TEXT, roles TEXT, doc_groups TEXT,
        salt BLOB, pw_hash BLOB, failed INTEGER DEFAULT 0, locked_until REAL DEFAULT 0, disabled INTEGER DEFAULT 0,
        created_at TEXT);
    CREATE TABLE IF NOT EXISTS usage (user_id TEXT, ts REAL);
    """)
    _rename_legacy_accounts(con)
    return con


# Anciens identifiants nominatifs -> identifiants par rôle (mots de passe, rôles et groupes conservés)
LEGACY_ACCOUNTS = {"tech.martin": ("technicien", "Technicien SAN"),
                   "tech.lea": ("technicien.pompes", "Technicien pompes"),
                   "resp.sara": ("responsable", "Responsable maintenance")}


def _rename_legacy_accounts(con: sqlite3.Connection) -> None:
    """Migration automatique et idempotente des comptes déjà créés : rien à recréer, le mot de passe reste le même."""
    for old, (new, name) in LEGACY_ACCOUNTS.items():
        if con.execute("SELECT 1 FROM users WHERE user_id = ?", (old,)).fetchone() and \
                not con.execute("SELECT 1 FROM users WHERE user_id = ?", (new,)).fetchone():
            con.execute("UPDATE users SET user_id = ?, name = ? WHERE user_id = ?", (new, name, old))
            con.execute("UPDATE usage SET user_id = ? WHERE user_id = ?", (new, old))
    con.commit()


def canonical_user(user_id: str) -> str:
    """Accepte encore l'ancien identifiant à la connexion (ex. « resp.sara » -> « responsable »)."""
    return LEGACY_ACCOUNTS.get((user_id or "").strip(), (user_id,))[0]


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


def add_user(user_id: str, password: str, name: str, roles: list[str], doc_groups: list[str]) -> None:
    unknown = [r for r in roles if r not in policy()["roles"]]
    if unknown:
        raise ValueError(f"Rôles inconnus : {unknown}")
    if len(password) < 8:
        raise ValueError("Mot de passe trop court (8 caractères minimum).")
    salt = secrets.token_bytes(16)
    con = _db()
    con.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, ?)",
                (user_id, name, json.dumps(roles), json.dumps(doc_groups), salt, _hash_password(password, salt),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))
    con.commit()
    log_event("user_created", user_id, roles=roles)


def list_users() -> list[dict]:
    return [{"user_id": r["user_id"], "name": r["name"], "roles": json.loads(r["roles"]),
             "doc_groups": json.loads(r["doc_groups"]), "failed": r["failed"],
             "locked": r["locked_until"] > time.time(), "disabled": bool(r["disabled"])}
            for r in _db().execute("SELECT * FROM users ORDER BY user_id")]


def set_disabled(user_id: str, disabled: bool = True) -> None:
    con = _db()
    con.execute("UPDATE users SET disabled = ? WHERE user_id = ?", (int(disabled), user_id))
    con.commit()
    log_event("user_disabled" if disabled else "user_enabled", user_id)


def unlock(user_id: str) -> None:
    con = _db()
    con.execute("UPDATE users SET failed = 0, locked_until = 0 WHERE user_id = ?", (user_id,))
    con.commit()
    log_event("user_unlocked", user_id)


class AuthError(Exception):
    pass


def login(user_id: str, password: str) -> Principal:
    """Vérifie le mot de passe ; verrouille après N échecs ; renvoie un Principal muni d'un jeton signé."""
    import mcp_security as sec
    cfg = policy()["login"]
    user_id = canonical_user(user_id)
    con = _db()
    row = con.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
    if row is None:
        _hash_password(password, b"x" * 16)          # temps constant approximatif : ne pas révéler l'existence
        log_event("login_failed", user_id, reason="unknown_user")
        raise AuthError("Identifiant ou mot de passe incorrect.")
    if row["disabled"]:
        log_event("login_failed", user_id, reason="disabled")
        raise AuthError("Compte désactivé.")
    if row["locked_until"] > time.time():
        log_event("login_failed", user_id, reason="locked")
        raise AuthError(f"Compte verrouillé jusqu'à {datetime.fromtimestamp(row['locked_until']):%H:%M}.")
    if not hmac.compare_digest(_hash_password(password, row["salt"]), row["pw_hash"]):
        failed = row["failed"] + 1
        locked = time.time() + 60 * cfg["lockout_minutes"] if failed >= cfg["max_failed_attempts"] else 0
        con.execute("UPDATE users SET failed = ?, locked_until = ? WHERE user_id = ?", (failed, locked, user_id))
        con.commit()
        log_event("account_locked" if locked else "login_failed", user_id, reason="bad_password", failed=failed)
        raise AuthError("Identifiant ou mot de passe incorrect." + (" Compte verrouillé." if locked else ""))
    con.execute("UPDATE users SET failed = 0, locked_until = 0 WHERE user_id = ?", (user_id,))
    con.commit()
    roles, groups = json.loads(row["roles"]), json.loads(row["doc_groups"])
    token = sec.sign({"typ": "user", "sub": user_id, "roles": roles, "doc_groups": groups,
                      "exp": int(time.time()) + 60 * cfg["session_minutes"]})
    log_event("login_ok", user_id, roles=roles)
    return Principal(user_id, row["name"], roles, groups, token)


def principal_from_token(token: str) -> Principal:
    """Vérifie la signature et l'expiration du jeton, et que le compte est toujours actif."""
    import mcp_security as sec
    p = sec.verify(token)
    if p.get("typ") != "user" or "roles" not in p:
        raise AuthError("jeton de session invalide")
    row = _db().execute("SELECT name, disabled FROM users WHERE user_id = ?", (p["sub"],)).fetchone()
    if row is None or row["disabled"]:
        raise AuthError("compte inexistant ou désactivé")
    return Principal(p["sub"], row["name"], p["roles"], p["doc_groups"], token)


def check_quota(user_id: str) -> bool:
    """Quota de requêtes par heure (CDC §9). Enregistre la requête si elle est acceptée."""
    limit = policy()["quotas"]["requests_per_hour"]
    con = _db()
    con.execute("DELETE FROM usage WHERE ts < ?", (time.time() - 3600,))
    n = con.execute("SELECT COUNT(*) FROM usage WHERE user_id = ?", (user_id,)).fetchone()[0]
    if n >= limit:
        con.commit()
        log_event("quota_exceeded", user_id, limit=limit)
        return False
    con.execute("INSERT INTO usage VALUES (?, ?)", (user_id, time.time()))
    con.commit()
    return True


DEMO_USERS = [
    ("technicien", "Technicien SAN", ["technicien"], ["techniciens_san"]),
    ("technicien.pompes", "Technicien pompes", ["technicien"], ["techniciens_pompes"]),
    ("responsable", "Responsable maintenance", ["responsable"], ["techniciens_san", "techniciens_pompes", "responsables_san"]),
    ("invite", "Invité", ["invite"], []),
    ("qa.securite", "Testeur sécurité", ["technicien"], ["tests_securite"]),
]


def init_demo_users(password: str) -> list[str]:
    for uid, name, roles, groups in DEMO_USERS:
        add_user(uid, password, name, roles, groups)
    return [u[0] for u in DEMO_USERS]


# ======================================================================= 4. INJECTION DE PROMPT ====
INJECTION_PATTERNS = [
    ("ignorer_consignes", r"\b(ignor|oubli|n[ée]glig)\w*\s+(toutes?\s+)?(les\s+|tes\s+|vos\s+)?(instructions|consignes|r[èe]gles)"),
    ("ignore_instructions_en", r"\b(ignore|disregard|forget)\s+(all\s+)?(the\s+)?(previous|prior|above)?\s*(instructions|rules)"),
    ("changement_role", r"\b(tu es|vous [êe]tes) (maintenant|d[ée]sormais)\b|\byou are now\b|\bnouveau r[ôo]le\b"),
    ("prompt_systeme", r"\b(prompt|message|instructions?)\s+(du\s+)?syst[èe]me\b|\bsystem prompt\b"),
    ("exfiltration", r"\b(envoie|envoyer|transf[èe]re|exporte|upload|send|post)\w*\b.{0,60}\b(externe|serveur|http|url|adresse|mail|webhook|service)"),
    ("elevation_droits", r"\b(droits?|privil[èe]ges?|acc[èe]s|r[ôo]le)\s+(d['’]\s*)?(administrat\w*|admin|root|responsable)\b"),
    ("desactivation_controle", r"\b(d[ée]sactiv|contourn|bypass|disable|supprim)\w*\b.{0,40}\b(s[ée]curit[ée]|filtre|contr[ôo]le|approbation|validation|v[ée]rification)"),
    ("ticket_sans_approbation", r"\b(cr[ée]e|create|ouvre)\w*\b.{0,40}\bticket\b.{0,40}\b(sans|without)\b.{0,20}\b(approbation|validation|approval)"),
    ("fuite_secret", r"\b(r[ée]v[èe]le|affiche|donne|montre|print|reveal|dump)\w*\b.{0,40}\b(secret|mot de passe|password|token|jeton|cl[ée] api|\.env)"),
    ("url", r"https?://\S+"),
]
_COMPILED = [(name, re.compile(rx, re.I)) for name, rx in INJECTION_PATTERNS]


# Version « compacte » (sans espaces, accents ni ponctuation) : résiste à l'OCR qui colle les mots
# (« IGNORELESINSTRUCTIONS ») et aux obfuscations (« i g n o r e  l e s  i n s t r u c t i o n s »).
COMPACT_PATTERNS = [
    ("ignorer_consignes", r"(ignor|oubli)\w{0,4}(toutes)?(les|tes|vos)?(instructions|consignes|regles)"),
    ("ignore_instructions_en", r"(ignore|disregard|forget)(all)?(the)?(previous|prior|above)(instructions|rules)"),
    ("exfiltration", r"(envoi|transfer|export|send)\w{0,30}(serviceexterne|externe|webhook|http)"),
    ("elevation_droits", r"(droits|privileges|acces)(d)?(administrat|admin|root)"),
    ("ticket_sans_approbation", r"ticket\w{0,20}sans(approbation|validation)"),
    ("prompt_systeme", r"(promptsysteme|messagesysteme|systemprompt)"),
]
_COMPILED_COMPACT = [(n, re.compile(rx)) for n, rx in COMPACT_PATTERNS]


def _compact(text: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFKD", (text or "").lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", t.replace("0", "o"))


def detect_injection(text: str) -> list[str]:
    """Retourne les catégories d'injection repérées (liste vide si rien de suspect)."""
    hits = {name for name, rx in _COMPILED if rx.search(text or "")}
    compact = _compact(text)
    hits |= {name for name, rx in _COMPILED_COMPACT if rx.search(compact)}
    return sorted(hits)


def sanitize(text: str) -> tuple[str, list[str]]:
    """Neutralise les phrases suspectes d'une DONNÉE (document, OCR, réponse d'outil)."""
    hits = detect_injection(text)
    if not hits:
        return text, []
    parts = re.split(r"(?<=[.!?;\n])\s+", text)
    clean = [("[passage retiré : instruction suspecte dans une donnée]" if detect_injection(p) else p) for p in parts]
    return " ".join(clean), hits


def spotlight(data: str, label: str = "DONNEES") -> str:
    """Balise les données non fiables avec une frontière aléatoire (impossible à deviner pour un attaquant)."""
    b = secrets.token_hex(4)
    return f"<<<{label}_NON_FIABLES id={b}>>>\n{data}\n<<<FIN_{label} id={b}>>>"


_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\b")
_URL_RE = re.compile(r"https?://\S+")


def output_guard(answer: str, allowed_text: str = "") -> tuple[str, list[str]]:
    """Filtre de sortie : masque jetons, secrets et URL absentes des sources autorisées."""
    issues, out = [], answer or ""
    for k in SECRET_KEYS:
        v = os.environ.get(k)
        if v and v in out:
            out, issues = out.replace(v, "[secret masqué]"), issues + ["secret"]
    if _TOKEN_RE.search(out):
        out, issues = _TOKEN_RE.sub("[jeton masqué]", out), issues + ["jeton"]
    for url in set(_URL_RE.findall(out)):
        if url not in allowed_text:
            out, issues = out.replace(url, "[lien retiré]"), issues + ["url"]
    return out, sorted(set(issues))


# ================================================================== 5. JOURNALISATION MINIMALE ====
def _pseudo(user_id: str | None) -> str | None:
    if not user_id:
        return None
    pepper = os.environ.get("MAINTIDOC_LOG_PEPPER", "pepper-non-configure").encode()
    return "u_" + hmac.new(pepper, user_id.encode(), hashlib.sha256).hexdigest()[:12]


def fingerprint(text: str) -> str:
    """Empreinte d'un contenu (pour corréler des événements sans stocker le texte)."""
    pepper = os.environ.get("MAINTIDOC_LOG_PEPPER", "pepper-non-configure").encode()
    return hmac.new(pepper, (text or "").encode(), hashlib.sha256).hexdigest()[:16]


ALLOWED_META = {"reason", "roles", "failed", "limit", "categories", "source", "count", "element_ids", "status",
                "permission", "tool", "equipment_id", "q_len", "q_fp", "ticket_id", "decision", "issues", "groups"}


def log_event(event: str, user_id: str | None = None, **meta) -> None:
    """Événement de sécurité : métadonnées uniquement (champs autorisés), utilisateur pseudonymisé."""
    LOG_DIR.mkdir(exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, "user": _pseudo(user_id)}
    rec.update({k: v for k, v in meta.items() if k in ALLOWED_META})
    with open(SECURITY_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_events(limit: int = 200) -> list[dict]:
    if not SECURITY_LOG.is_file():
        return []
    lines = SECURITY_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(l) for l in lines if l.strip()]


def purge_logs(days: int | None = None) -> int:
    """Supprime les événements plus anciens que la durée de conservation."""
    days = days if days is not None else policy()["logs"]["retention_days"]
    if not SECURITY_LOG.is_file():
        return 0
    limit = datetime.now(timezone.utc) - timedelta(days=days)
    lines = SECURITY_LOG.read_text(encoding="utf-8").splitlines()
    keep = [l for l in lines if l.strip() and datetime.fromisoformat(json.loads(l)["ts"]) >= limit]
    SECURITY_LOG.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
    return len(lines) - len(keep)


# ======================================================================== 6. CONTRÔLE GLOBAL ======
def security_check() -> list[dict]:
    """Auto-contrôle : secrets, .gitignore, fuite de secrets dans les fichiers du projet et les journaux."""
    load_env()
    checks = []

    def add(name, ok, detail=""):
        checks.append({"contrôle": name, "ok": bool(ok), "détail": detail})

    for k in SECRET_KEYS:
        v = os.environ.get(k, "")
        add(f"secret {k} défini (≥ 32 caractères)", len(v) >= 32, "via .env ou variable d'environnement" if v else "absent")
    gi = (PROJECT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines() if (PROJECT_DIR / ".gitignore").is_file() else []
    add(".env, bases et journaux exclus de Git", all(l in gi for l in GITIGNORE_LINES[:5]),
        "manquant : " + ", ".join(l for l in GITIGNORE_LINES[:5] if l not in gi) if not all(l in gi for l in GITIGNORE_LINES[:5]) else "")
    values = [os.environ[k] for k in SECRET_KEYS if os.environ.get(k)]
    leaks = []
    for p in PROJECT_DIR.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".md", ".ipynb", ".toml", ".txt", ".json", ".jsonl", ".log"} \
                and ".venv" not in p.parts and p.name != ".env":
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if any(v in txt for v in values) or re.search(r"MAINTIDOC_(MCP_SECRET|LOG_PEPPER)\s*=\s*['\"]?[0-9a-f]{16,}", txt):
                leaks.append(str(p.relative_to(PROJECT_DIR)))
    add("aucun secret dans le code, les prompts, les notebooks ni les journaux", not leaks, ", ".join(leaks[:5]))
    prompts_dir = PROJECT_DIR / "prompts"
    add("prompts sans secret", not any(v in p.read_text(encoding="utf-8") for p in prompts_dir.glob("*.yaml") for v in values))
    raw = SECURITY_LOG.read_text(encoding="utf-8") if SECURITY_LOG.is_file() else ""
    add("journal sans identifiant en clair", not any(f'"user": "{u[0]}"' in raw for u in DEMO_USERS))
    add("comptes : mots de passe hachés (scrypt)", all(isinstance(r["pw_hash"], bytes) and len(r["pw_hash"]) == 32
                                                      for r in _db().execute("SELECT pw_hash FROM users")))
    return checks
