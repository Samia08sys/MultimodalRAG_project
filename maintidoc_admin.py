"""Administration MaintiDoc (en ligne de commande, HORS de l'application web) — ticket 5.

  uv run python maintidoc_admin.py init              # crée .env (secrets), .gitignore, comptes de démonstration
  uv run python maintidoc_admin.py add-user ID --name "Nom" --roles technicien --groups techniciens_san
  uv run python maintidoc_admin.py list               # comptes (sans mot de passe)
  uv run python maintidoc_admin.py unlock ID          # déverrouille après trop d'échecs
  uv run python maintidoc_admin.py disable ID | enable ID
  uv run python maintidoc_admin.py check              # auto-contrôle sécurité (secrets, Git, journaux)
  uv run python maintidoc_admin.py purge-logs [--days 30]

Les mots de passe sont saisis sans écho (getpass) et ne sont jamais écrits en clair.
"""
from __future__ import annotations

import argparse
import getpass
import sys

import maintidoc_security as SEC


def _ask_password(confirm: bool = True) -> str:
    pw = getpass.getpass("Mot de passe (8 caractères minimum) : ")
    if confirm and getpass.getpass("Confirmation : ") != pw:
        sys.exit("Les mots de passe ne correspondent pas.")
    return pw


def main(argv=None):
    ap = argparse.ArgumentParser(description="Administration MaintiDoc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    a = sub.add_parser("add-user")
    a.add_argument("user_id"); a.add_argument("--name", required=True)
    a.add_argument("--roles", nargs="+", required=True); a.add_argument("--groups", nargs="*", default=[])
    sub.add_parser("list")
    for c in ("unlock", "disable", "enable"):
        sub.add_parser(c).add_argument("user_id")
    sub.add_parser("check")
    pl = sub.add_parser("purge-logs"); pl.add_argument("--days", type=int, default=None)
    ct = sub.add_parser("clore-tickets-test", help="clôt les tickets OUVERTS créés pendant les tests (pas l'historique)")
    ct.add_argument("--avant", default=None, help="seulement ceux créés avant cette date (AAAA-MM-JJ)")
    ct.add_argument("--appliquer", action="store_true", help="sans cette option : simple liste, rien n'est modifié")
    args = ap.parse_args(argv)

    if args.cmd == "init":
        created = SEC.init_secrets()
        print("Secrets créés dans .env :" if created else "Secrets déjà présents dans .env.", ", ".join(created))
        print(".gitignore à jour.")
        print("Comptes de démonstration :", ", ".join(u[0] for u in SEC.DEMO_USERS))
        print("Choisissez UN mot de passe de démonstration pour ces comptes.")
        print("Créés :", ", ".join(SEC.init_demo_users(_ask_password())))
    elif args.cmd == "add-user":
        SEC.add_user(args.user_id, _ask_password(), args.name, args.roles, args.groups)
        print(f"Compte {args.user_id} créé.")
    elif args.cmd == "list":
        for u in SEC.list_users():
            print(f"{u['user_id']:14} rôles={u['roles']} groupes={u['doc_groups']} "
                  f"{'VERROUILLÉ ' if u['locked'] else ''}{'DÉSACTIVÉ' if u['disabled'] else ''}")
    elif args.cmd == "unlock":
        SEC.unlock(args.user_id); print("Déverrouillé.")
    elif args.cmd in ("disable", "enable"):
        SEC.set_disabled(args.user_id, args.cmd == "disable"); print("OK.")
    elif args.cmd == "check":
        bad = 0
        for c in SEC.security_check():
            bad += not c["ok"]
            print(("✅" if c["ok"] else "❌"), c["contrôle"], ("— " + c["détail"]) if c["détail"] else "")
        sys.exit(1 if bad else 0)
    elif args.cmd == "clore-tickets-test":
        import os, sqlite3
        from datetime import datetime, timezone
        from pathlib import Path
        db = Path(os.getenv("MAINTIDOC_MCP_DB", Path(__file__).resolve().parent / "maintenance_demo.db"))
        con = sqlite3.connect(db)
        sql = "FROM tickets WHERE created_by != 'historique' AND status = 'ouvert'"
        params = []
        if args.avant:
            sql += " AND COALESCE(created_at, date) < ?"; params.append(args.avant)
        rows = con.execute(f"SELECT ticket_id, equipment_id, title, created_by {sql}", params).fetchall()
        for r in rows:
            print(f"{r[0]:8} {r[1]:13} {r[3]:12} {r[2][:70]}")
        if not args.appliquer:
            print(f"{len(rows)} ticket(s) de test ouverts. Ajoutez --appliquer pour les clore (l'historique n'est pas touché).")
        else:
            con.execute(f"UPDATE tickets SET status = 'clos' WHERE ticket_id IN (SELECT ticket_id {sql})", params)
            con.execute("INSERT INTO audit VALUES (?, ?, ?, ?, ?, ?)",
                        (datetime.now(timezone.utc).isoformat(timespec="seconds"), "admin", "clore_tickets_test",
                         "", f"{len(rows)} ticket(s) clos", ""))
            con.commit()
            print(f"{len(rows)} ticket(s) de test clos (conservés pour la traçabilité, plus proposés comme doublons).")
    elif args.cmd == "purge-logs":
        print("Événements supprimés :", SEC.purge_logs(args.days))


if __name__ == "__main__":
    main()
